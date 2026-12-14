"""Local first: a protocol run is written to a local disk, and this copies
it to where it is to be kept (usually a network drive) on a thread of its
own, so that the acquisition never waits for the network.

The network drive has refused writes in the middle of runs (``OSError 22``,
``Errno 2``), whichever way the images were saved. Nothing in this program
can stop a file server from dropping out; what it can do is not depend on
it while the microscope is working. So:

- the run folder is on the local disk (:func:`spool_for`); everything the
  run and the online processing write goes there;
- :class:`Mirror` walks that folder again and again and copies every file
  that is finished and not yet across: to ``<name>.part`` at the
  destination, read back and compared with what was sent, then renamed to
  its name. A file is at the destination whole and verified, or not there
  under its name at all;
- when the destination does not answer, the copying waits and tries again,
  for as long as it takes (hours, days). The run carries on meanwhile;
- the local disk is a buffer of a set size (owner's decision, 2026-12-08;
  until then local copies were never deleted): with ``delete_after``, an
  image file is deleted locally once it is at the destination and checked
  there (:func:`deletable`: image data only; logs, descriptions, previews
  and anything the online processing reads back stay). The buffer's size
  is measured by what is still waiting to be copied (:func:`waiting_gb`);
  a run skips a timepoint while that is over the size set. Runs written
  before keep their local copies;
- not only network drives: a destination on a USB disk or a removable
  drive is buffered as well (:func:`needs_buffer`), since those drop out
  too;
- ``transfer.json`` in the local run folder says where the run goes and
  what is across. A run whose copying was cut short (the program was
  closed, the PC restarted) is carried on at the next start
  (:func:`resume_pending`), or from the command line:
  ``.venv\\Scripts\\python run_mirror.py <local run folder> [<destination>]``.

The destination's free space is asked on the copying thread
(:attr:`Mirror.dest_free_gb`, :meth:`Mirror.dest_free`): a drive that
hangs never holds up the run. A copy refused because the destination is
full (``ENOSPC``) is not "not answering": :attr:`Mirror.dest_full` says so,
and the run stops cleanly (``run_space.decide``).

Not copied: ``_processing_planes`` (working files of the online
processing, deleted as soon as they are used; never at the destination),
``*.tmp`` / ``*.part``, a file that is still being written
(an OME-TIFF with its ``.index.json`` beside it; a file changed in the last
``settle_s`` seconds) and the transfer's own two files.

No hardware and no UI in here.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time

STATE_NAME = 'transfer.json'
LOG_NAME = 'transfer.log'
SKIP_DIRS = {'_processing_planes'}
SKIP_ENDS = ('.tmp', '.part', '.index.json')
CHUNK = 4 * 2 ** 20
_sleep = time.sleep


def is_network_path(path: str) -> bool:
    """True for a UNC path or a drive letter that is a network share."""
    path = os.path.abspath(path)
    if path.startswith('\\\\') or path.startswith('//'):
        return True
    if os.name != 'nt':
        return False
    try:
        import ctypes
        root = os.path.splitdrive(path)[0] + '\\'
        return ctypes.windll.kernel32.GetDriveTypeW(root) == 4   # DRIVE_REMOTE
    except Exception:
        return False


# Windows storage bus types of disks that can go away while the PC runs.
_EXTERNAL_BUSES = {4: '1394', 7: 'USB', 0xC: 'SD', 0xD: 'MMC'}


def drive_bus(path: str) -> int | None:
    """The storage bus type of the disk ``path`` is on (Windows
    STORAGE_BUS_TYPE: 7 USB, 11 SATA, 17 NVMe, ...), or None when it cannot
    be asked (network drive, not Windows)."""
    if os.name != 'nt':
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                    wintypes.DWORD, ctypes.c_void_p,
                                    wintypes.DWORD, wintypes.DWORD,
                                    wintypes.HANDLE]
        k32.DeviceIoControl.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
            ctypes.c_void_p]
        drive = os.path.splitdrive(os.path.abspath(path))[0]
        if not drive or drive.startswith('\\\\'):
            return None
        # No access rights needed for this question (no administrator).
        h = k32.CreateFileW('\\\\.\\' + drive, 0, 3, None, 3, 0, None)
        if not h or h == wintypes.HANDLE(-1).value:
            return None
        try:
            query = (ctypes.c_ubyte * 12)()      # StorageDeviceProperty, standard
            out = (ctypes.c_ubyte * 1024)()
            n = wintypes.DWORD(0)
            if not k32.DeviceIoControl(h, 0x2D1400, query, 12, out, 1024,
                                       ctypes.byref(n), None) or n.value < 32:
                return None
            return int.from_bytes(bytes(out[28:32]), 'little')
        finally:
            k32.CloseHandle(h)
    except Exception:
        return None


def _drive_type(path: str) -> int:
    if os.name != 'nt':
        return 3
    try:
        import ctypes
        root = os.path.splitdrive(os.path.abspath(path))[0] + '\\'
        return int(ctypes.windll.kernel32.GetDriveTypeW(root))
    except Exception:
        return 0


def is_external_path(path: str) -> bool:
    """True for a removable drive or a disk on USB / FireWire / SD: one that
    can be unplugged, or go to sleep, while a run goes on."""
    if is_network_path(path):
        return False
    if _drive_type(path) == 2:                   # DRIVE_REMOVABLE
        return True
    return drive_bus(path) in _EXTERNAL_BUSES


def needs_buffer(path: str) -> bool:
    """A destination that is written through the local buffer: a network
    drive, or a disk that can go away (:func:`is_external_path`)."""
    return is_network_path(path) or is_external_path(path)


def same_volume(a: str, b: str) -> bool:
    da = os.path.splitdrive(os.path.abspath(a))[0].lower()
    db = os.path.splitdrive(os.path.abspath(b))[0].lower()
    return bool(da) and da == db


def _writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, f'.write_test_{os.getpid()}')
        with open(probe, 'w'):
            pass
        os.remove(probe)
        return True
    except Exception:
        return False


def default_spool_root() -> str:
    """``<disk>:\\LumaViewPro_runs`` on the internal disk (not USB, not
    removable, not the network) with the most free space, Windows' own disk
    only when there is no other; ``C:\\LumaViewPro_runs`` when that cannot
    be found out."""
    if os.name == 'nt':
        import shutil
        import string
        best = None
        for letter in string.ascii_uppercase:
            root = f'{letter}:\\'
            if letter == 'C' or _drive_type(root) != 3:  # fixed disks only
                continue
            if drive_bus(root) is None or drive_bus(root) in _EXTERNAL_BUSES:
                continue
            try:
                free = shutil.disk_usage(root).free
            except OSError:
                continue
            if best is None or free > best[0]:
                best = (free, letter)
        return f'{best[1] if best else "C"}:\\LumaViewPro_runs'
    return os.path.join(os.path.expanduser('~'), 'LumaViewPro_runs')


def spool_for(destination: str, spool_root: str = '', fallback: str = '') -> str | None:
    """The local folder runs are written to when they are to be kept in
    ``destination``, or None when they are written there directly.

    A destination on a network drive, a USB disk or a removable drive
    (:func:`needs_buffer`) is written through the local folder: the one
    the user chose (``spool_root``), else :func:`default_spool_root`. One
    on an internal disk is written directly, and so is one that is the
    local folder itself (or inside it). ``fallback`` is tried when the
    folder cannot be written (another account's); a network drive or a
    disk that can go away is never taken as the local folder."""
    chosen = spool_root.strip()
    if chosen:
        a = os.path.normcase(os.path.abspath(chosen))
        b = os.path.normcase(os.path.abspath(destination))
        if a == b or a.startswith(b.rstrip('\\/') + os.sep):
            return None
    if not needs_buffer(destination):
        return None
    for root in (chosen or default_spool_root(), fallback):
        if root and not needs_buffer(root) and _writable(root):
            return root
    return None


# ------------------------------------------------- the buffer's size

# What may be deleted locally once it is across and checked: image data.
IMAGE_ENDS = ('.tif', '.tiff')
# Read back later by the online processing (videos from the previews,
# the measured shading) or appended to: never deleted.
KEEP_DIRS = {'previews', 'shading', '_processing_planes'}


def deletable(rel: str) -> bool:
    """May the local copy of ``rel`` (a path inside a run folder) be
    deleted once it is at the destination and checked? Image files and the
    chunks of a Zarr store, not in a folder the online processing reads
    back from."""
    parts = rel.replace('\\', '/').split('/')
    if any(p in KEEP_DIRS for p in parts[:-1]):
        return False
    name = parts[-1].lower()
    if name.endswith(IMAGE_ENDS):
        return True
    # A chunk of a Zarr store (metadata files start with a dot, and are
    # rewritten while the run goes on).
    return any(p.lower().endswith('.zarr') for p in parts[:-1]) \
        and not name.startswith('.')


def waiting_gb(mirrors) -> float:
    """How much of the runs in the local folder is still waiting to be
    copied (GB): what the buffer's size is measured against. Local copies
    of earlier runs that are across (kept, from before the buffer deleted
    them) do not count; the disk's free space is checked on its own."""
    return sum(getattr(m, 'pending_bytes', 0) for m in mirrors
               if not getattr(m, 'complete', False)) / 2 ** 30


def _hash_file(path: str) -> str:
    h = hashlib.blake2b(digest_size=20)
    with open(path, 'rb') as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class Changed(Exception):
    """The file was written to while it was being copied."""


class Mirror:
    """Copies ``src`` (a local run folder) to ``dst`` while the run goes
    on. ``start()``; ``finish()`` when nothing more will be written (the
    thread ends once everything is across); ``wait()``.

    ``status_cb(text)`` is told when the destination stops answering, when
    it is back, and when everything is across.

    ``delete_after``: image files (:func:`deletable`) are deleted locally
    once they are across and checked, except while ``hold()`` says they
    may still be read (the online processing of a run saved as single
    files reads them back). None: as the run's ``transfer.json`` says
    (False for a run that does not say: written when nothing was
    deleted)."""

    def __init__(self, src: str, dst: str, *, status_cb=None,
                 settle_s: float = 10.0, pause_s: float = 5.0,
                 delete_after: bool | None = False, hold=None):
        self.src = os.path.abspath(src)
        self.dst = dst
        self.status_cb = status_cb
        self.delete_after = delete_after
        self.hold = hold
        self.deleted = 0            # local copies deleted
        self.freed = 0              # bytes
        self.settle_s = float(settle_s)
        self.pause_s = float(pause_s)
        # relative path -> [size, time of last change (ns)] when it was copied
        self.done: dict[str, list[int]] = {}
        self.copied = 0             # copies made by this object
        self.bytes = 0
        self.pending = 0            # seen in the last pass, not yet across
        self.pending_bytes = 0      # their size (and that of the open ones)
        self.held = 0               # still open (never closed by the run)
        self.waiting = False        # the destination is not answering
        self.last_error = ''
        # The destination's free space (GB), asked on this object's thread
        # after a pass it answered; None while it does not answer.
        self.dest_free_gb: float | None = None
        self._dest_free_at = 0.0    # time.monotonic() of that reading
        self.dest_full = False      # a copy was refused: no space there
        self.complete = False
        self._finishing = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._load_state()

    # ------------------------------------------------------------- state

    def _load_state(self) -> None:
        try:
            with open(os.path.join(self.src, STATE_NAME), encoding='utf-8') as f:
                d = json.load(f)
            if d.get('destination') == self.dst:
                self.done = {k: list(v) for k, v in (d.get('files') or {}).items()}
            if self.delete_after is None:
                self.delete_after = bool(d.get('delete_after', False))
        except Exception:
            pass
        if self.delete_after is None:
            self.delete_after = False

    def _save_state(self, state: str) -> None:
        doc = {'destination': self.dst, 'state': state,
               'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
               'files_across': len(self.done), 'waiting_to_go': self.pending,
               'still_open': self.held, 'last_error': self.last_error,
               'delete_after': bool(self.delete_after),
               'deleted_locally': self.deleted, 'files': self.done}
        path = os.path.join(self.src, STATE_NAME)
        try:
            with open(path + '.tmp', 'w', encoding='utf-8') as f:
                json.dump(doc, f)
            os.replace(path + '.tmp', path)
        except Exception:
            pass

    def _log(self, text: str) -> None:
        try:
            with open(os.path.join(self.src, LOG_NAME), 'a', encoding='utf-8') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {text}\n')
        except Exception:
            pass

    def _status(self, text: str) -> None:
        if self.status_cb is not None:
            try:
                self.status_cb(text)
            except Exception:
                pass

    def run_bytes(self) -> int:
        """What the run has written that goes to the destination (bytes):
        what is across (each file's last size) and what is waiting."""
        try:
            across = sum(v[0] for v in list(self.done.values()))
        except Exception:
            across = 0
        return int(across + self.pending_bytes)

    def _measure_dest(self) -> None:
        """The destination's free space, at most every 20 s."""
        if time.monotonic() - self._dest_free_at < 20.0 and \
                self.dest_free_gb is not None:
            return
        import shutil
        p = os.path.abspath(self.dst)
        while p and not os.path.exists(p):
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        try:
            self.dest_free_gb = shutil.disk_usage(p).free / 2 ** 30
            self._dest_free_at = time.monotonic()
        except Exception:
            self.dest_free_gb = None

    def dest_free(self, max_age_s: float = 900.0) -> float | None:
        """The destination's free space (GB) when it answers and was asked
        in the last ``max_age_s`` seconds; None when not known (NOT full).
        0 once a copy was refused for want of space."""
        if self.dest_full:
            return 0.0
        if self.waiting or self.dest_free_gb is None:
            return None
        if time.monotonic() - self._dest_free_at > max_age_s:
            return None
        return self.dest_free_gb

    def progress(self) -> str:
        """A few words for a status line."""
        if self.complete:
            return f'all {len(self.done)} files are on {self.dst}'
        text = f'{len(self.done)} files copied to {self.dst}, {self.pending} to go'
        if self.dest_full:
            text += ' (the drive is FULL)'
        elif self.waiting:
            text += ' (the drive is NOT ANSWERING; the copying waits for it)'
        return text

    # ------------------------------------------------------------ copying

    def _candidates(self):
        """(relative path, full path, [size, mtime_ns]) of what is not
        across yet and may be copied now; counts the rest."""
        pending = held = waiting = 0
        out = []
        now = time.time()
        for root, dirs, names in os.walk(self.src):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            here = set(names)
            for name in sorted(names):
                if name.endswith(SKIP_ENDS) or (
                        root == self.src and name in (STATE_NAME, LOG_NAME)):
                    continue
                full = os.path.join(root, name)
                rel = os.path.relpath(full, self.src)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                sig = [int(st.st_size), int(st.st_mtime_ns)]
                if self.done.get(rel) == sig:
                    if self.delete_after and deletable(rel) and not self._held():
                        self._delete_local(rel, full, sig)
                    continue
                waiting += sig[0]
                if name + '.index.json' in here:
                    held += 1                   # still open
                    continue
                pending += 1
                if now - st.st_mtime >= self.settle_s:
                    out.append((rel, full, sig))
        self.pending, self.held, self.pending_bytes = pending, held, waiting
        return out

    def _held(self) -> bool:
        try:
            return bool(self.hold()) if self.hold is not None else False
        except Exception:
            return True

    def _delete_local(self, rel: str, full: str, sig: list[int]) -> None:
        """The local copy of a file that is at the destination and was
        checked there: deleted, to make room in the buffer."""
        try:
            os.remove(full)
        except OSError:
            return
        self.deleted += 1
        self.freed += sig[0]

    def _copy(self, rel: str, full: str, sig: list[int]) -> None:
        target = os.path.join(self.dst, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            same = os.path.getsize(target) == sig[0]
        except OSError:
            same = False
        if same and _hash_file(target) == _hash_file(full):
            return                              # already there (an earlier session)
        part = target + '.part'
        sent = hashlib.blake2b(digest_size=20)
        with open(full, 'rb') as fin, open(part, 'wb') as fout:
            while True:
                block = fin.read(CHUNK)
                if not block:
                    break
                sent.update(block)
                fout.write(block)
            fout.flush()
            try:
                os.fsync(fout.fileno())
            except OSError:
                pass
        st = os.stat(full)
        if [int(st.st_size), int(st.st_mtime_ns)] != sig:
            try:
                os.remove(part)
            except OSError:
                pass
            raise Changed(rel)
        if _hash_file(part) != sent.hexdigest():
            try:
                os.remove(part)
            except OSError:
                pass
            raise OSError(f'{rel}: what arrived is not what was sent')
        os.replace(part, target)
        self.copied += 1
        self.bytes += sig[0]

    def sync_once(self) -> bool:
        """One pass. True when the destination took everything it was
        given (False: it stopped answering part way)."""
        saved = time.monotonic()
        for rel, full, sig in self._candidates():
            if self._stop.is_set():
                return True
            try:
                self._copy(rel, full, sig)
            except Changed:
                continue                        # next pass
            except FileNotFoundError as e:
                if not os.path.exists(full):
                    continue                    # removed meanwhile
                self._failed(e)
                return False
            except OSError as e:
                self._failed(e)
                return False
            self.done[rel] = sig
            self.dest_full = False
            self.pending = max(self.pending - 1, 0)
            self.pending_bytes = max(self.pending_bytes - sig[0], 0)
            if self.delete_after and deletable(rel) and not self._held():
                self._delete_local(rel, full, sig)
            if self.waiting:
                self.waiting = False
                self._log('the destination answers again')
                self._status(f'{self.dst} is back: copying the run there again')
            if time.monotonic() - saved > 30.0:
                self._save_state('running')
                saved = time.monotonic()
        return True

    def _failed(self, e: BaseException) -> None:
        self.last_error = f'{type(e).__name__}: {e}'
        if is_disk_full(e):
            # The drive answers, but has no room: not a dropout.
            self._dest_free_at = 0.0
            try:
                self._measure_dest()
            except Exception:
                pass
            if not self.dest_full:
                self.dest_full = True
                self._log(f'the destination is FULL ({self.last_error})')
                self._status(f'THE DRIVE {self.dst} IS FULL: what is not '
                             f'copied yet stays in {self.src}')
            return
        if not self.waiting:
            self.waiting = True
            self._log(f'the destination does not answer ({self.last_error}); '
                      f'waiting for it')
            self._status(f'COPYING TO {self.dst} IS WAITING: the drive is not '
                         f'answering ({e}). The run is not affected: the '
                         f'images are in {self.src} and are copied when the '
                         f'drive is back.')

    def _loop(self) -> None:
        self._log(f'copying {self.src} to {self.dst}')
        wait = self.pause_s
        while not self._stop.is_set():
            before = self.copied
            ok = False
            try:
                ok = self.sync_once()
            except Exception as e:              # never let the thread die
                self._failed(e)
            if ok and self._finishing.is_set() and self.pending == 0 \
                    and self.copied == before and not (
                        self.delete_after and self._held()):
                break
            self._save_state('running')
            if ok:
                try:
                    self._measure_dest()
                except Exception:
                    pass
            # Longer pauses while the destination is away (up to a minute).
            wait = self.pause_s if ok else min(max(wait, self.pause_s) * 2, 60.0)
            self._stop.wait(wait)
        if self._stop.is_set():
            self._save_state('running')
            return
        self.complete = self.held == 0
        self._save_state('complete' if self.complete else 'incomplete')
        if self.complete:
            self._log(f'complete: {len(self.done)} files on {self.dst}')
            kept = (f'{self.deleted} image files deleted from {self.src} '
                    f'(the rest, logs and descriptions, stay there)'
                    if self.delete_after else
                    f'The local copy stays in {self.src}')
            self._log(f'{self.deleted} local image files deleted after checking')
            self._status(f'The run is on {self.dst}: {len(self.done)} files '
                         f'copied and checked. {kept}')
        else:
            self._log(f'{self.held} files were never closed and are not copied')
            self._status(f'{self.held} files in {self.src} were never closed and '
                         f'were not copied: "well_file.py <folder> --finish", '
                         f'then "run_mirror.py <folder>"')

    def start(self) -> 'Mirror':
        with self._lock:
            if self._thread is None:
                self._save_state('running')
                self._thread = threading.Thread(target=self._loop, daemon=True,
                                                name='run-mirror')
                self._thread.start()
        return self

    def finish(self) -> None:
        """Nothing more will be written to the run folder: stop once
        everything is across."""
        self._finishing.set()

    def stop(self) -> None:
        self._stop.set()

    def wait(self, timeout: float | None = None) -> bool:
        t = self._thread
        if t is not None:
            t.join(timeout)
            return not t.is_alive()
        return True


def is_disk_full(e: BaseException) -> bool:
    """An error that says the disk has no room (ENOSPC; Windows 39 / 112)."""
    return isinstance(e, OSError) and (
        getattr(e, 'errno', None) == 28
        or getattr(e, 'winerror', None) in (39, 112))


def _has_deletable(src: str) -> bool:
    for top, dirs, names in os.walk(src):
        for name in names:
            if deletable(os.path.relpath(os.path.join(top, name), src)):
                return True
    return False


def pending_runs(spool_root: str) -> list[tuple[str, str]]:
    """(local run folder, destination) of the runs below ``spool_root``
    whose copying did not get to the end."""
    out = []
    try:
        names = sorted(os.listdir(spool_root))
    except OSError:
        return out
    for name in names:
        src = os.path.join(spool_root, name)
        try:
            with open(os.path.join(src, STATE_NAME), encoding='utf-8') as f:
                d = json.load(f)
        except Exception:
            continue
        if d.get('destination') and (d.get('state') != 'complete' or (
                d.get('delete_after') and _has_deletable(src))):
            out.append((src, d['destination']))
    return out


def resume_pending(spool_root: str, status_cb=None, skip=()) -> list[Mirror]:
    """Carry on the copying of every run below ``spool_root`` that was cut
    short (started, not waited for)."""
    mirrors = []
    skip = {os.path.abspath(s) for s in skip}
    for src, dst in pending_runs(spool_root):
        if os.path.abspath(src) in skip:
            continue
        # As the run was set up: its local copies are deleted only when it
        # was written with the buffer deleting them.
        m = Mirror(src, dst, status_cb=status_cb, delete_after=None)
        m.finish()
        mirrors.append(m.start())
    return mirrors


if __name__ == '__main__':                          # pragma: no cover
    import argparse
    ap = argparse.ArgumentParser(
        description='Copy a local run folder to where it is kept (verified; '
                    'waits for a drive that does not answer).')
    ap.add_argument('folder')
    ap.add_argument('destination', nargs='?',
                    help='default: the one in the folder\'s transfer.json')
    a = ap.parse_args()
    dest = a.destination
    if not dest:
        try:
            with open(os.path.join(a.folder, STATE_NAME), encoding='utf-8') as fh:
                dest = json.load(fh)['destination']
        except Exception:
            raise SystemExit('no destination given and none in transfer.json')
    mirror = Mirror(a.folder, dest, status_cb=print, settle_s=0.0,
                    delete_after=None)
    mirror.finish()
    mirror.start()
    while not mirror.wait(10.0):
        print(mirror.progress())
    raise SystemExit(0 if mirror.complete else 1)
