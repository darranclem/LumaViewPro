"""Processing after a protocol run (owner's wish, 2026-12-16): once a run
has ended and its files are complete in their final folder, every well is
flattened (one flat field per colour for the run, only where one can be
MEASURED from the tiles), stitched as one picture, composited and made into
time-lapses, and (unless switched off) one MP4 video per well, without
anyone pressing a button. Owner's rule (2026-12-22): everything made must
show what was acquired, the videos must look like the raw data played, so
nothing is evened out and no shading is guessed. Two corrections that are
measured from each picture are made: brightfield and phase fields are
flattened by Quark (each tile's meniscus hot spot), and the darkfield ring
light's highlights around a round well are taken out where they repeat
(``even_out.well_petals``; a picture without any is left as it is).

It is the data viewer's PROCESS job (``data_viewer.process_run``) with every
product on, and its VIDEO job (``data_viewer.make_videos``) into the same
folder, INSIDE the run's folder (owner's wish, 2026-12-22: raw and processed
together): ``<run>/processed_<YYYYmmdd_HHMM>/``, videos in its ``videos/``.
The run's own files are never changed. Rejections made in the data viewer
(``viewer_selection.json``) are honoured.

No Kivy here: ``run_after`` is called on a thread of its own by the app.
"""
from __future__ import annotations

import os
import time

VIDEO_FORMAT = 'mp4'
VIDEO_FPS = 5.0


def run_after(run_dir: str, *, video: bool = True, ref=None,
              status_cb=None, log_cb=None, cancel=None) -> dict:
    """Process the run in ``run_dir`` as described above. Returns a record:
    {'folder', 'videos', 'seconds', 'error'} ('error' None when it worked).
    ``log_cb(text)`` gets one line per step (run.log)."""
    import data_viewer as dv

    def say(text: str):
        if status_cb:
            status_cb(text)
        if log_cb:
            log_cb(text)

    t0 = time.time()
    out = {'folder': None, 'videos': [], 'seconds': 0.0, 'error': None}
    try:
        say(f'PROCESSING AFTER THE RUN: reading {run_dir}')
        cat = dv.open_folder(run_dir, cancel=cancel)
        if not cat.groups:
            raise ValueError('no images in the run')
        sel = _selection(dv, run_dir)
        # Brightfield and phase: the light of each field taken out before
        # stitching (each tile's meniscus hot spot; stitched, it showed as a
        # double centre): around the well for round wells
        # (even_out.well_field), else flattened by Quark. Darkfield of round
        # wells: its bright middle and its petals. Fluorescence as acquired.
        flatten = dict(dv.FLATTEN_DEFAULT) \
            if dv.quark_stitch.available() or dv.wells_are_round(cat) else None
        folder = dv.process_run(
            cat, os.path.abspath(run_dir), shading=True, selection=sel, cancel=cancel,
            status_cb=lambda s: status_cb and status_cb(
                f'PROCESSING AFTER THE RUN: {s}'),
            ref=ref, stitched=True, composite=True, timelapses=True,
            composite_timelapses=True, even=False, petals=True, flatten=flatten,
            sweep=True, steady=True, report=True, bleed=True, fuse=True, shared=True)
        out['folder'] = folder
        say(f'PROCESSING AFTER THE RUN: flattened, stitched, composited and '
            f'time-lapses in {folder}')
        if video:
            wells = list(sel.groups(list(cat.groups)))
            vids = dv.make_videos(
                cat, folder, wells, fmt=VIDEO_FORMAT, fps=VIDEO_FPS,
                selection=sel, cancel=cancel, ref=ref, even=False, petals=True,
                flatten=flatten, sweep=True, steady=True, bleed=True, fuse=True, shared=True,
                status_cb=lambda s: status_cb and status_cb(
                    f'PROCESSING AFTER THE RUN, videos: {s}'))
            out['videos'] = [v.get('path') for v in vids if v.get('path')]
            say(f'PROCESSING AFTER THE RUN: {len(out["videos"])} videos in '
                f'{os.path.join(folder, "videos")}')
    except Exception as e:        # the raw data is safe whatever happens
        out['error'] = f'{type(e).__name__}: {e}'
        say(f'PROCESSING AFTER THE RUN FAILED: {out["error"]} (the raw data '
            f'is untouched; process it in DATA VIEWER)')
    out['seconds'] = time.time() - t0
    return out


def _selection(dv, run_dir: str):
    """The data viewer's rejections of this run, else none."""
    try:
        sel = dv.Selection.load(run_dir)
        if sel is not None:
            return sel
    except Exception:
        pass
    return dv.Selection()
