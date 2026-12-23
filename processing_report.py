"""The report of a processing (owner's wish, 2026-12-23: "an html report of
exactly what is being done in the processing, so that the users have a
document to incorporate into a RO-Crate or materials and methods").

``write(folder)`` reads a processed folder's ``processing.json`` (and the
run's ``experiment.json`` when it is there) and writes
``processing_report.html`` into the folder: ONE self-contained file (no
links to anything outside it), in the language of a methods section: what
the data were, every operation in the order it was applied, to which
channels, with its parameters, what it did on this run (how often a
correction was applied or declined, and why), the files made, the software.
It holds a paragraph ready to paste into a manuscript, one well before and
after, and the same facts as schema.org JSON-LD (a ``CreateAction``) for an
RO-Crate. Nothing is measured here: the report says what the processing
recorded. ``python processing_report.py <processed folder>`` makes it for a
folder that has none.

The metadata of every acquired image (owner's wish, 2026-12-23: "captures
all the image metadata in a structured format"; ``image_metadata``): each
position (stage place, image size, bit depth, pixel size, planes,
timepoints) and each image (position x timepoint: its files, time since the
start, z, and per channel the exposure as recorded with the frame, gain, LED
current, binning and light), the run's own record and the protocol, and
what the operator excluded. In ``image_metadata.json`` beside the report
and in the report itself: tables, and the whole record as JSON
(``<script type="application/json" id="image-metadata">``; without the
per-image list when that would make the page larger than ``EMBED_BYTES``).
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
import time

REPORT_FILE = 'processing_report.html'
METADATA_FILE = 'image_metadata.json'
METADATA_FORMAT = 'lvp-image-metadata-1'
EMBED_BYTES = 4_000_000    # the per-image list is embedded in the page up to this size
TABLE_ROWS = 2000          # rows of a table in the page, at most

TRANSMITTED = ('BF', 'PC')
NAMES = {'BF': 'brightfield', 'PC': 'phase contrast', 'DF': 'darkfield',
         'BLUE': 'blue fluorescence', 'GREEN': 'green fluorescence',
         'RED': 'red fluorescence', 'BF+DF': 'brightfield with darkfield detail (fused)'}


def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _name(c: str) -> str:
    return NAMES.get(c, c)


def _list(items) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _read_json(path: str):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _software() -> dict:
    """What made the files: this program's commit and the libraries."""
    out = {'name': 'LumaViewPro (custom fork)', 'commit': None, 'libraries': {}}
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        import subprocess
        r = subprocess.run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'],
                           capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if r.returncode == 0:
            out['commit'] = r.stdout.strip() or None
    except Exception:
        pass
    out['libraries']['Python'] = sys.version.split()[0]
    for mod, label in (('numpy', 'NumPy'), ('cv2', 'OpenCV'), ('scipy', 'SciPy'),
                       ('tifffile', 'tifffile')):
        try:
            m = __import__(mod)
            out['libraries'][label] = getattr(m, '__version__', '?')
        except Exception:
            pass
    return out


# ------------------------------------------------------------- the facts

def _count(files, colour, *needles) -> int:
    n = 0
    for r in files:
        how = str((r.get('how') or {}).get(colour, ''))
        if any(k in how for k in needles):
            n += 1
    return n


def facts(doc: dict, experiment: dict | None = None) -> dict:
    """Everything the report says, from ``processing.json`` (and the run's
    ``experiment.json``): plain data, no HTML."""
    files = [r for r in doc.get('files', ())]
    wells = list(dict.fromkeys(r.get('well') for r in files))
    chans = list(doc.get('channels') or [])
    made = list(dict.fromkeys(c for r in files for c in r.get('colours', ())))
    tps = sorted({int(r.get('timepoint', 1)) for r in files})
    exp = experiment or {}
    run = exp.get('run') or {}
    um = next((r.get('um_per_px') for r in files if r.get('um_per_px')), run.get('um_per_px'))
    tiles = sorted({len(r.get('tiles_used') or ()) for r in files})
    size = next(((r.get('width'), r.get('height')) for r in files if r.get('width')), None)
    gains = doc.get('gains') or {}
    flat = doc.get('field_flatten') or None
    around = {c: ('divide' if 'divided out' in str(gains.get(c, '')) else 'subtract')
              for c in chans if 'around each round well' in str(gains.get(c, ''))}
    out = {
        'complete': bool(doc.get('complete')), 'started': doc.get('started'),
        'ended': doc.get('ended'), 'source': doc.get('source'), 'run': doc.get('run'),
        'wells': wells, 'channels': chans, 'channels_made': made, 'timepoints': tps,
        'um_per_px': um, 'tiles': tiles, 'size': size, 'files': len(files),
        'z_planes': sorted({len(r.get('z_planes') or [1]) for r in files}),
        'rejected': doc.get('rejected') or {}, 'reference': doc.get('stitch_reference', 'auto'),
        'gains': gains, 'flatten': flat, 'around': around,
        'petals_on': bool(doc.get('darkfield_petals')), 'petals_words': doc.get('petals') or {},
        'sweep_on': bool(doc.get('gradient_sweep')), 'even_on': bool(doc.get('even_out')),
        'denoise': str(doc.get('denoise') or 'off'), 'fused': bool(doc.get('fused_bf_df')),
        'steady_on': bool(doc.get('steady_levels')), 'levels': doc.get('levels') or {},
        'bleed': dict(doc.get('transmitted_bleed') or {}),
        'shared_on': bool(doc.get('shared_pattern')), 'shared': dict(doc.get('shared') or {}),
        'guided': sorted(c for c in chans if 'core located in' in str(gains.get(c, ''))),
        'evened': doc.get('evened') or {}, 'denoised': doc.get('denoised') or {},
        'products': {
            'stitched': sum(1 for r in files if not r.get('removed')),
            'stitched_removed': sum(1 for r in files if r.get('removed')),
            'composites': len(doc.get('composites') or ()),
            'timelapses': len(doc.get('timelapses') or ()),
            'composite_timelapses': len(doc.get('composite_timelapses') or ())},
        'folders': doc.get('folders') or {},
        'acquisition': {
            'name': exp.get('name'), 'labware': exp.get('labware_name'),
            'objective': run.get('objective') or exp.get('objective_name'),
            'started': run.get('started'), 'interval_s': run.get('interval_s'),
            'timepoints': run.get('timepoints') or exp.get('cycles'),
            'saved_as': run.get('saved_as'), 'camera_auto': run.get('camera_auto'),
            'autofocus': exp.get('af_method') if exp.get('af_each_cycle') else None,
            'channels': {c: (exp.get('channel_settings') or {}).get(c) for c in chans
                         if (exp.get('channel_settings') or {}).get(c)}},
    }
    # What each correction did on this run, counted from the files' records.
    stats = {}
    for c in made:
        n = sum(1 for r in files if c in (r.get('colours') or ()))
        s = {'pictures': n}
        if out['petals_on'] and c == 'DF':
            s['petals_applied'] = _count(files, c, 'petals around the well subtracted')
            s['petals_none'] = _count(files, c, 'petals: nothing repeats', 'petals: only',
                                      'petals: too little', 'petals: no shape')
        if out['sweep_on']:
            s['swept'] = _count(files, c, 'gradient swept')
            s['not_swept'] = _count(files, c, 'not swept')
        stats[c] = s
    out['stats'] = stats
    # The steadying, per channel over the wells.
    steady = {}
    for c in made:
        rows = [w.get(c, {}).get('summary') for w in out['levels'].values()
                if isinstance(w, dict) and w.get(c, {}).get('summary')]
        rows = [r for r in rows if r and r.get('measured', 0) >= 5]
        if rows:
            med = lambda k: sorted(r[k] for r in rows)[len(rows) // 2]  # noqa: E731
            steady[c] = {'wells': len(rows), 'typical_before': med('typical_before_pct'),
                         'typical_after': med('typical_after_pct'),
                         'largest_before': max(r['largest_before_pct'] for r in rows),
                         'largest_after': max(r['largest_after_pct'] for r in rows),
                         'largest_factor': max(r['largest_factor_pct'] for r in rows),
                         'at_limit': sum(r['at_limit'] for r in rows)}
    out['steady'] = steady
    # The artefact measures: the pictures as processed, and as acquired.
    try:
        import artefact_qc
        done = {c: artefact_qc.summary([(r.get('qc') or {}).get(c) for r in files]) for c in made}
        base = {c: artefact_qc.summary([b.get(c) for w in (doc.get('qc_acquired') or {}).values()
                                        for b in w]) for c in made}
        out['qc'] = {c: {'processed': done[c], 'acquired': base[c]} for c in made
                     if done[c].get('pictures')}
    except Exception:
        out['qc'] = {}
    return out


# ---------------------------------------------------- the image metadata

def _rel(path: str, source: str) -> str:
    """A file's path from the run's folder (forward slashes), else its name."""
    try:
        r = os.path.relpath(path, source)
        if not r.startswith('..'):
            return r.replace('\\', '/')
    except ValueError:
        pass
    return os.path.basename(path)


def image_metadata(doc: dict, cat=None, status_cb=None, cancel=None) -> dict:
    """The metadata of every acquired image of the wells a processing
    used, as plain data (``METADATA_FORMAT``): ``run`` (the run's summary),
    ``protocol`` (``experiment.json`` as written), ``positions`` (one per
    field) and ``images`` (one per field and timepoint, with its files and,
    per channel, what was recorded with its frames). Images the operator
    left out carry ``excluded`` (why). From ``data_viewer.position_info``,
    which reads every save format; the acquired files are only read."""
    import data_viewer as dv
    source = str(doc.get('source') or '')
    if cat is None:
        cat = dv.open_folder(source)
    sel = dv.Selection.from_json({'rejected': doc.get('rejected') or {}})
    groups = [g for g in dict.fromkeys(r.get('well') for r in doc.get('files', ()))
              if g in cat.groups] or list(cat.groups)
    exp = _read_json(os.path.join(source, 'experiment.json'))
    out = {'format': METADATA_FORMAT, 'made': time.strftime('%Y-%m-%d %H:%M:%S'),
           'source': source, 'run': dv.run_info(cat, group=groups[0]) if groups else {},
           'protocol': exp if isinstance(exp, dict) else None,
           'excluded_by_operator': doc.get('rejected') or {},
           'positions': [], 'images': []}
    n_all = sum(len(p.timepoints) for g in groups for p in cat.groups[g].positions.values())
    done = 0
    for g in groups:
        grp = cat.groups[g]
        for site, p in grp.positions.items():
            why_pos = ('well excluded' if g in sel.wells else
                       'tile excluded' if sel.tile_rejected(g, site) else None)
            times, first = [], None
            for t in p.timepoints:
                if cancel is not None and cancel.is_set():
                    raise dv.Cancelled()
                try:
                    d = dv.position_info(cat, g, site, t)
                except Exception as e:      # (one unreadable file does not stop the report)
                    d = {'timepoint': int(t) + 1, 'error': str(e)}
                first = first or d
                img = {'well': grp.well or grp.name, 'site': site,
                       'timepoint': int(t) + 1}
                for k in ('time_s', 'written', 'stage_x_um', 'stage_y_um', 'z_um', 'error'):
                    if d.get(k) is not None:
                        img[k] = d[k]
                img['files'] = [_rel(f, source) for f in d.get('files') or ()]
                img['channels'] = d.get('colours') or {}
                why = why_pos or ('timepoint excluded' if int(t) in sel.t else None)
                if why:
                    img['excluded'] = why
                if d.get('time_s') is not None:
                    times.append(float(d['time_s']))
                out['images'].append(img)
                done += 1
                if status_cb is not None and done % 200 == 0:
                    status_cb(f'Reading the metadata of the images: {done} of {n_all}')
            first = first or {}
            pos = {'well': grp.well or grp.name, 'group': g, 'site': site}
            for k in ('stage_known', 'stage_x_um', 'stage_y_um', 'width_px', 'height_px', 'bits',
                      'dtype', 'um_per_px', 'objective', 'protocol', 'z_planes', 'z_step_um',
                      'levels', 'shading_position', 'shading_run'):
                if first.get(k) is not None:
                    pos[k] = first[k]
            pos['channels'] = list(p.colours)
            pos['timepoints'] = len(p.timepoints)
            if times:
                pos['first_time_s'], pos['last_time_s'] = min(times), max(times)
            if why_pos:
                pos['excluded'] = why_pos
            out['positions'].append(pos)
    return out


def _mm(um) -> str:
    return f'{float(um) / 1000:.3f}' if isinstance(um, (int, float)) else ''


def _hms(s) -> str:
    if not isinstance(s, (int, float)):
        return ''
    s = int(round(float(s)))
    return f'{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}'


def _span(vals, unit='', fmt='{:.4g}') -> str:
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    if not vals:
        return ''
    lo, hi = min(vals), max(vals)
    return (fmt.format(lo) if lo == hi else f'{fmt.format(lo)} to {fmt.format(hi)}') + unit


def metadata_section(meta: dict, title: str) -> str:
    """The image metadata as HTML: positions, what each channel recorded
    over the images, every image (folded), and the whole record as JSON."""
    pos, imgs = meta.get('positions') or [], meta.get('images') or []
    P = [title, '<p>The metadata recorded with every acquired image of the processed wells: '
         f'{len(pos)} positions (fields) and {len(imgs)} images (position x timepoint)'
         + (f', of which {sum(1 for i in imgs if i.get("excluded"))} were excluded by the '
            'operator' if any(i.get('excluded') for i in imgs) else '')
         + '. Stage coordinates are those recorded by the stage; times are from the start of '
         f'the run. The complete record is in <code>{METADATA_FILE}</code> beside this report '
         'and is embedded in this file as JSON (element <code>image-metadata</code>).</p>']
    rows = []
    for p in pos[:TABLE_ROWS]:
        rows.append([p.get('well', ''), p.get('site', ''), _mm(p.get('stage_x_um')),
                     _mm(p.get('stage_y_um')),
                     f'{p["width_px"]} x {p["height_px"]}' if p.get('width_px') else '',
                     p.get('bits', ''), f'{p["um_per_px"]:.4g}' if p.get('um_per_px') else '',
                     ', '.join(p.get('channels') or ()), p.get('z_planes', ''),
                     p.get('timepoints', ''),
                     (f'{_hms(p.get("first_time_s"))} to {_hms(p.get("last_time_s"))}'
                      if p.get('first_time_s') is not None else ''),
                     p.get('excluded', '')])
    P.append('<h3>Positions</h3>' + _table(
        ['Well', 'Site', 'Stage X (mm)', 'Stage Y (mm)', 'Image (px)', 'Stored bits', 'µm / px',
         'Channels', 'Z planes', 'Timepoints', 'First to last image (h:mm:ss)', 'Excluded'], rows))
    if len(pos) > TABLE_ROWS:
        P.append(f'<p class="sub">The first {TABLE_ROWS} of {len(pos)} positions are listed; '
                 f'all are in <code>{METADATA_FILE}</code>.</p>')
    # each channel over the images: what was recorded, and its range
    chans: dict = {}
    for i in imgs:
        for c, v in (i.get('channels') or {}).items():
            chans.setdefault(c, []).append(v if isinstance(v, dict) else {})
    if chans:
        rows = [[c, _name(c), len(vs), str(next((v.get('light') for v in vs if v.get('light')), '')),
                 _span([v.get('exposure_ms') for v in vs]),
                 _span([v.get('gain_db') for v in vs]), _span([v.get('led_ma') for v in vs]),
                 _span([v.get('binning') for v in vs], fmt='{:.0f}'),
                 _span([v.get('planes') for v in vs], fmt='{:.0f}'),
                 _span([z for v in vs for z in (v.get('z_um') or ())], fmt='{:.2f}'),
                 _span([v.get('z_offset_um') for v in vs])]
                for c, vs in chans.items()]
        P.append('<h3>Channels as recorded with the images</h3>' + _table(
            ['Channel', 'Modality', 'Images', 'Light', 'Exposure (ms)', 'Gain (dB)',
             'LED current (mA)', 'Binning', 'Z planes', 'Focus z (µm)', 'Z offset (µm)'],
            rows) + '<p class="sub">A single value: the same for every image; a range: the '
                    'smallest and largest recorded. The exposure is the one recorded with each '
                    'frame where the files hold it, otherwise the channel\'s setting.</p>')
    rows = []
    for i in imgs[:TABLE_ROWS]:
        ch = i.get('channels') or {}
        rows.append([i.get('well', ''), i.get('site', ''), i.get('timepoint', ''),
                     _hms(i.get('time_s')), _mm(i.get('stage_x_um')), _mm(i.get('stage_y_um')),
                     _span(i.get('z_um') or (), fmt='{:.2f}'),
                     '; '.join(f'{c} {v.get("exposure_ms"):.4g} ms' for c, v in ch.items()
                               if isinstance(v, dict)
                               and isinstance(v.get('exposure_ms'), (int, float))),
                     ', '.join(i.get('files') or ()), i.get('excluded', '')])
    P.append(f'<details><summary>Every image ({len(imgs)})</summary>' + _table(
        ['Well', 'Site', 'Timepoint', 'Time (h:mm:ss)', 'Stage X (mm)', 'Stage Y (mm)',
         'Focus z (µm)', 'Exposure', 'File(s), from the run\'s folder', 'Excluded'], rows)
        + (f'<p class="sub">The first {TABLE_ROWS} of {len(imgs)} images are listed; all are in '
           f'<code>{METADATA_FILE}</code>.</p>' if len(imgs) > TABLE_ROWS else '')
        + '</details>')
    body = json.dumps(meta, default=str, separators=(',', ':'))
    if len(body) > EMBED_BYTES:
        body = json.dumps(dict(meta, images=None, images_in=METADATA_FILE),
                          default=str, separators=(',', ':'))
        P.append(f'<p class="sub">The per-image list is too large to embed here; it is in '
                 f'<code>{METADATA_FILE}</code>.</p>')
    P.append('<script type="application/json" id="image-metadata">'
             + body.replace('</', '<\\/') + '</script>')
    return '\n'.join(P)


# ------------------------------------------------------------- the steps

def steps(f: dict) -> list[dict]:
    """The operations in the order they were applied: ``{'title', 'to'
    (channels), 'state' ('applied' | 'not applied' | 'in part'), 'text'
    (methods prose, HTML), 'params' [(name, value)], 'outcome' (what it did
    on this run, HTML)}``."""
    import even_out
    import seamless
    import tile_sweep
    import time_level
    chans = f['channels']
    out = []

    def add(title, to, state, text, params=(), outcome=''):
        out.append({'title': title, 'to': list(to), 'state': state, 'text': text,
                    'params': list(params), 'outcome': outcome})

    # 1. what was left out
    rej = f['rejected']
    gone = []
    if rej.get('wells'):
        gone.append(f'wells {_list(rej["wells"])}')
    if rej.get('tiles'):
        gone.append('tiles ' + '; '.join(f'{w}: {_list(t)}' for w, t in rej['tiles'].items()))
    if rej.get('timepoints'):
        gone.append(f'timepoints {_list(rej["timepoints"])}')
    if rej.get('z_planes'):
        gone.append(f'z planes {_list(rej["z_planes"])}')
    if rej.get('colours'):
        gone.append(f'channels {_list(rej["colours"])}')
    add('Data selection', chans, 'applied',
        'Images excluded by the operator before processing were not read. All other '
        'acquired images were processed. The acquired (raw) files were opened read-only '
        'and were not modified.',
        outcome=('Excluded: ' + _e('; '.join(gone)) + '.') if gone
        else 'No images were excluded.')

    # 2. run-wide flat field
    measured = [c for c in chans if 'not ' not in str(f['gains'].get(c, 'not '))[:4]
                and c not in f['around'] and f['gains'].get(c)]
    declined = [c for c in chans if str(f['gains'].get(c, '')).startswith('not corrected')]
    add('Run-wide flat-field correction', measured or declined,
        'applied' if measured else 'not applied',
        'For channels without a per-field correction, a single multiplicative flat field '
        'per channel was estimated from the tiles of all wells at the first timepoint, '
        'either as the illumination pattern shared by all fields or from the intensity '
        'ratios of the same specimen region imaged in overlapping tiles (a fourth-order '
        'polynomial in the logarithm). The estimate was accepted only if it was consistent '
        'between two independent halves of the fields; no flat field was inferred from '
        'image background. Tiles were divided by the accepted flat field.',
        outcome=''.join(
            f'<div><b>{_e(c)}</b>: '
            + ('declined. No illumination pattern consistent between independent halves of '
               'the fields could be estimated, and the overlaps were insufficient; the channel '
               'was left as acquired.' if c in declined else 'a flat field was estimated and '
               'divided out.') + '</div>'
            for c in chans if c in measured or c in declined)
        + ('<div class="sub">The record of each estimate is given at the end of this '
           'report.</div>' if measured or declined else '')
        or 'Not applicable to the channels processed.')

    # 2b. transmitted light in fluorescence
    if f['bleed']:
        import bleed as bleed_mod
        cols = list(f['bleed'])
        ref = next(iter(f['bleed'].values()))
        add('Removal of transmitted-light background from fluorescence', cols, 'in part',
            'Fluorescence images acquired at low signal contain a weak image of the specimen '
            'vessel formed by light reaching the detector along the transmitted-light path. '
            'This contribution has the spatial distribution of the brightfield image of the '
            'same field. For each tile, the fluorescence image <i>F</i> was modelled as '
            '<i>F</i> = <i>a</i>&middot;<i>B</i> + <i>b</i> + <i>S</i>, where <i>B</i> is the '
            f'{_e(_name(ref))} image of the same position, timepoint and z plane and <i>S</i> '
            '&ge; 0 the fluorescence signal. The coefficients <i>a</i> and <i>b</i> were '
            'estimated by iteratively reweighted least squares on smoothed, subsampled images '
            'with an asymmetric weight function, so that pixels above the regression line '
            '(fluorescence) did not contribute; saturated brightfield pixels were excluded. '
            '<i>a</i>&middot;(<i>B</i> &minus; median(<i>B</i>)) was subtracted from <i>F</i>, '
            'which removes the pattern and preserves the image level. The correction was '
            'declined for a tile when brightfield explained less than '
            f'{bleed_mod.MIN_EXPLAINED * 100:g} % of the background variance or <i>a</i> was '
            'outside the accepted range.',
            [('Reference channel', ref),
             ('Smoothing before the fit', f'Gaussian, sigma {bleed_mod.SMOOTH:g} px (950 px field)'),
             ('Rejection of residuals', f'above {bleed_mod.ABOVE:g}, below {bleed_mod.BELOW:g} robust widths'),
             ('Accepted range of a', f'{bleed_mod.FACTOR[0]:g} to {bleed_mod.FACTOR[1]:g}'),
             ('Minimum variance explained', f'{bleed_mod.MIN_EXPLAINED * 100:g} %')],
            'Evaluated for every tile of ' + _e(_list(cols)) + '; applied where the criteria '
            'were met.')

    # 3. per-field illumination
    div = [c for c, m in f['around'].items() if m == 'divide']
    sub = [c for c, m in f['around'].items() if m == 'subtract']
    quark = [c for c in ((f['flatten'] or {}).get('colours') or []) if c not in f['around']]
    if div or sub:
        add('Per-field illumination model for round wells', div + sub, 'applied',
            'In round wells the illumination of a field is dominated by the liquid meniscus, '
            'which acts as a lens: a bright core with concentric rings near the well centre '
            'and a fall-off towards the wall in transmitted light, and a bright central disc '
            'with a dark spot on the optical axis in darkfield. This component is close to '
            'rotationally symmetric, whereas the specimen is not. For each tile, the centre of '
            'the pattern was located as the extremum of a difference-of-Gaussians filter '
            'within a small window around its expected position (derived from the well centre '
            'given by the plate geometry). The image was sampled in concentric rings about '
            'that centre, each ring divided into angular sectors; the median of each sector '
            'was computed, and for each ring a constant plus a first angular harmonic '
            '(<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> cos &theta; + '
            '<i>b</i><sub>1</sub> sin &theta;) was fitted to the sector medians by iteratively '
            'reweighted least squares (Tukey biweight), so that sectors occupied by specimen '
            'were treated as outliers. The fitted coefficients were smoothed along the radius. '
            + (f'For {_e(_list(f["guided"]))} the centre was located in the brightfield image '
               'of the same field, the meniscus axis being common to all channels. '
               if f['guided'] else '')
            + 'The procedure was repeated once about the well centre on the corrected tile. '
            + ('For ' + _e(_list(_name(c) for c in div)) + ' the tile was divided by the '
               'modelled illumination <i>L</i>(<i>r</i>, &theta;) and rescaled so that its '
               'median inside the well was unchanged. ' if div else '')
            + ('For ' + _e(_list(_name(c) for c in sub)) + ' the modelled illumination above '
               'its level in a mid-radius annulus was subtracted. ' if sub else '')
            + 'Pixels outside the well were not modified.',
            [('Angular sectors per ring', even_out.WELL_SECTORS),
             ('Ring width at the centre', f'{even_out.WELL_RING:g} px at {even_out.WELL_SIDE} px '
                                          f'working size, increasing by '
                                          f'{even_out.WELL_GROW * 100:g} % of the radius'),
             ('Search window for the centre', f'{even_out.WELL_CORE * 100:g} % of the field'),
             ('First harmonic fitted beyond', f'{even_out.WELL_HARMONIC * 100:g} % of the field'),
             ('Limits of the multiplicative correction',
              f'{even_out.WELL_LIMITS[0]:.2f} to {even_out.WELL_LIMITS[1]:.2f}'),
             ('Region corrected', f'within {even_out.WELL_INSIDE * 100:g} % of the well radius'),
             ('Reference annulus (darkfield)',
              f'{even_out.WELL_ZONE[0] * 100:g} to {even_out.WELL_ZONE[1] * 100:g} % of the radius')],
            'Applied to every tile of ' + _e(_list(div + sub)) + '.')
    if quark:
        fl = f['flatten'] or {}
        add('Per-field flattening', quark, 'applied',
            'Each tile was divided by an illumination surface estimated from that tile alone '
            'with the field-flattening routine of the Quark library '
            f'(model: {_e(fl.get("model", "auto"))}, strength {_e(fl.get("strength", 1.0))}), '
            'and rescaled so that the median of its illuminated part was unchanged. A residual '
            'of the meniscus bright spot was then removed by dividing by the median radial '
            'profile about the spot.',
            [('Model', fl.get('model', 'auto')), ('Strength', fl.get('strength', 1.0)),
             ('Radial second pass', f'to {even_out.SPOT_REACH * 100:g} % of the field, correction '
                                    f'limited to {even_out.SPOT_LIMITS[0]:g} - '
                                    f'{even_out.SPOT_LIMITS[1]:g}')],
            'Applied to every tile of ' + _e(_list(quark)) + '.')
    if not (div or sub or quark):
        add('Per-field illumination correction', chans, 'not applied',
            'No per-field illumination correction was requested.')

    # 3b. what every well shares
    if f['shared_on']:
        import data_viewer as dv
        got = [c for c, w in f['shared'].items() if 'could not be measured' not in str(w)]
        add('Illumination component common to all wells', got or chans,
            'applied' if got else 'not applied',
            'After the per-field corrections, the residual illumination at a given tile '
            'position is largely the same in every well of the plate (ring structure at the '
            'edge of the meniscus profile, reduced intensity adjacent to the wall, fixed '
            'patterning of the illumination), whereas the specimen differs between wells. This '
            'common component was estimated for each channel and tile position as the '
            'pixel-wise median over all wells of the corrected tiles, each normalised to its '
            'level inside the well (divided by it for transmitted light; level subtracted for '
            'darkfield and fluorescence) and aligned on the well centre. The estimate was '
            'smoothed with a Gaussian restricted to valid pixels (for darkfield beyond the '
            'scale of the ring-light reflections, whose positions differ between wells). It was '
            f'computed at every {dv.SHARED_EVERY}th timepoint on tiles reduced to about '
            f'{dv.SHARED_SIDE} px, interpolated linearly in time, and divided out of '
            '(transmitted light) or subtracted from (darkfield, fluorescence) every tile.',
            [('Minimum number of wells', even_out.SHARED_MIN),
             ('Sampling in time', f'every {dv.SHARED_EVERY}th timepoint, linear interpolation'),
             ('Smoothing', f'sigma {even_out.SHARED_SMOOTH["divide"]:g} px transmitted light, '
                           f'{even_out.SHARED_SMOOTH["darkfield"]:g} px darkfield, '
                           f'{even_out.SHARED_SMOOTH["subtract"]:g} px fluorescence (950 px field)'),
             ('Limits of the multiplicative correction',
              f'{even_out.SHARED_LIMITS[0]:g} to {even_out.SHARED_LIMITS[1]:g}')],
            ''.join(f'<div><b>{_e(c)}</b>: '
                    + _e(re.sub(r'^.*?\(the median', 'median', str(w)).rstrip(')')) + '</div>'
                    for c, w in f['shared'].items()))

    # 4. registration, levelling, blending
    ref = f['reference']
    add('Tile registration', chans, 'applied' if max(f['tiles'] or [1]) > 1 else 'not applied',
        'The tiles of each well were registered once, at the first processed timepoint of '
        'that well, by phase correlation of every pair of overlapping tiles'
        + (' using up to three channels jointly (transmitted light preferred)'
           if ref == 'auto' else f' in the {_e(ref)} channel')
        + '. Tile positions were obtained by a global least-squares solution over all '
        'accepted pairwise displacements, with the recorded stage positions constraining '
        'tiles that could not be matched. The same positions were used for every channel, '
        'z plane and timepoint of the well, so that channels and timepoints remain in '
        'register.',
        [('Reference channel', ref),
         ('Minimum phase-correlation response', seamless.MIN_RESPONSE),
         ('Maximum accepted displacement', f'{seamless.MAX_SHIFT_FRAC * 100:g} % of the overlap'),
         ('Minimum share of overlaps matched by a nominated reference',
          f'{seamless.REF_MIN_SHARE * 100:g} %')],
        f'{len(f["wells"])} wells, {_list(f["tiles"])} tiles per well.')
    one = [c for c in chans if c in div or c in quark]
    rest = [c for c in chans if c not in one]
    add('Intensity levelling between tiles', chans,
        'applied' if max(f['tiles'] or [1]) > 1 else 'not applied',
        'Residual intensity differences between tiles were estimated from the regions '
        'imaged in two tiles, excluding saturated and near-black blocks, and solved for all '
        'tiles simultaneously by robust least squares. '
        + (f'For {_e(_list(one))}, whose tiles had been corrected individually, one '
           f'multiplicative factor per tile was fitted (mean factor 1). ' if one else '')
        + (f'For {_e(_list(rest))}, a pattern common to all tiles (polynomial of order '
           f'{seamless.SHARED_ORDER}) and a correction of order {seamless.ORDER} per tile were '
           f'fitted, followed by a smooth per-tile field that brings each tile to the mean of '
           f'all tiles where they overlap. ' if rest else '')
        + 'Levelling was computed independently for each channel.',
        [('Comparison block', f'{seamless.BLOCK} px'), ('Fine-levelling cell', f'{seamless.FINE} px')])
    add('Blending', chans, 'applied' if max(f['tiles'] or [1]) > 1 else 'not applied',
        'Registered tiles were merged by two-band blending: low spatial frequencies were '
        f'feathered across the whole overlap, high spatial frequencies over {seamless.NARROW} px '
        'at the seam, which avoids both visible seams and doubling of fine structure. Canvas '
        'pixels not covered by any tile were set to zero.',
        [('Width of the high-frequency transition', f'{seamless.NARROW} px')])

    # 5. darkfield petals
    df = [c for c in chans if c == 'DF']
    if f['petals_on'] and df:
        s = f['stats'].get('DF', {})
        add('Removal of ring-light reflections in darkfield', df, 'applied',
            'Darkfield images of round wells contain a periodic series of specular '
            'reflections of the ring illuminator at the meniscus and well wall, centred on the '
            'well. The stitched image was resampled to polar coordinates about the well centre; '
            'the angular period of the pattern was taken from the dominant angular frequency '
            'of the annulus containing it (evaluated over the full turn and over each half '
            'turn). The intensity above a running low percentile along the angle was taken as '
            'the excess. Each reflection was located, the reflections were resampled to a '
            'common angular phase, and the shape of each was estimated as the median of itself '
            'and its neighbours, so that specimen structure, which differs between reflections, '
            'is rejected. The shape was scaled to each reflection in radial bands by the median '
            'ratio and subtracted, limited to the excess present, so that no pixel was reduced '
            'below the local level between reflections. The correction was declined, and the '
            'image left unchanged, when no significant periodicity was detected.',
            [('Angular samples', even_out.RIM_THETA),
             ('Periods searched', f'{even_out.RIM_FREQS[0]} to {even_out.RIM_FREQS[1]} per turn'),
             ('Detection threshold', f'{even_out.RIM_PEAK:g} x the median spectral amplitude'),
             ('Annulus analysed', f'{even_out.RIM_BAND[0] * 100:g} to '
                                  f'{even_out.RIM_BAND[1] * 100:g} % of the well radius'),
             ('Neighbours per shape estimate', even_out.RIM_NEAR),
             ('Radial bands for scaling', even_out.RIM_BANDS)],
            f'Applied to {s.get("petals_applied", 0)} of {s.get("pictures", 0)} darkfield images; '
            f'declined for {s.get("petals_none", 0)} (no significant periodicity).'
            if s.get('petals_applied', 0) + s.get('petals_none', 0) else
            _e('; '.join(str(v) for v in f['petals_words'].values())))

    # 6. gradient sweep
    if f['sweep_on']:
        sw = [c for c in f['channels_made'] if tile_sweep.mode_of(c) is not None]
        n_s = sum(f['stats'].get(c, {}).get('swept', 0) for c in sw)
        n_n = sum(f['stats'].get(c, {}).get('not_swept', 0) for c in sw)
        add('Residual gradient correction', sw, 'in part' if n_s and n_n else
            ('applied' if n_s else 'not applied'),
            'Each stitched image of a transmitted-light or darkfield channel was tested for a '
            'residual large-scale intensity gradient. The image was divided into blocks; a '
            'block was classified as background when its texture did not exceed that of '
            'the quietest blocks and was consistent with spatially uncorrelated noise. The '
            'simplest surface (a plane, or a second-order surface when this reduced the '
            'residual substantially) was fitted robustly to the background blocks and divided '
            'out (transmitted light) or subtracted (darkfield). The correction was declined '
            'when background was insufficient or did not span the image, when the gradient was '
            'below 2 % or implausibly large, or when the background did not follow a smooth '
            'surface. Fluorescence channels were never modified by this step.',
            [('Blocks along the longer side', tile_sweep.BLOCKS),
             ('Minimum background', f'{tile_sweep.MIN_BACKGROUND * 100:g} % of blocks, spanning '
                                    f'{tile_sweep.MIN_SPAN * 100:g} % of the image'),
             ('Gradient corrected', f'between {tile_sweep.MIN_SIZE * 100:g} % and a factor of '
                                    f'{1 + tile_sweep.MAX_SIZE:g}'),
             ('Maximum scatter about the surface', f'{tile_sweep.MAX_SCATTER * 100:g} % of the gradient')],
            f'Applied to {n_s} images and declined for {n_n}.')

    # 7. optional steps
    if f['even_on']:
        add('Well-wise background equalisation', [c for c in chans if c in TRANSMITTED + ('DF',)],
            'applied',
            'The background of each stitched well was estimated once, at its first processed '
            'timepoint, from robust block medians excluding walls and empty canvas, and divided '
            'out (transmitted light) or subtracted (darkfield) at every timepoint.',
            outcome=''.join(f'<div><b>{_e(k)}</b>: {_e(v)}</div>' for k, v in f['evened'].items()))
    if f['denoise'] != 'off':
        add('Denoising', chans, 'applied',
            'Signal-dependent noise was characterised once per well and channel (variance as a '
            'linear function of intensity, from low-texture blocks). Images were '
            'variance-stabilised with the generalised Anscombe transform, denoised by non-local '
            'means (7 px patches, 11 px search window) and transformed back.',
            [('Strength', f['denoise'])],
            ''.join(f'<div><b>{_e(k)}</b>: {_e(v)}</div>' for k, v in list(f['denoised'].items())[:12]))
    if f['fused'] and 'BF+DF' in f['channels_made']:
        add('Fusion of brightfield and darkfield', ['BF+DF'], 'applied',
            'An additional channel was computed from the processed brightfield (or phase '
            'contrast) and darkfield images by Laplacian-pyramid fusion: at each scale and '
            'position the detail coefficient with the larger local energy was retained, and the '
            'coarsest level was taken from brightfield. The source channels were retained '
            'unchanged.')

    # 8. brightness through time
    if f['steady_on']:
        rows = f['steady']
        add('Temporal intensity normalisation', f['channels_made'],
            'applied' if rows else 'not applied',
            'To remove frame-to-frame intensity fluctuation (flicker) without removing genuine '
            'change, the level of each stitched image (median of the central '
            'region, excluding empty canvas) was measured for every timepoint of each well and '
            'channel. The trend of this series was estimated by a running median over '
            f'{time_level.WINDOW} timepoints, which rejects transient deviations and preserves '
            'sustained steps, followed by Gaussian smoothing (&sigma; = '
            f'{time_level.SMOOTH:g} timepoint) restricted to timepoints whose trend values '
            f'differ by less than {time_level.STEP * 100:g} %. Each image was multiplied by the '
            'ratio of trend to measured level. A factor deviating from 1 by more than '
            f'{time_level.LIMIT * 100:g} % was truncated at that limit, the deviation being '
            'treated as genuine. Series of fewer than '
            f'{time_level.MIN_POINTS} timepoints were not normalised.',
            [('Running-median window', f'{time_level.WINDOW} timepoints'),
             ('Smoothing', f'sigma {time_level.SMOOTH:g} timepoint, within {time_level.STEP * 100:g} %'),
             ('Maximum correction', f'{time_level.LIMIT * 100:g} %')],
            _table(['Channel', 'Wells', 'Median change between consecutive timepoints, before',
                    'after', 'Largest change, before', 'after', 'Largest factor applied'],
                   [[c, r['wells'], f'{r["typical_before"]:.2f} %', f'{r["typical_after"]:.2f} %',
                     f'{r["largest_before"]:.1f} %', f'{r["largest_after"]:.1f} %',
                     f'{r["largest_factor"]:.1f} %'] for c, r in rows.items()])
            if rows else 'The series were too short to normalise.')

    # 9. display
    add('Display settings (metadata only)', f['channels_made'], 'applied',
        'Black and white points and a colour look-up table per channel were stored as '
        'display metadata; for wells they were derived from the 0.5th and 99.8th percentiles '
        'of the central region of the image at the first processed timepoint and held fixed '
        'for the time series. Composite images assign each channel its nominal colour with '
        'weights that sum to at most one per colour component. These settings do not alter '
        'the stored pixel values of the single-channel images.')
    return out


def methods_paragraph(f: dict, st: list[dict], sw: dict) -> str:
    """A paragraph for a manuscript's methods section (plain text)."""
    n_t, n_w = len(f['timepoints']), len(f['wells'])
    acq = f['acquisition']
    parts = [f'Images of {n_w} well{"s" if n_w != 1 else ""} '
             f'({_list(f["channels"])}; {n_t} timepoint{"s" if n_t != 1 else ""}'
             + (f', {acq["interval_s"] / 60:.0f} min interval' if acq.get('interval_s') else '')
             + (f'; {f["um_per_px"]:.3g} \u00b5m per pixel' if f.get('um_per_px') else '') + ') '
             f'were processed with {sw["name"]}'
             + (f' (commit {sw["commit"]})' if sw.get('commit') else '') + '.']
    used = {s['title']: s for s in st if s['state'] != 'not applied'}
    if 'Run-wide flat-field correction' in used:
        parts.append('A flat field per channel, estimated from the tiles and accepted only '
                     'when consistent between independent halves of the fields, was divided out.')
    if 'Per-field illumination model for round wells' in used:
        div = [c for c, m in f['around'].items() if m == 'divide']
        sub = [c for c, m in f['around'].items() if m == 'subtract']
        parts.append('The meniscus-induced illumination of each tile was modelled as a '
                     'rotationally symmetric profile with a first angular harmonic about the '
                     'pattern centre, fitted robustly to sector medians of concentric rings'
                     + (f', and divided out ({_list(div)})' if div else '')
                     + (f'{" and" if div else ","} subtracted ({_list(sub)})' if sub else '') + '.')
    if 'Removal of transmitted-light background from fluorescence' in used:
        parts.append('A transmitted-light contribution to the fluorescence images was removed '
                     'by subtracting the brightfield image of the same field scaled by a '
                     'robustly fitted coefficient.')
    if 'Illumination component common to all wells' in used:
        parts.append('The residual illumination common to all wells at each tile position, '
                     'estimated as the median over wells of the corrected tiles, was removed.')
    if 'Per-field flattening' in used:
        parts.append(f'Tiles of {_list(used["Per-field flattening"]["to"])} were flattened '
                     f'individually with the Quark field-flattening routine.')
    if used.get('Tile registration'):
        parts.append('Tiles were registered once per well by phase correlation of their '
                     'overlaps with a global least-squares solution of the positions, '
                     'applied to all channels and timepoints, levelled from their overlaps '
                     'and merged by two-band blending.')
    if 'Removal of ring-light reflections in darkfield' in used:
        parts.append('Periodic ring-light reflections in darkfield were estimated in polar '
                     'coordinates about the well centre as the median shape of neighbouring '
                     'reflections and subtracted.')
    if 'Residual gradient correction' in used:
        parts.append('Residual large-scale gradients were removed by fitting a low-order '
                     'surface to background blocks where the fit met predefined criteria.')
    if 'Denoising' in used:
        parts.append('Images were denoised by non-local means after variance stabilisation '
                     '(generalised Anscombe transform).')
    if 'Temporal intensity normalisation' in used:
        parts.append('Frame-to-frame intensity fluctuation was removed per well and channel '
                     'by scaling each image to a running-median trend of the image level.')
    parts.append('Corrections were declined, leaving the image unchanged, whenever their '
                 'acceptance criteria were not met; raw data were not modified. Processing '
                 'parameters and per-image records are given in the accompanying report.')
    return ' '.join(parts)


# -------------------------------------------------------------- the page

CSS = '''
:root{--ink:#1c2430;--soft:#5b6675;--line:#dfe4ea;--bg:#f6f8fa;--card:#fff;--accent:#1f5f8b;
--ok:#1b7a4b;--okbg:#e4f5ec;--no:#6b7280;--nobg:#eef0f3;--part:#8a5a00;--partbg:#fdf1d8}
*{box-sizing:border-box}
body{font-family:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;color:var(--ink);
background:var(--bg);margin:0;line-height:1.55;font-size:15px}
.page{max-width:1040px;margin:0 auto;padding:36px 28px 60px}
header{border-bottom:3px solid var(--accent);padding-bottom:18px;margin-bottom:26px}
h1{font-size:28px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}
.sub{color:var(--soft);font-size:14px}
h2{font-size:20px;margin:38px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:16px;margin:0}
p{margin:.55em 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{font-size:12px;color:var(--soft);text-transform:uppercase;letter-spacing:.05em}
.card .v{font-size:20px;font-weight:600;margin-top:2px;overflow-wrap:anywhere}
.card .d{font-size:12.5px;color:var(--soft)}
.flow{display:flex;flex-wrap:wrap;gap:6px 4px;align-items:center;margin:14px 0 4px;font-size:13px}
.flow span{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:4px 11px}
.flow span.off{color:#9aa3ae;text-decoration:line-through;background:transparent}
.flow i{color:var(--soft);font-style:normal}
.step{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin:14px 0}
.step .head{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}
.num{color:var(--accent);font-weight:700;min-width:1.6em}
.pill{font-size:12px;font-weight:600;border-radius:999px;padding:2px 10px;white-space:nowrap}
.pill.applied{color:var(--ok);background:var(--okbg)}
.pill.not{color:var(--no);background:var(--nobg)}
.pill.part{color:var(--part);background:var(--partbg)}
.chan{font-size:12px;border:1px solid var(--line);border-radius:6px;padding:1px 7px;color:var(--soft);margin-right:4px}
.outcome{background:var(--bg);border-left:3px solid var(--accent);padding:8px 12px;margin-top:10px;font-size:14px;overflow-wrap:anywhere}
.outcome .lab{font-size:12px;color:var(--soft);text-transform:uppercase;letter-spacing:.05em}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0;background:var(--card)}
th,td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}
th{background:#eef2f6;font-weight:600}
table.params{width:auto;min-width:55%}
table.params td:first-child{color:var(--soft)}
.methods{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:14px 18px;font-family:Georgia,"Times New Roman",serif;font-size:15.5px}
.note{background:var(--partbg);border:1px solid #f0d9a0;border-radius:8px;padding:10px 14px;margin:14px 0;font-size:14px}
figure{margin:16px 0}
figure img{width:100%;border:1px solid var(--line);border-radius:8px;display:block}
figcaption{font-size:13px;color:var(--soft);margin-top:6px}
figcaption.ft{font-size:14.5px;font-weight:600;color:var(--ink);margin:0 0 6px}
figure img{cursor:zoom-in}
#lb{display:none;position:fixed;inset:0;background:rgba(10,14,20,.92);z-index:9;align-items:center;justify-content:center;cursor:zoom-out;overflow:auto}
#lb img{max-width:none;width:auto;max-height:none;border:0;border-radius:0}
#lb.fit img{max-width:98vw;max-height:98vh}
code{font-family:Consolas,"SFMono-Regular",monospace;font-size:13px;background:#eef1f4;padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
details{margin:10px 0}summary{cursor:pointer;color:var(--accent);font-weight:600}
footer{margin-top:44px;padding-top:14px;border-top:1px solid var(--line);color:var(--soft);font-size:12.5px}
@media print{body{background:#fff;font-size:11pt}.page{max-width:none;padding:0}.step,figure,table{break-inside:avoid}
details{display:block}details>summary{display:none}}
'''


def _table(head, rows, cls='') -> str:
    return (f'<table class="{cls}"><tr>' + ''.join(f'<th>{_e(h)}</th>' for h in head) + '</tr>'
            + ''.join('<tr>' + ''.join(f'<td>{_e(v)}</td>' for v in r) + '</tr>' for r in rows)
            + '</table>')


def _card(k, v, d='') -> str:
    return (f'<div class="card"><div class="k">{_e(k)}</div><div class="v">{_e(v)}</div>'
            + (f'<div class="d">{_e(d)}</div>' if d else '') + '</div>')


FIG_WELLS = 6           # wells shown before and after, at most
FIG_SIDE = 760          # px: width of one panel
DETAIL = 0.22           # of the well's picture: the side of the magnified region


def _jpeg(img) -> str:
    import cv2
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode('ascii') if ok else ''


def _panel(a, label: str, side: int, inner=None):
    """A grey picture of ``a`` scaled between the 0.5th and 99.8th
    percentiles of its middle (``inner``), ``side`` px wide, labelled."""
    import cv2
    import numpy as np
    import data_viewer as dv
    a = np.asarray(a, dtype=np.float32)
    lo, hi = dv.auto_range(a, inner=inner)
    im = np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    k = side / float(im.shape[1])
    im = cv2.resize(im, (side, max(int(round(im.shape[0] * k)), 1)),
                    interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(im, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return im


def _sheet(rows):
    """Panels in rows (lists of pictures of one height each), white gaps."""
    import numpy as np
    out = []
    for r in rows:
        h = min(p.shape[0] for p in r)
        parts = []
        for i, p in enumerate(r):
            if i:
                parts.append(np.full((h, 10, 3), 255, np.uint8))
            parts.append(p[:h])
        out.append(np.hstack(parts))
    w = max(r.shape[1] for r in out)
    padded = []
    for r in out:
        if r.shape[1] < w:
            r = np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)])
        padded.append(r)
        padded.append(np.full((10, w, 3), 255, np.uint8))
    return np.vstack(padded[:-1])


def _as_acquired(cat, well, colours, t, sel):
    """The well as acquired at timepoint ``t``: its tiles where the stage
    put them, blended, nothing corrected, full size: {colour: picture}."""
    import data_viewer as dv
    gone = sel.tiles_of(well)
    out = {}
    for c in colours:
        try:
            m = dv.well_mosaic(cat, well, c, t, None, 0, method='stage', shading='none',
                               max_pixels=dv.FILE_PIXELS, exclude=gone)
            out[c] = m.image
        except Exception:
            pass
    return out


def _align(moving, fixed):
    """``moving`` shifted onto ``fixed`` (two pictures of one well; the
    stage positions and the stitched positions differ by a few px)."""
    import cv2
    import numpy as np
    h, w = min(moving.shape[0], fixed.shape[0]), min(moving.shape[1], fixed.shape[1])
    a, b = moving[:h, :w].astype(np.float32), fixed[:h, :w].astype(np.float32)
    try:
        hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 8)  # noqa: E731
        (dx, dy), _r = cv2.phaseCorrelate(hp(b), hp(a))
    except Exception:
        dx = dy = 0.0
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(moving.astype(np.float32), M, (fixed.shape[1], fixed.shape[0]),
                          flags=cv2.INTER_LINEAR, borderValue=0)


def _detail_box(img, inner_frac=0.6):
    """Where to magnify: the square of side ``DETAIL`` of the picture's
    height, within its middle, with the most structure."""
    import cv2
    import numpy as np
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape
    side = max(int(DETAIL * h), 32)
    tex = cv2.GaussianBlur(np.abs(a - cv2.GaussianBlur(a, (0, 0), 3)), (0, 0), side / 4.0)
    m = np.zeros_like(tex, bool)
    dy, dx = int(h * (1 - inner_frac) / 2), int(w * (1 - inner_frac) / 2)
    m[dy + side // 2:h - dy - side // 2, dx + side // 2:w - dx - side // 2] = True
    if not m.any():
        return (w - side) // 2, (h - side) // 2, side
    y, x = np.unravel_index(int(np.argmax(np.where(m, tex, -1))), tex.shape)
    return int(x - side // 2), int(y - side // 2), side


def comparisons(folder: str, doc: dict, cat=None, steps_of_well: bool = True):
    """The before-and-after figures: [(title, JPEG base64, caption)], for
    up to ``FIG_WELLS`` wells at their middle timepoint (every channel, as
    acquired and as processed, and a magnified region), and for the first
    well the effect of each step. [] when they cannot be made."""
    import numpy as np
    import tifffile
    import data_viewer as dv
    recs = [r for r in doc.get('files', ()) if not r.get('removed')]
    if not recs:
        return []
    if cat is None:
        cat = dv.open_folder(doc.get('source') or '')
    sel = dv.Selection.from_json({'rejected': doc.get('rejected') or {}})
    wells = list(dict.fromkeys(r['well'] for r in recs))
    out = []
    for well in wells[:FIG_WELLS]:
        try:
            mine = sorted((r for r in recs if r['well'] == well), key=lambda r: int(r['timepoint']))
            rec = mine[len(mine) // 2]
            path = os.path.join(folder, *str(rec['file']).split('/'))
            if not os.path.isfile(path):
                continue
            cols, zs = list(rec['colours']), list(rec.get('z_planes') or [1])
            t = int(rec['timepoint']) - 1
            inner = dv.well_inner(cat, well)
            with tifffile.TiffFile(path) as tf:
                done = {c: tf.pages[(len(zs) // 2) * len(cols) + i].asarray()
                        for i, c in enumerate(cols)}
            raw = _as_acquired(cat, well, [c for c in cols if c in cat.colours], t, sel)
            ref_c = next((c for c in cols if c in raw), None)
            shift_ref = done[ref_c] if ref_c else None
            raw = {c: _align(v, shift_ref) for c, v in raw.items()} if shift_ref is not None else raw
            side = FIG_SIDE
            rows, det = [], []
            x0, y0, dside = _detail_box(done[ref_c] if ref_c else done[cols[0]])
            for c in cols:
                after = _panel(done[c], f'{c}  processed', side, inner)
                if c not in raw:
                    # (a computed channel: made the same way from the acquired images)
                    try:
                        import enhance
                        base = enhance.fuse_base(list(raw)) if c == enhance.FUSED else None
                        if base and 'DF' in raw:
                            raw[c] = enhance.fuse(raw[base], raw['DF'])
                    except Exception:
                        pass
                if c in raw:
                    before = _panel(raw[c], f'{c}  as acquired' + (' (fused from the acquired images)'
                                                                   if c not in cat.colours else ''),
                                    side, inner)
                else:
                    before = np.full_like(after, 246)
                    import cv2
                    cv2.putText(before, f'{c}: a channel computed in processing', (8, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
                rows.append([before, after])
                if c in raw:
                    crop = lambda a: np.asarray(a)[y0:y0 + dside, x0:x0 + dside]  # noqa: E731
                    det.append([_panel(crop(raw[c]), f'{c}  as acquired (detail)', side // 2 + 60),
                                _panel(crop(done[c]), f'{c}  processed (detail)', side // 2 + 60)])
            um = rec.get('um_per_px')
            out.append((f'Well {well}, timepoint {rec["timepoint"]}', _jpeg(_sheet(rows)),
                        f'Well {well} at timepoint {rec["timepoint"]} of {len(mine)}, every channel: '
                        f'left as acquired (tiles placed at their recorded stage positions and '
                        f'blended, no correction), right as processed and saved. Each panel is '
                        f'displayed between the 0.5th and 99.8th percentiles of the central 60 % of '
                        f'its own image, so the two panels of a pair do not share a grey scale. '
                        f'Click an image to enlarge it.'))
            if det:
                pair = [p for r in det for p in r]
                rows2 = [pair[i:i + 4] for i in range(0, len(pair), 4)]
                out.append((f'Well {well}: detail', _jpeg(_sheet(rows2)),
                            f'The region of well {well} with the most structure, magnified '
                            f'({dside} x {dside} px'
                            + (f', {dside * float(um):.0f} x {dside * float(um):.0f} \u00b5m' if um else '')
                            + '), as acquired and as processed, each channel: fine structure is '
                            'retained by the corrections.'))
            if steps_of_well and well == wells[0]:
                st = _step_figure(cat, doc, well, t, rec, done, raw, sel, inner)
                if st is not None:
                    out.append(st)
        except Exception:
            continue
    return out


def _step_figure(cat, doc, well, t, rec, done, raw, sel, inner):
    """The effect of each step on one well at one timepoint: as acquired,
    after the corrections of every field, after the pattern all wells
    share, and as saved (reflections, gradient check, steady brightness)."""
    import data_viewer as dv
    cols = [c for c in rec['colours'] if c in raw]
    if not cols:
        return None
    kw = dict(shading=bool(doc.get('shading')), petals=bool(doc.get('darkfield_petals')),
              flatten=doc.get('field_flatten'), bleed=bool(doc.get('transmitted_bleed')))
    stages = [('As acquired', {c: raw[c] for c in cols})]
    t0 = int(min(int(r['timepoint']) for r in doc['files'] if r['well'] == well)) - 1
    try:
        fx = dv.run_fixes(cat, cols, sel, None, shared=False, **kw)
        if any(v is not None for v in fx.values()):
            got = dv.process_planes(cat, well, t, cols, fx, sel, level=0, z='mid', anchor_t=t0)
            stages.append(('Corrections of each field', {c: got['planes'][(0, c)] for c in got['colours']}))
        if doc.get('shared_pattern'):
            fx2 = dv.run_fixes(cat, cols, sel, None, shared=True, **kw)
            got2 = dv.process_planes(cat, well, t, cols, fx2, sel, level=0, z='mid', anchor_t=t0)
            stages.append(('+ pattern shared by all wells',
                           {c: got2['planes'][(0, c)] for c in got2['colours']}))
    except Exception:
        pass
    stages.append(('As saved (all steps)', {c: done[c] for c in cols}))
    if len(stages) < 3:
        return None
    n = len(stages)
    side = max(int(1520 / n) - 10, 200)
    rows = []
    for c in cols:
        rows.append([_panel(v[c], f'{c}  {name}', side, inner) if c in v else None
                     for name, v in stages])
        rows[-1] = [p for p in rows[-1] if p is not None]
    return (f'Well {well}: the effect of each step', _jpeg(_sheet(rows)),
            f'Well {well} at timepoint {rec["timepoint"]}, each channel after successive stages of '
            f'the processing, left to right: ' + '; '.join(name for name, _v in stages)
            + '. The last column includes the steps applied to the stitched image (removal of '
            'ring-light reflections, residual gradient correction, temporal normalisation). Each '
            'panel has its own grey scale.')


def json_ld(f: dict, st: list[dict], sw: dict, folder: str) -> dict:
    """The processing as a schema.org ``CreateAction`` (for an RO-Crate)."""
    return {
        '@context': 'https://schema.org/',
        '@type': 'CreateAction',
        'name': f'Image processing of {f.get("run") or "a run"}',
        'description': methods_paragraph(f, st, sw),
        'startTime': f.get('started'), 'endTime': f.get('ended'),
        'actionStatus': 'CompletedActionStatus' if f['complete'] else 'ActiveActionStatus',
        'instrument': {'@type': 'SoftwareApplication', 'name': sw['name'],
                       'softwareVersion': sw.get('commit') or 'unknown',
                       'softwareRequirements': [f'{k} {v}' for k, v in sw['libraries'].items()]},
        'object': {'@type': 'Dataset', 'name': f.get('run'), 'description': 'acquired (raw) images',
                   'identifier': f.get('source'),
                   **({'size': f'{f["images_acquired"]} images (position x timepoint)'}
                      if f.get('images_acquired') else {})},
        'result': {'@type': 'Dataset', 'name': os.path.basename(folder.rstrip('\\/')),
                   'description': 'processed images',
                   'hasPart': [{'@type': 'Dataset', 'name': v} for v in f['folders'].values()]
                   + ([{'@type': 'File', 'name': METADATA_FILE, 'encodingFormat': 'application/json',
                        'description': 'metadata of every acquired image (stage position, time, '
                                       'z, exposure, gain, LED current, binning per channel)'}]
                      if f.get('images_acquired') else [])},
        'actionProcess': [{'@type': 'HowToStep', 'position': i + 1, 'name': s['title'],
                           'text': re.sub(r'<[^>]+>', '', s['text']).replace('&theta;', 'theta')
                           .replace('&sigma;', 'sigma'),
                           'additionalProperty': [{'@type': 'PropertyValue', 'name': str(k),
                                                   'value': str(v)} for k, v in s['params']]}
                          for i, s in enumerate(st) if s['state'] != 'not applied'],
    }


def build(folder: str, cat=None, figures: bool = True, meta: dict | None = None,
          status_cb=None) -> str:
    """The report of the processed folder as one HTML page (``meta``: the
    image metadata, ``image_metadata``; None: not in the report)."""
    doc = _read_json(os.path.join(folder, 'processing.json'))
    if not isinstance(doc, dict):
        raise ValueError(f'{folder} has no processing.json: not a processed folder')
    exp = _read_json(os.path.join(str(doc.get('source') or ''), 'experiment.json'))
    f = facts(doc, exp if isinstance(exp, dict) else None)
    if meta:
        f['images_acquired'] = len(meta.get('images') or ())
    st = steps(f)
    sw = _software()
    acq = f['acquisition']
    n_t = len(f['timepoints'])
    P = []
    P.append('<header><h1>Image processing report</h1>'
             f'<div class="sub">Run <b>{_e(f.get("run") or "")}</b> &middot; processed folder '
             f'<code>{_e(os.path.basename(folder.rstrip(chr(92) + "/")))}</code> &middot; report '
             f'generated {_e(time.strftime("%Y-%m-%d %H:%M"))}</div></header>')
    if not f['complete']:
        P.append('<div class="note"><b>The processing had not finished</b> when this report '
                 'was written: it describes the files made so far.</div>')
    P.append('<p>This report documents the operations applied to the acquired images to '
             'produce the processed images in this folder: the source data, each processing '
             'step in the order of application with its parameters and its outcome on this '
             'data set, the files produced, and the software used. It is generated from the '
             'record written during processing (<code>processing.json</code>) and is intended '
             'for a methods section or as documentation within a research object (RO-Crate).</p>')
    P.append('<div class="cards">'
             + _card('Wells', len(f['wells']), _list(f['wells'][:6]) + (' ...' if len(f['wells']) > 6 else ''))
             + _card('Timepoints', n_t,
                     f'every {acq["interval_s"] / 60:.0f} min' if acq.get('interval_s') else '')
             + _card('Channels', len(f['channels_made']), ', '.join(f['channels_made']))
             + _card('Tiles per well', _list(f['tiles']) if f['tiles'] else '1')
             + _card('Pixel size', f'{f["um_per_px"]:.4g} \u00b5m' if f.get('um_per_px') else 'n/a',
                     f'{f["size"][0]} x {f["size"][1]} px per well' if f.get('size') else '')
             + _card('Images processed', f['files'], 'well x timepoint')
             + '</div>')
    P.append('<div class="flow">' + '<i>&rarr;</i>'.join(
        f'<span class="{"off" if s["state"] == "not applied" else ""}">{_e(s["title"])}</span>'
        for s in st) + '</div><div class="sub">Order of operations; struck through: not applied '
        'in this processing.</div>')

    n_sec = [0]

    def sec(title):
        n_sec[0] += 1
        return f'<h2>{n_sec[0]}. {title}</h2>'
    if figures and status_cb is not None:
        status_cb('Making the before-and-after figures of the report...')
    figs = comparisons(folder, doc, cat) if figures else []
    if figs:
        P.append(sec('Before and after')
                 + '<p>Each processed well beside the same well as acquired, for every channel, '
                 'followed by a magnified region and, for the first well, the effect of each stage '
                 'of the processing. Click any image to view it full size.</p>')
        for title, b64, cap in figs:
            P.append(f'<figure><figcaption class="ft">{_e(title)}</figcaption>'
                     f'<img alt="{_e(title)}" src="data:image/jpeg;base64,{b64}">'
                     f'<figcaption>{_e(cap)}</figcaption></figure>')
        n_w = len(f['wells'])
        if n_w > FIG_WELLS:
            P.append(f'<p class="sub">The first {FIG_WELLS} of {n_w} wells are shown.</p>')
    P.append(sec('Methods text') + '<p class="sub">A paragraph summarising the processing, '
             'for adaptation in a manuscript.</p>'
             f'<div class="methods">{_e(methods_paragraph(f, st, sw))}</div>')

    P.append(sec('Source data'))
    rows = [('Acquired data (unchanged)', f.get('source') or ''),
            ('Protocol', acq.get('name')), ('Labware', acq.get('labware')),
            ('Objective', acq.get('objective')),
            ('Pixel size', f'{f["um_per_px"]:.4g} \u00b5m per pixel' if f.get('um_per_px') else None),
            ('Acquisition started', acq.get('started')),
            ('Timepoints acquired', acq.get('timepoints')),
            ('Interval', f'{acq["interval_s"]:.0f} s' if acq.get('interval_s') else None),
            ('Autofocus', f'at every timepoint ({acq["autofocus"]})' if acq.get('autofocus') else None),
            ('Camera', acq.get('camera_auto')), ('Raw file format', acq.get('saved_as'))]
    P.append(_table(['Item', 'Value'], [r for r in rows if r[1] not in (None, '')], 'params'))
    if acq.get('channels'):
        P.append(_table(['Channel', 'Modality', 'Exposure (ms)', 'Gain (dB)', 'LED current (mA)',
                         'Binning'],
                        [[c, _name(c), v.get('exposure_ms'), v.get('gain_db'), v.get('led_power'),
                          f'{v.get("binning", 1)} x {v.get("binning", 1)}']
                         for c, v in acq['channels'].items()]))
    if not exp:
        P.append('<p class="sub">The acquisition record (<code>experiment.json</code>) was not '
                 'found beside the data; acquisition settings are therefore not listed.</p>')
    if meta:
        P.append(metadata_section(meta, sec('Image metadata')))

    P.append(sec('Processing steps') + '<p>Steps are listed in the order in which they were '
             'applied. Every correction is estimated from the images themselves and has '
             'acceptance criteria; where these were not met the correction was declined and the '
             'image left as acquired, as stated under "Outcome".</p>')
    for i, s in enumerate(st):
        pill = {'applied': ('applied', 'Applied'), 'not applied': ('not', 'Not applied'),
                'in part': ('part', 'Applied where criteria were met')}[s['state']]
        P.append(f'<div class="step"><div class="head"><span class="num">{i + 1}</span>'
                 f'<h3>{_e(s["title"])}</h3><span class="pill {pill[0]}">{pill[1]}</span></div>'
                 + ('<p>' + ''.join(f'<span class="chan">{_e(c)}</span>' for c in s['to']) + '</p>'
                    if s['to'] else '')
                 + f'<p>{s["text"]}</p>'
                 + (_table(['Parameter', 'Value'], s['params'], 'params') if s['params'] else '')
                 + (f'<div class="outcome"><div class="lab">Outcome on this data set</div>'
                    f'{s["outcome"]}</div>' if s['outcome'] else '') + '</div>')

    if f['qc']:
        import artefact_qc
        cols = list(f['qc'])
        head = ['Measure'] + [f'{c}: acquired' if k == 0 else 'processed (90th pct.)'
                              for c in cols for k in (0, 1)]
        rows = []
        for key in artefact_qc.KEYS:
            if not any(key in f['qc'][c]['processed'] for c in cols):
                continue
            row = [artefact_qc.LABELS[key]]
            for c in cols:
                a, d = f['qc'][c]['acquired'].get(key), f['qc'][c]['processed'].get(key)
                row.append(f'{a["median"]:.1f} %' if a else 'n/a')
                row.append(f'{d["median"]:.1f} % ({d["p90"]:.1f})' if d else 'n/a')
            rows.append(row)
        n_done = max(f['qc'][c]['processed']['pictures'] for c in cols)
        n_base = max(f['qc'][c]['acquired'].get('pictures', 0) for c in cols)
        P.append(sec('Quantitative assessment')
                 + '<p>Residual illumination non-uniformity was quantified on the background of '
                 'every processed image. The well was divided into concentric rings and angular '
                 'sectors about its centre and the median of each ring-sector cell was taken, so '
                 'that specimen occupying part of a cell does not contribute. All values are '
                 'percentages of the image level (median of the cell medians). The same measures '
                 'were computed for the images as acquired (tiles placed at their stage positions '
                 'and blended, without correction) at a subset of timepoints.</p>'
                 + _table(head, rows)
                 + f'<p class="sub">Median over {n_done} processed images (90th percentile in '
                 f'brackets) and over {n_base} images as acquired.</p>'
                 + _table(['Measure', 'Definition'],
                          [[artefact_qc.LABELS[k], artefact_qc.WHAT[k]] for k in artefact_qc.KEYS
                           if any(k in f['qc'][c]['processed'] for c in cols)], 'params')
                 + '<p class="sub">These measures describe the uniformity of the background. A '
                 'specimen that covers whole ring-sector cells, or a genuine difference between '
                 'the centre and the periphery of a well, contributes to them; they are intended '
                 'for comparison of the same well before and after processing and between '
                 'timepoints.</p>')
    pr = f['products']
    fo = f['folders']
    P.append(sec('Files produced'))
    rows = []
    if pr['stitched']:
        rows.append([fo.get('stitched', ''), pr['stitched'],
                     'One multi-channel image per well and timepoint (all processed channels and z '
                     'planes); ImageJ hyperstack TIFF, 16-bit, one look-up table per channel, pixel '
                     'size in the metadata'])
    if pr['stitched_removed']:
        rows.append([fo.get('stitched', ''), f'0 kept ({pr["stitched_removed"]} intermediate)',
                     'Per-timepoint images were an intermediate of the time-lapses and were not kept'])
    if pr['composites']:
        rows.append([fo.get('composite_slices', ''), pr['composites'],
                     'One RGB composite per well, timepoint and z plane; 8-bit TIFF, fixed display '
                     'range per well'])
    if pr['timelapses']:
        rows.append([fo.get('timelapse_per_channel', ''), pr['timelapses'],
                     'One time series per well and channel; ImageJ hyperstack TIFF (T, Z, Y, X), '
                     'frame interval in the metadata'])
    if pr['composite_timelapses']:
        rows.append([fo.get('composite_timelapse', ''), pr['composite_timelapses'],
                     'One multi-channel time series per well; ImageJ hyperstack TIFF (T, Z, C, Y, X), '
                     'channels stored separately'])
    vids = os.path.join(folder, 'videos')
    if os.path.isdir(vids):
        n = len([n for n in os.listdir(vids) if not n.endswith('.part')])
        if n:
            rows.append(['videos', n, 'Composite video per well for viewing (lossy compression; '
                                      'not for measurement)'])
    rows.append(['processing.json', 1, 'Machine-readable record: settings, every file with the '
                                       'tiles, planes and time it holds and the operations applied'])
    if meta:
        rows.append([METADATA_FILE, 1, 'Metadata of every acquired image: positions, times, stage '
                                       'coordinates, z, and per channel exposure, gain, LED current '
                                       'and binning (JSON, also embedded in this report)'])
    rows.append([REPORT_FILE, 1, 'This report'])
    P.append(_table(['Location', 'Files', 'Content and format'], rows))
    P.append('<p>Images are stored in the orientation of the camera. Pixel values of the '
             'single-channel images are 16-bit integers in camera counts after the corrections '
             'listed above; display ranges are metadata.</p>')

    P.append(sec('Software and provenance'))
    P.append(_table(['Item', 'Value'],
                    [('Software', sw['name']), ('Version (git commit)', sw.get('commit') or 'not available'),
                     ('Processing started', f.get('started') or ''),
                     ('Processing ended', f.get('ended') or 'not finished'),
                     ('Record format', doc.get('format', ''))]
                    + [(k, v) for k, v in sw['libraries'].items()], 'params'))
    P.append('<p>The acquired files were opened read-only; all output was written to the '
             'processed folder. Each output file was written to a temporary name and renamed on '
             'completion.</p>')

    P.append(sec('Notes for interpretation') + '<ul>'
             '<li>Illumination corrections are estimates derived from the images. They equalise '
             'background intensity within and between tiles; they do not restore contrast that '
             'the optics did not transfer (for example phase contrast near the well wall under a '
             'curved meniscus).</li>'
             '<li>Multiplicative corrections rescale intensities locally. Quantitative comparison '
             'of absolute intensities between regions of a well should take the correction limits '
             'stated above into account; fluorescence channels received no illumination correction '
             'unless a flat field is reported as applied in step 2.</li>'
             + ('<li>Temporal normalisation removes changes of the image level between consecutive '
                'timepoints and retains the running-median trend. Measurements of global intensity '
                'change over time should use the trend, or the unnormalised levels recorded in '
                '<code>processing.json</code> (<code>levels</code>).</li>' if f['steady_on'] else '')
             + '<li>Steps marked "Applied where criteria were met" differ between images; the '
             'operation applied to each image is recorded per file in <code>processing.json</code> '
             '(<code>files[].how</code>).</li></ul>')

    P.append('<details><summary>Record of each correction as written during processing</summary>'
             + _table(['Channel', 'Flat field / per-field correction as recorded'],
                      [[c, f['gains'].get(c, '')] for c in f['channels']])
             + (_table(['Well', 'Channel', 'Temporal normalisation as recorded'],
                       [[w, c, r.get('words', '')] for w, cs in f['levels'].items()
                        for c, r in cs.items()]) if f['levels'] else '')
             + '</details>')
    P.append('<footer>Generated by LumaViewPro <code>processing_report.py</code> from '
             '<code>processing.json</code>. The same information is embedded in this file as '
             'schema.org JSON-LD (<code>CreateAction</code>) for use in an RO-Crate.</footer>')
    ld = json.dumps(json_ld(f, st, sw, folder), indent=1, default=str).replace('</', '<\\/')
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Image processing report: {_e(f.get("run") or "")}</title>'
            f'<style>{CSS}</style>'
            f'<script type="application/ld+json">{ld}</script></head><body><div class="page">'
            + '\n'.join(P) + '</div>'
            '<div id="lb" class="fit"><img alt=""></div><script>'
            'var lb=document.getElementById("lb");'
            'document.querySelectorAll("figure img").forEach(function(i){i.onclick=function(){'
            'lb.firstChild.src=i.src;lb.className="fit";lb.style.display="flex";};});'
            'lb.onclick=function(e){if(e.target.tagName=="IMG"&&lb.className=="fit"){'
            'lb.className="";}else{lb.style.display="none";}};'
            'document.onkeydown=function(e){if(e.key=="Escape")lb.style.display="none";};'
            '</script></body></html>\n')


def _put(path: str, text: str) -> None:
    tmp = path + '.part'
    with open(tmp, 'w', encoding='utf-8') as fh:
        fh.write(text)
    os.replace(tmp, path)


def write(folder: str, cat=None, figures: bool = True, metadata: bool = True,
          status_cb=None, cancel=None) -> str:
    """``processing_report.html`` written into the processed folder
    (through ``.part``) and, with ``metadata``, ``image_metadata.json``
    beside it; returns the report's path. Only the processed folder is
    written."""
    meta = None
    if metadata:
        doc = _read_json(os.path.join(folder, 'processing.json'))
        if not isinstance(doc, dict):
            raise ValueError(f'{folder} has no processing.json: not a processed folder')
        if cat is None:
            import data_viewer as dv
            if status_cb is not None:
                status_cb('Opening the acquired data...')
            cat = dv.open_folder(str(doc.get('source') or ''))
        meta = image_metadata(doc, cat, status_cb, cancel)
        _put(os.path.join(folder, METADATA_FILE), json.dumps(meta, indent=1, default=str))
    page = build(folder, cat, figures, meta, status_cb)
    path = os.path.join(folder, REPORT_FILE)
    _put(path, page)
    return path


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('usage: python processing_report.py <processed folder> [--no-figure] [--no-metadata]')
        sys.exit(2)
    print(write(sys.argv[1], figures='--no-figure' not in sys.argv[2:],
                metadata='--no-metadata' not in sys.argv[2:], status_cb=print))
