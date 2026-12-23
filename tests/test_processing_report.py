"""The HTML report of a processing (owner's wish, 2026-12-23: "an html
report of exactly what is being done in the processing ... to incorporate
into a RO-Crate or materials and methods"): ``processing_report.py``."""

from __future__ import annotations

import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip('tifffile')

import data_viewer as dv  # noqa: E402
import processing_report as pr  # noqa: E402
from tests.test_data_viewer_process import run_and_cat  # noqa: E402


def test_a_processing_writes_its_report_when_asked(tmp_path):
    folder, cat = run_and_cat(tmp_path, timepoints=6, planes=1)
    plain = dv.process_run(cat, str(tmp_path / 'a'), shading=False, stamp='20261223_0900')
    assert not os.path.exists(os.path.join(plain, pr.REPORT_FILE))     # only when asked
    out = dv.process_run(cat, str(tmp_path / 'b'), shading=False, stamp='20261223_0901',
                         steady=True, report=True)
    path = os.path.join(out, pr.REPORT_FILE)
    page = open(path, encoding='utf-8').read()
    assert page.startswith('<!DOCTYPE html>') and not os.path.exists(path + '.part')
    # One file that needs nothing else: no script, style sheet, picture or font from outside.
    assert not re.search(r'(src|href)\s*=\s*["\'](?!data:)', page)
    # What was done, in order, and what was not.
    for title in ('Data selection', 'Tile registration', 'Intensity levelling between tiles',
                  'Blending', 'Temporal intensity normalisation', 'Display settings'):
        assert title in page
    assert page.index('Tile registration') < page.index('Blending') \
        < page.index('Temporal intensity normalisation')
    assert 'Methods text' in page and 'were processed with LumaViewPro' in page
    assert 'Files produced' in page and dv.STITCHED_DIR in page
    assert 'data:image/jpeg;base64,' in page                # one well before and after
    # The same as schema.org JSON-LD, for an RO-Crate.
    ld = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', page,
                              re.S).group(1).replace('<\\/', '</'))
    assert ld['@type'] == 'CreateAction' and ld['actionStatus'] == 'CompletedActionStatus'
    names = [s['name'] for s in ld['actionProcess']]
    assert 'Temporal intensity normalisation' in names and 'Tile registration' in names
    assert ld['object']['identifier'] == folder


def test_the_report_says_what_was_and_was_not_applied(tmp_path):
    """From the record alone: a step that was off is listed as not applied,
    the counts of a correction that was declined on some pictures are
    given, and a processing that did not finish is called that."""
    doc = {'format': 'lvp-processed-run-2', 'source': str(tmp_path / 'run'), 'run': 'run',
           'channels': ['BF', 'DF', 'GREEN'], 'complete': False, 'started': '2026-12-23 09:00:00',
           'ended': None, 'stitch_reference': 'BF', 'darkfield_petals': True,
           'gradient_sweep': True, 'steady_levels': False, 'field_flatten': None,
           'rejected': {'wells': ['B2'], 'tiles': {}, 'timepoints': [], 'z_planes': [], 'colours': []},
           'gains': {'BF': 'not used: the light around each round well is taken out of every '
                           'field instead (even_out.well_field: divided out)',
                     'DF': 'not used: the light around each round well is taken out of every '
                           'field instead (even_out.well_field: subtracted)',
                     'GREEN': 'not corrected (no shading could be measured)'},
           'folders': {'stitched': '1_stitched_flattened'},
           'files': [{'file': f'1_stitched_flattened/C3/C3_t000{t}.tiff', 'well': 'C3',
                      'timepoint': t, 'colours': ['BF', 'DF', 'GREEN'], 'z_planes': [1],
                      'tiles_used': ['TA1', 'TA2'], 'um_per_px': 3.77, 'width': 1800, 'height': 950,
                      'how': {'BF': 'x; not swept: too small to matter',
                              'DF': ('x; darkfield petals around the well subtracted (34 a turn)'
                                     if t < 3 else 'x; petals: nothing repeats around the well')
                                    + '; gradient swept: a tilt',
                              'GREEN': 'x'}} for t in (1, 2, 3)]}
    f = pr.facts(doc)
    assert f['around'] == {'BF': 'divide', 'DF': 'subtract'}
    assert f['stats']['DF'] == {'pictures': 3, 'petals_applied': 2, 'petals_none': 1,
                                'swept': 3, 'not_swept': 0}
    st = {s['title']: s for s in pr.steps(f)}
    assert st['Per-field illumination model for round wells']['state'] == 'applied'
    assert st['Run-wide flat-field correction']['state'] == 'not applied'
    assert 'declined' in st['Run-wide flat-field correction']['outcome']
    assert 'Applied to 2 of 3' in st['Removal of ring-light reflections in darkfield']['outcome']
    assert st['Residual gradient correction']['state'] == 'in part'
    assert 'Temporal intensity normalisation' not in st
    assert 'wells B2' in st['Data selection']['outcome']
    assert 'in the BF channel' in st['Tile registration']['text']
    os.makedirs(tmp_path / 'p')
    json.dump(doc, open(tmp_path / 'p' / 'processing.json', 'w'))
    page = pr.build(str(tmp_path / 'p'), figures=False)
    assert 'had not finished' in page and 'Example' not in page
    with pytest.raises(ValueError):
        pr.build(str(tmp_path))                              # not a processed folder
