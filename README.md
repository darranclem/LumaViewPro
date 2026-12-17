# LumaViewPro Navigator

A control application for **Etaluma Lumascope** microscopes, built on top of Etaluma's
[LumaViewPro](https://github.com/EtalumaSupport/LumaViewPro) and its stock hardware drivers.
This fork is aimed at long, unattended multi-well experiments: plan them on a plate map, check
the settings before the run starts, keep the run going for days, then stitch, flatten and review
the data without leaving the application.

![LumaViewPro Navigator: the experiment wizard choosing a 3 x 3 tile array in four wells of a 24-well plate](docs/images/navigator_wizard.png)

*The plate map fills the middle of the window and the live image is drawn on it at its real
size and position. Here the experiment wizard (right) has four wells selected, each with a
3 x 3 tile array around its centre point (magenta handle). Microscope controls are on the left.
Screenshot from the built-in simulator.*

## What this fork adds to the stock software

### Plate navigator and experiment wizard
- **Two views**, switched in the top bar. **PLATE** (the default) shows the plate map with the
  live image on it. **SINGLE VIEW** shows the camera image full size, with the live-experiment
  designer.
- **Plate map:** click wells to add them, drag a box to select a group, and double-click to move
  the stage there. The mouse wheel focuses; Ctrl + wheel zooms the map. The plate is drawn the
  right way round for the Lumascope's stage, with guided plate calibration or "Set A1 = here".
- **Labware:** built-in plates, plus your own plates, dishes and slides from the labware designer.
- **Experiment wizard:** a ten-step guide through plate, calibration, autofocus, wells, colours,
  sampling, focus map, z-stack, time-lapse and saving.
  - Every selected well gets its positions at once: one field or a tile array (rows x columns,
    up to 30 a side), drawn on the map.
  - A well's **centre point** can be dragged anywhere inside that well. Its tiles follow, and
    the positions keep the well's name.
  - Random fields and a coverage percentage are also offered.
- **Focus map:** autofocus runs in its own conditions (light, exposure, binning). You then walk
  the focus points in the imaging colour, and every position follows the focus surface.

### Acquisition
- **Protocol runs:** many wells, colours, tiles, z-stacks and timepoints. With online processing
  on, composites and stitched wells are made while the run goes on.
- **START:** a multidimensional acquisition at the stage position (colours, z-stack, tile grid,
  timepoints). Afterwards it is shown as one stitched picture you can zoom into.
- **Tile scans** and **spiral overview scans**.
- **Fast time-lapse:** one colour at full camera speed. It can be limited to a strip of camera
  lines or a drawn region (rectangle, ellipse, polygon, freehand).
- **Live experiments** (FRAP, photoactivation, optogenetics): a designer of imaging, stimulus
  and wait phases on one clock, with a timeline file and a recovery plot.
- **Autofocus** in a channel of its own, with its own light, exposure, gain, LED current and
  binning. No imaging colour's settings are ever changed by it.

### Settings checked before every run
- At the start of **every** acquisition the camera's own auto exposure and auto gain are switched
  off and read back. If they will not stay off, the acquisition is refused.
- **Pre-run review:** protocol runs and START first show each colour live with the exact settings
  the run will use. For each colour you see the maximum, mean and % saturated, with warnings for
  saturation or a very dim image, and you confirm it before the run starts. The record is saved
  with the run.
- While a job runs, exposure, gain, LED current and bit depth cannot be changed.
- **12-bit imaging by default** (the camera's sensor is 12-bit; images are stored in 16-bit
  files). 8-bit can be chosen in the top bar, and the choice is remembered.

### Long unattended runs
- **Local first:** a run whose data folder is on a network or USB drive is written to an internal
  disk. A background copier then moves every finished file across and checks it. A drive that
  stops answering is waited for; the acquisition never touches it.
- **Space:** the only space reason a run stops is the destination being full. If the local disk
  runs low, a timepoint is skipped (the schedule is kept) and online processing is switched off.
  Each timepoint, `run.log` forecasts how many more timepoints each disk can hold.
- **Staying up:** Windows is kept awake and an ordinary log off or restart is refused while a run
  goes on. The acquisition runs at raised priority. An error at one position is logged and the
  run carries on. Storage dropouts are retried for up to 30 minutes.
- **Interrupted runs** can be carried on at the next start: same folder, original schedule,
  missed timepoints logged (for the per-position and single-page save formats).
- **Safe stop:** if the application ends without parking (crash, killed), a separate guard
  process lowers the objective and centres the stage.

### Stitching and shading
- **Tiles as one picture:** tiles are placed by their overlaps and levelled against each other,
  per colour, so that a well looks as if it were taken in a single shot. Overlaps are blended.
- **Reference channel:** you choose the channel the tiles are placed by, and every other
  channel uses the same positions, so channels cannot shift against each other. Each channel
  is then flattened on its own. "Auto" matches on up to three channels together.
- **Shading correction:**
  - reference images per lens, with your own named sets;
  - shading measured from overlapping fields;
  - field flattening of any picture (meniscus, lens vignetting, hot spot);
  - BaSiC shading from a folder of tiles;
  - a live view flattened frame by frame;
  - a shading corrector for fitting a model to one image.
- Stitching and flat-field correction use the compiled **Quark** module where it is installed
  (see [Quark module](#quark-module)). Without it, everything still works with this fork's own
  methods.

### Files and colours
- **Save formats:** one OME-TIFF per position and timepoint (the default), one file per well, one
  file per run (OME plate), Zarr, or the stock single-page TIFFs. Every frame carries reduced
  copies for fast viewing and its stage position. A `.json` beside each file describes the
  settings.
- **Folders:** each well has a folder of its own, and the whole protocol is in `experiment.json`.
- **Colours always follow the channel's name**, in every file and on screen: grey for
  brightfield, phase contrast and darkfield, and blue, green and red for the fluorescence
  channels. Other names of the same light are recognised (DAPI, GFP, mCherry, ...).

### Data viewer
Open from **DATA VIEWER** in the top bar. It opens protocol runs (in every save format, finished
or not), tile scans, START acquisitions, fast time-lapses, live experiments and any TIFF,
OME-TIFF or ImageJ hyperstack. A file or folder can be dropped onto the window.

- **Views:** Plate (every well's tiles at their stage positions), Well (stitched) and Image (one
  tile), with colour, composite, timepoint, z plane and brightness controls.
- **Inspect:** the value under the pointer, a histogram, statistics for a region, a profile along
  a measuring line, and an Info panel with everything recorded about a position. Time-lapses play.
- **Reject** tiles, wells, z planes, timepoints and channels. Rejections are kept beside the run;
  the data itself is never changed.
- **Process** (all wells, all timepoints, into a folder you choose; never over the original data):
  1. stitched, flattened picture per well and timepoint;
  2. composite slices;
  3. a time-lapse per channel per well;
  4. a composite time-lapse assembled from those, with the channels kept separate (ImageJ
     hyperstack with each channel's LUT, so colours and brightness can still be changed in Fiji).

  A preview of one well and timepoint shows the result before anything is written.
- **Videos:** MP4, AVI, GIF, or a TIFF with the channels separate, per well, at a chosen speed,
  with time stamp and scale bar.

## Requirements

- Windows 10 or 11, 64-bit.
- Python 3.12 or 3.13, in a virtual environment `.venv` in the program folder.
- The stock Etaluma **LumaViewPro** installed in `C:\Program Files (x86)\Etaluma\LumaViewPro` or
  `C:\Program Files (x86)\LumaViewPro-stock`. Its camera, LED board and stage drivers are used.
- The Basler **pylon** runtime (installed with the stock LumaViewPro).
- Python packages: `requirements.txt` (Kivy, NumPy, SciPy, OpenCV, tifffile, pypylon, ...).

## Installation

```
git clone https://github.com/darranclem/LumaViewPro.git
cd LumaViewPro
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Start it with **`LumaViewPro.bat`** (or `.venv\Scripts\python lumaviewpro.py`).

> **The application connects to the real stage, LEDs and camera and homes the stage at start.**
> Make sure the stage is clear before starting it on the microscope PC.

**Several Windows accounts:** each account has its own settings in
`%APPDATA%\LumaViewPro\settings.json`. To let other accounts start the application, the account
that owns the program folder runs `tools\setup_all_users.ps1` once. It makes the Python
environment usable by all accounts and creates a "LumaViewPro Navigator" shortcut in the program
folder. Run it again after recreating `.venv`.

**Updating:** `git pull` in the program folder, then
`.venv\Scripts\python -m pip install -r requirements.txt` if `requirements.txt` changed.

## Trying it without a microscope

```
.venv\Scripts\python luma_sim.py
```

The simulator replaces the camera, stage and LED board with a simulated microscope and a plate
of cells, including focus and photobleaching. It runs everything the application does:

- live view and the plate navigator;
- autofocus and the focus map;
- protocol runs, START, the fast time-lapse and live experiments.

It uses the settings file `data\lvp_custom_settings.json` beside it, never your account's own.
That file holds absolute paths for the protocol and data folders, so run the simulator from a
**copy** of the program folder and point those paths into the copy. Its logs and shading
references stay in `sim_data\`.

## Logs

When something goes wrong, look here first:

| File | What it records |
|---|---|
| `logs\LVP_Log\lumaviewpro.log` | every stage move and LED / camera call from the stock drivers |
| `logs\errors.log` | exceptions, watchdog stalls, the report on a run that died |
| `logs\crash.log` | stacks of all threads at a native crash or a stall |
| `logs\calibration.log` | every plate-calibration step |
| `logs\park_guard.log` | parking by the guard process, and how the application ended |
| `<run folder>\run.log` | every position of a run, memory and disk space, errors, how the run ended |

## Quark module

`lib\quark\quark_tiles.pyd` is a compiled module of **Quark** (image stitching and flat-field
correction), built with PyO3. It is proprietary, included here only for use with this
application, and **not** covered by this repository's licence. See
[lib/quark/README.md](lib/quark/README.md). Without it, LumaViewPro still runs, and tiles are
stitched by this fork's own methods or by stage position.

## Tests

```
.venv\Scripts\python -m pip install pytest pytest-xdist pyflakes
.venv\Scripts\python -m pytest --noconftest tests/test_seamless.py
```

The `tests\` folder holds the upstream suite as well. Run the files for the code you changed
rather than the whole suite, and pass `--noconftest`. This fork's own tests are listed in
[CLAUDE.md](CLAUDE.md) (for example `test_data_viewer_process.py`, `test_run_space.py`,
`test_wizard_centres.py`).

## Where the code is

| File | What it does |
|---|---|
| `lumaviewpro.py`, `lumaviewpro.kv` | the application and its layout |
| `acquisition.py` | hardware wrapper, autofocus, shading correction, tile scans, z-stacks |
| `plate_navigator.py`, `labware_defs.py`, `labware.py` | plate map and labware definitions |
| `experiment.py`, `experiment_wizard.py` | experiment planning and the wizard |
| `multi_acquire.py` | START (multidimensional acquisition) |
| `run_review.py`, `run_review_ui.py` | settings checked before a run |
| `well_file.py`, `run_mirror.py`, `run_space.py`, `run_guard.py` | files, local-first copying, disk space, staying up through long runs |
| `online_processing.py`, `seamless.py`, `quark_stitch.py` | composites and stitching during and after runs |
| `data_viewer.py`, `data_viewer_ui.py`, `video_tools.py` | the data viewer, processing and videos |
| `fast_timelapse.py`, `live_experiment.py`, `live_experiment_ui.py` | fast time-lapse and live experiments |
| `park_guard.py` | lowers the objective and centres the stage if the application ends unexpectedly |
| `luma_sim.py`, `sim_hardware.py` | the simulator |

`modules\`, `drivers\`, `ui\`, `rest\` and `scripts\` come from upstream LumaViewPro.

## Upstream and licence

Based on [LumaViewPro](https://github.com/EtalumaSupport/LumaViewPro) by Etaluma, Inc., an
open-source microscope control application. For the stock application, its installer, its
Python API and support for other platforms, see the upstream repository.

LumaViewPro is Copyright 2023-2026, Etaluma, Inc., MIT License; see
[docs/LICENSE](docs/LICENSE). Third-party licences are listed in
[docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md). The Quark module is excluded from
this licence (see above).
