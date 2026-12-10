# Quark stitching module

`quark_stitch.py` loads `quark_tiles.pyd` from this folder: Quark's tile stitching and
flat-field (shading) correction, compiled from Quark's `quark-py` crate with PyO3.

`quark_tiles.pyd` **is kept in this repository** (owner's decision, 2026-11-18), so a `git pull`
installs it on every PC; one file works with 64-bit Windows Python 3.9 and later. It is a compiled
binary of Quark, which is proprietary (c) its owner: it is here to be used with this application,
not as open source, and the licence of this repository's Python code does not extend to it.

The file here was built on 2026-12-10 from the Quark source, with that day's additions to
`quark-py/src/lib.rs`. It provides:

- reading plate and tile-scan folders (this fork's and stock LumaViewPro protocol runs);
- stitching;
- flat-field correction measured from a folder's own tiles;
- field flattening of any one picture, measured from that picture (`quark_core::field_flatten`):
  - `flatten_field` and `field_illumination` (the correction without applying it);
  - the illumination's shape chosen with `model` (`flat_models` lists them: tilt, curve = lens
    vignetting, rings = circular lens / meniscus shading, free form, any shape) and `strength`;
- the flat field and dark field many fields share, BaSiC-style (`shading_from_fields`,
  `quark_core::shading_correction`).

To rebuild it from the Quark source: `powershell -ExecutionPolicy Bypass -File tools\build_quark_tiles.ps1`.

Without it LumaViewPro still runs and stitches tile scans by stage position, as before; the
status line says that Quark stitching is not installed.
