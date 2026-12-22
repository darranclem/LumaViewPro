"""tile_sweep.py: a picture swept for a gradient of the light, deciding for
itself whether that applies (owner's wish, 2026-12-22: generalised and
automated, for brightfield, darkfield and phase contrast, on any
microscope)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tile_sweep as ts  # noqa: E402


def scene(seed=3, cells=0.35, h=600, w=900):
    """A mosaic: an even background with noise, cells (fine dark and bright
    detail) over ``cells`` of it in patches, an empty canvas strip, a dark
    wall. Returns (picture as floats without any gradient, where cells are)."""
    import cv2
    rng = np.random.default_rng(seed)
    base = np.full((h, w), 1500.0, np.float32)
    patch = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 40)
    patch = patch > np.quantile(patch, 1.0 - cells)
    detail = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.0)
    img = base * (1.0 + 0.9 * detail * patch)
    img += rng.normal(0, 12, (h, w)).astype(np.float32)
    img[:, :30] *= 0.1                                  # a well's wall
    img[:20] = 0                                        # empty canvas between tiles
    return img, patch


def test_the_imaging_method_follows_from_the_channels_name():
    assert ts.mode_of('BF') == ts.TRANSMITTED and ts.mode_of('PC') == ts.TRANSMITTED
    assert ts.mode_of('Brightfield') == ts.TRANSMITTED and ts.mode_of('DF') == ts.DARKFIELD
    assert ts.mode_of('GREEN') is None and ts.mode_of('mCherry') is None
    img, _ = scene()
    out, sw = ts.sweep(img.astype(np.uint16), 'GREEN')
    assert not sw.applied and out is not None and np.array_equal(out, img.astype(np.uint16))


def test_a_tilt_of_transmitted_light_is_found_from_the_background_and_divided_out():
    img, cells = scene()
    h, w = img.shape
    u = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    light = np.exp(0.10 * u - 0.06 * v)                 # about 37 % across
    raw = np.clip(img * light, 0, 4095).astype(np.uint16)
    out, sw = ts.sweep(raw, 'BF')
    assert sw.applied and sw.order == 1 and 'tilt' in sw.words and 'divided out' in sw.words
    assert 0.27 < sw.size < 0.39        # (exp(0.32) - 1 = 0.38 corner to corner; 1 - 99 %)
    bg = (~cells) & (img > 700)
    left = out[bg].astype(np.float32) / img[bg]
    assert np.std(left) / np.mean(left) < 0.02          # (as taken: 0.09)
    assert np.mean(left) == pytest.approx(1.0, abs=0.05)  # the picture keeps its brightness
    assert out.dtype == raw.dtype and (out[:20] == 0).all()   # the canvas stays empty
    # The cells keep their contrast (the correction is smooth).
    assert np.std(out[cells & (img > 700)].astype(np.float32)) > 5 * np.std(left) * 1500


def test_a_curve_is_taken_only_when_it_fits_clearly_better():
    img, _ = scene(cells=0.25)
    h, w = img.shape
    u = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    raw = np.clip(img * np.exp(-0.25 * (u * u + v * v)), 0, 4095).astype(np.uint16)
    sw = ts.gradient(raw, ts.TRANSMITTED)
    assert sw.applied and sw.order == 2 and 'curve' in sw.words
    out = sw.apply(raw).astype(np.float32)
    middle, corner = out[280:320, 430:470].mean(), out[60:100, 80:120].mean()
    assert abs(middle / corner - 1.0) < 0.04            # (as taken: 0.4)


def test_darkfield_has_its_gradient_subtracted():
    import cv2
    rng = np.random.default_rng(1)
    h, w = 500, 700
    dark = np.full((h, w), 200.0, np.float32) + rng.normal(0, 5, (h, w))
    for _ in range(120):                                # cells: small bright blobs, on the left
        x, y = rng.uniform(0, 0.45 * w), rng.uniform(0, h)
        cv2.circle(dark, (int(x), int(y)), int(rng.uniform(3, 7)), 900.0, -1)
    u = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    raw = np.clip(dark + 60.0 * u, 1, 4095).astype(np.uint16)
    out, sw = ts.sweep(raw, 'DF')
    assert sw.applied and 'subtracted' in sw.words
    right, left = out[:, -150:].astype(np.float32), out[:, 330:420].astype(np.float32)
    assert abs(np.median(right) - np.median(left)) < 8  # (as taken: about 55)


def test_nothing_is_done_where_it_does_not_apply():
    img, _ = scene()
    even = np.clip(img, 0, 4095).astype(np.uint16)
    sw = ts.gradient(even, ts.TRANSMITTED)
    assert not sw.applied and 'too small' in sw.words and sw.apply(even) is even
    # The specimen covers the picture: a surface would be a guess.
    full, _ = scene(cells=0.97)
    h, w = full.shape
    tilted = np.clip(full * np.exp(0.15 * np.linspace(-1, 1, w)[None, :]), 0, 4095)
    sw = ts.gradient(tilted.astype(np.uint16), ts.TRANSMITTED)
    assert not sw.applied and ('background' in sw.words)
    # Background on one side only does not reach across the picture.
    half, _ = scene(cells=0.0)
    half[:, 300:] *= 1.0 + 0.9 * np.random.default_rng(2).normal(0, 1, half[:, 300:].shape)
    sw = ts.gradient(np.clip(half * np.exp(0.2 * np.linspace(-1, 1, w)[None, :]), 0, 4095)
                     .astype(np.uint16), ts.TRANSMITTED)
    assert not sw.applied
    # Three times brighter in the middle is not a gradient of the light.
    yy, xx = np.mgrid[0:h, 0:w]
    blob = img * (1.0 + 2.0 * np.exp(-(((xx - w / 2) / 200.0) ** 2 + ((yy - h / 2) / 150.0) ** 2)))
    sw = ts.gradient(np.clip(blob, 0, 65535).astype(np.uint16), ts.TRANSMITTED)
    assert not sw.applied
    assert not ts.gradient(np.zeros((300, 300), np.uint16), ts.TRANSMITTED).applied
