"""Tests for edge-vision CV pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from pipeline import run_canny, run_sobel, run_contours, run_clahe, process_frame


def _black(h=100, w=100):
    return np.zeros((h, w, 3), dtype=np.uint8)

def _white(h=100, w=100):
    return np.full((h, w, 3), 255, dtype=np.uint8)

def _noise(h=100, w=100, seed=42):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)

def _checkerboard(h=100, w=100):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[::20, :] = 255
    frame[:, ::20] = 255
    return frame


# ── Canny ────────────────────────────────────────────────────────────────────

def test_canny_output_shape():
    frame = _noise()
    r = run_canny(frame)
    assert r.frame.shape == frame.shape

def test_canny_output_dtype():
    r = run_canny(_noise())
    assert r.frame.dtype == np.uint8

def test_canny_black_frame():
    r = run_canny(_black())
    assert r.frame is not None
    assert "Edge density" in r.metrics

def test_canny_white_frame():
    r = run_canny(_white())
    assert r.frame is not None


# ── Sobel ─────────────────────────────────────────────────────────────────────

def test_sobel_output_shape():
    frame = _noise()
    r = run_sobel(frame)
    assert r.frame.shape == frame.shape

def test_sobel_output_dtype():
    r = run_sobel(_noise())
    assert r.frame.dtype == np.uint8

def test_sobel_black_frame_zero_gradient():
    r = run_sobel(_black())
    # Black frame → zero gradient → mean should be 0
    assert float(r.metrics["Mean gradient"]) == 0.0

def test_sobel_checkerboard_nonzero():
    r = run_sobel(_checkerboard())
    assert float(r.metrics["Mean gradient"]) > 0


# ── Contours ──────────────────────────────────────────────────────────────────

def test_contours_output_shape():
    r = run_contours(_noise())
    assert r.frame.shape == _noise().shape

def test_contours_black_frame():
    r = run_contours(_black())
    # Black frame — no contours
    assert int(r.metrics["Contours found"]) == 0

def test_contours_checkerboard_finds_contours():
    r = run_contours(_checkerboard(), min_area=10)
    assert int(r.metrics["Contours found"]) > 0

def test_contours_min_area_filter():
    r_small = run_contours(_checkerboard(), min_area=1)
    r_large = run_contours(_checkerboard(), min_area=10000)
    assert int(r_small.metrics["Contours found"]) >= int(r_large.metrics["Contours found"])


# ── CLAHE ─────────────────────────────────────────────────────────────────────

def test_clahe_output_shape():
    r = run_clahe(_noise())
    assert r.frame.shape == _noise().shape

def test_clahe_output_dtype():
    r = run_clahe(_noise())
    assert r.frame.dtype == np.uint8

def test_clahe_improves_contrast_on_dark():
    dark = np.full((100, 100, 3), 30, dtype=np.uint8)
    r = run_clahe(dark)
    before = float(r.metrics["Contrast before"])
    after  = float(r.metrics["Contrast after"])
    # CLAHE should not decrease contrast meaningfully
    assert after >= before - 1.0


# ── Full pipeline ─────────────────────────────────────────────────────────────

def test_process_frame_returns_four_results():
    params = {"canny_low": 50, "canny_high": 150, "blur_k": 3,
              "sobel_k": 3, "min_area": 100, "clip_limit": 2.0, "tile_size": 8}
    results = process_frame(_noise(), params)
    assert len(results) == 4

def test_process_frame_all_have_metrics():
    params = {"canny_low": 50, "canny_high": 150, "blur_k": 3,
              "sobel_k": 3, "min_area": 100, "clip_limit": 2.0, "tile_size": 8}
    results = process_frame(_noise(), params)
    for r in results:
        assert len(r.metrics) > 0
        assert r.processing_ms >= 0
