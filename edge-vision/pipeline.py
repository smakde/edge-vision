"""
Edge Vision — multi-algorithm CV pipeline.
All functions take a BGR numpy frame and return a processed BGR frame + metrics dict.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class FrameResult:
    name: str
    frame: np.ndarray        # BGR
    metrics: Dict[str, str]
    processing_ms: float


def _time_it(fn, *args, **kwargs) -> Tuple[any, float]:
    t = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t) * 1000


def run_canny(frame: np.ndarray, low: int = 50, high: int = 150,
              blur_k: int = 3) -> FrameResult:
    def _process(f):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if blur_k > 1:
            gray = cv2.GaussianBlur(gray, (blur_k | 1, blur_k | 1), 0)
        edges = cv2.Canny(gray, low, high)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), edges

    (bgr, edges), ms = _time_it(_process, frame)
    edge_density = float(np.count_nonzero(edges)) / edges.size
    return FrameResult("Canny Edges", bgr,
                       {"Edge density": f"{edge_density:.2%}",
                        "Low threshold": str(low), "High threshold": str(high)}, ms)


def run_sobel(frame: np.ndarray, ksize: int = 3) -> FrameResult:
    def _process(f):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
        mag = np.sqrt(gx**2 + gy**2)
        mag = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8) if mag.max() > 0 else mag.astype(np.uint8)
        return cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR), float(mag.mean())

    (bgr, mean_grad), ms = _time_it(_process, frame)
    return FrameResult("Sobel Gradient", bgr,
                       {"Mean gradient": f"{mean_grad:.1f}", "Kernel size": str(ksize)}, ms)


def run_contours(frame: np.ndarray, min_area: int = 100,
                 blur_k: int = 3) -> FrameResult:
    def _process(f):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if blur_k > 1:
            gray = cv2.GaussianBlur(gray, (blur_k | 1, blur_k | 1), 0)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = [c for c in contours if cv2.contourArea(c) >= min_area]
        out = f.copy()
        cv2.drawContours(out, filtered, -1, (0, 255, 0), 2)
        return out, len(filtered)

    (bgr, n_contours), ms = _time_it(_process, frame)
    return FrameResult("Contour Detection", bgr,
                       {"Contours found": str(n_contours), "Min area": str(min_area)}, ms)


def run_clahe(frame: np.ndarray, clip_limit: float = 2.0,
              tile_size: int = 8) -> FrameResult:
    def _process(f):
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                 tileGridSize=(tile_size, tile_size))
        l_eq = clahe.apply(l)
        merged = cv2.merge([l_eq, a, b])
        out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        contrast_before = float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).std())
        contrast_after = float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).std())
        return out, contrast_before, contrast_after

    (bgr, c_before, c_after), ms = _time_it(_process, frame)
    return FrameResult("CLAHE Equalisation", bgr,
                       {"Contrast before": f"{c_before:.1f}",
                        "Contrast after": f"{c_after:.1f}",
                        "Clip limit": str(clip_limit)}, ms)


def process_frame(frame: np.ndarray, params: dict) -> list[FrameResult]:
    """Run all algorithms on a single frame. Returns list of FrameResult."""
    return [
        run_canny(frame, params["canny_low"], params["canny_high"], params["blur_k"]),
        run_sobel(frame, params["sobel_k"]),
        run_contours(frame, params["min_area"], params["blur_k"]),
        run_clahe(frame, params["clip_limit"], params["tile_size"]),
    ]
