import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import cv2
import numpy as np
import streamlit as st
from pipeline import process_frame

st.set_page_config(page_title="Edge Vision: CV Pipeline", layout="wide", page_icon="👁️")
st.title("Edge Vision 👁️")
st.caption("Real-time multi-algorithm CV demo — Canny · Sobel · Contours · CLAHE")

VIDEO_PATH = Path(__file__).parent.parent / "data" / "sample.mp4"

# ── Sidebar: algorithm controls ───────────────────────────────────────────────
with st.sidebar:
    st.header("Algorithm Controls")

    st.subheader("Shared")
    blur_k = st.slider("Blur kernel size", 1, 15, 3, step=2)

    st.subheader("Canny Edges")
    canny_low  = st.slider("Low threshold", 10, 200, 50)
    canny_high = st.slider("High threshold", 50, 400, 150)

    st.subheader("Sobel Gradient")
    sobel_k = st.select_slider("Kernel size", options=[1, 3, 5, 7], value=3)

    st.subheader("Contour Detection")
    min_area = st.slider("Min contour area (px²)", 10, 2000, 100, step=10)

    st.subheader("CLAHE Equalisation")
    clip_limit = st.slider("Clip limit", 0.5, 8.0, 2.0, step=0.5)
    tile_size  = st.select_slider("Tile grid size", options=[4, 8, 16], value=8)

    st.subheader("Playback")
    frame_step  = st.slider("Frame step (1=every frame)", 1, 10, 2)
    resize_w    = st.slider("Resize width (px)", 160, 640, 320, step=32)
    max_frames  = st.slider("Max frames to process", 10, 200, 60)

params = {
    "canny_low": canny_low, "canny_high": canny_high,
    "blur_k": blur_k, "sobel_k": sobel_k,
    "min_area": min_area, "clip_limit": clip_limit, "tile_size": tile_size,
}

# ── Main ──────────────────────────────────────────────────────────────────────
if not VIDEO_PATH.exists():
    st.error(f"Video not found at {VIDEO_PATH}. Add a sample.mp4 to edge-vision/data/")
    st.stop()

run_btn = st.button("▶ Run pipeline", type="primary")

if run_btn:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        st.error("Failed to open video.")
        st.stop()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 9999
    progress = st.progress(0, text="Processing frames...")

    # Column headers
    algo_names = ["Original", "Canny Edges", "Sobel Gradient", "Contour Detection", "CLAHE Equalisation"]
    header_cols = st.columns(5)
    for col, name in zip(header_cols, algo_names):
        col.markdown(f"**{name}**")

    img_placeholders = [c.empty() for c in st.columns(5)]
    metric_placeholders = [c.empty() for c in st.columns(5)]

    # Aggregate stats
    all_ms: list[list[float]] = [[] for _ in range(4)]
    frame_idx = 0
    processed = 0

    while processed < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % frame_step != 0:
            continue

        # Resize
        h, w = frame.shape[:2]
        new_h = int(h * resize_w / max(w, 1))
        frame = cv2.resize(frame, (resize_w, new_h))

        results = process_frame(frame, params)

        # Show original + results
        frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)] + \
                     [cv2.cvtColor(r.frame, cv2.COLOR_BGR2RGB) for r in results]
        for ph, img in zip(img_placeholders, frames_rgb):
            ph.image(img, use_column_width=True)

        # Metrics
        metric_placeholders[0].markdown("—")
        for i, r in enumerate(results):
            all_ms[i].append(r.processing_ms)
            lines = "\n".join(f"- **{k}:** {v}" for k, v in r.metrics.items())
            lines += f"\n- **Time:** {r.processing_ms:.1f} ms"
            metric_placeholders[i + 1].markdown(lines)

        processed += 1
        progress.progress(min(processed / max_frames, 1.0),
                          text=f"Frame {processed}/{max_frames}")

    cap.release()
    progress.empty()
    st.success(f"Done — {processed} frames processed.")

    # ── Summary stats ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Pipeline Summary")
    summary_cols = st.columns(4)
    for col, name, ms_list in zip(summary_cols,
                                  ["Canny", "Sobel", "Contours", "CLAHE"],
                                  all_ms):
        if ms_list:
            avg = sum(ms_list) / len(ms_list)
            col.metric(f"{name} avg", f"{avg:.2f} ms")
