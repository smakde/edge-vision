import os
import time
import argparse
import numpy as np
import cv2
import streamlit as st

st.set_page_config(page_title="Edge Vision: On-device CV", layout="wide")
st.title("Edge Vision: On-device CV Pipeline")
st.caption("Privacy-first demo. Plays a local sample video, shows FPS, and optionally runs a TFLite model if provided.")

VIDEO_PATH = os.path.join("data", "sample.mp4")
MODEL_PATH = os.path.join("models", "model.tflite")

col1, col2 = st.columns([3,1])
run_btn = col2.button("Run / Restart")

model_mode = col2.selectbox("Inference Mode", ["Auto (TFLite if available)", "Canny Edge (CPU)"], index=0)
target_w = col2.slider("Resize width", 160, 960, 480, step=20)
draw_boxes = col2.checkbox("Draw Boxes (simulated)", value=True)

status = col2.empty()
fps_box = col2.empty()
frame_placeholder = col1.empty()

# Try load TFLite if chosen/available
use_tflite = False
if model_mode.startswith("Auto") and os.path.exists(MODEL_PATH):
    try:
        import tflite_runtime.interpreter as tflite
        interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_idx = interpreter.get_input_details()[0]["index"]
        output_details = interpreter.get_output_details()
        use_tflite = True
        status.success("TFLite model loaded ✔")
    except Exception as e:
        status.warning(f"Could not init TFLite: {e}. Falling back to Canny.")
else:
    status.info("No TFLite model found. Using Canny edge mode.")

if run_btn:
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        st.error(f"Failed to open video at {VIDEO_PATH}. Put a file there or change the path.")
    else:
        t0 = time.time()
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            new_h = int(h * (target_w / max(w,1)))
            frame = cv2.resize(frame, (target_w, new_h))

            if use_tflite:
                # Minimal preprocess to [1,H,W,3] float32 0..1
                x = cv2.resize(frame, (320, 320)).astype(np.float32) / 255.0
                x = np.expand_dims(x, 0)
                tstart = time.time()
                interpreter.set_tensor(input_idx, x)
                interpreter.invoke()
                # Out read (placeholder; shape depends on model)
                outs = [interpreter.get_tensor(o['index']) for o in output_details]
                infer_ms = (time.time() - tstart) * 1000.0
                cv2.putText(frame, f"TFLite {infer_ms:.1f} ms", (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                # Draw fake boxes to illustrate overlay
                if draw_boxes:
                    cv2.rectangle(frame, (20,20), (120,120), (0,255,0), 2)
                    cv2.putText(frame, "object:0.87", (22,16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            else:
                # Canny fallback
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 50, 150)
                frame = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            frames += 1
            fps = frames / (time.time() - t0)
            fps_box.metric("FPS (approx)", f"{fps:.1f}")
            frame_bgr = frame
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
        cap.release()
        st.success("Done. Replay by clicking 'Run / Restart'.")
