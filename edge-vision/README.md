# Edge Vision: On-device CV Pipeline

This is a minimal demo that plays a local sample video, shows FPS, and (optionally) uses a TFLite model if added.

## Quickstart
```bash
pip install -r requirements.txt
streamlit run apps/streamlit_app.py
```

### Optional TFLite
- Put your model at `models/model.tflite`. The app will attempt to load it.
- If missing or unsupported, the app will fall back to a **Canny edge** visualizer.

### Benchmark
```bash
python tools/benchmark.py --video data/sample.mp4
```
