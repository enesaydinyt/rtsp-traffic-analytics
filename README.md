# RTSP Traffic Analytics

Real-time **person & vehicle detection, tracking and counting** on RTSP camera streams using YOLOv8 + ByteTrack with a **modern CustomTkinter desktop GUI**.

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-orange)
![CustomTkinter](https://img.shields.io/badge/GUI-CustomTkinter-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

- **Modern dark GUI** - CustomTkinter desktop app with clean camera view and sidebar controls
- **Live RTSP stream** processing with low-latency background frame grabber
- **YOLOv8 + ByteTrack** object tracking (person, car, bus, truck, motorcycle, bicycle)
- **Unique counting** - each person/vehicle counted only once with duplicate & proximity filters
- **Moving vehicles only** - parked cars are ignored (motion threshold)
- **Live settings panel** - change model, confidence, IOU, inference size, upscale with sliders
- **Video recording** at real FPS (no fast-forward playback issue)
- **CUDA + FP16** auto-detection for GPU acceleration
- **Counter reset** button to start fresh

## Screenshot

```
┌──────────────────────────────────┬──────────────┐
│                                  │  TRAFFIC     │
│        Clean Camera View         │  ANALYTICS   │
│     (only detection boxes)       │              │
│                                  │  [KISI] [ARAC]│
│                                  │  FPS / Model │
│                                  │  ⏺ Record    │
│                                  │  Settings... │
└──────────────────────────────────┴──────────────┘
```

## Quick Start

```bash
# Clone
git clone https://github.com/<your-username>/rtsp-traffic-analytics.git
cd rtsp-traffic-analytics

# Install dependencies
pip install -r requirements.txt

# For CUDA support (recommended):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Edit RTSP URL in counter.py (line 27), then run
python counter.py
```

## GUI Controls

| Control | Description |
|---------|-------------|
| Model dropdown | Select YOLOv8 variant (n / s / m / l) |
| Confidence slider | Detection confidence threshold |
| IOU slider | IOU threshold for NMS |
| Infer Size dropdown | Inference resolution (640 / 960 / 1280) |
| Upscale slider | Pre-inference upscale factor |
| Min Track Hits slider | Frames before a track is counted |
| Vehicle Move Px slider | Min displacement to consider vehicle "moving" |
| Record button | Start / stop MP4 recording |
| Reset button | Reset all counters to zero |

## Requirements

- Python 3.8+
- NVIDIA GPU recommended (CUDA support auto-detected)
- RTSP camera stream

## Project Structure

```
├── counter.py          # Main application (CustomTkinter GUI)
├── requirements.txt    # Python dependencies
├── .gitignore
├── recordings/         # Saved video recordings (auto-created)
└── README.md
```

## Performance Tips

| Profile | Model | Infer Size | Upscale | Expected FPS (RTX 2060) |
|---------|-------|-----------|---------|------------------------|
| Speed | yolov8n.pt | 640 | 1.0x | 25-35 |
| Balanced | yolov8s.pt | 960 | 1.0x | 15-22 |
| Accuracy | yolov8m.pt | 1280 | 1.2x | 8-15 |

## License

MIT
