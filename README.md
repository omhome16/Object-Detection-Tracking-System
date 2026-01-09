# Object Detection + Tracking System

A real-time object detection and multi-object tracking system using **YOLOv8** and **DeepSORT**, with a modern React + FastAPI web interface.

## Demo

The system provides real-time detection with persistent object IDs, counting lines, and statistics display.

---

## Features

- **Real-time Object Detection** using YOLOv8 (nano to extra-large models)
- **Multi-Object Tracking** with DeepSORT for persistent ID assignment
- **Web Interface** built with React + Vite frontend and FastAPI backend
- **Multiple Application Modes:**
  - People Counting (bidirectional with line crossing)
  - Vehicle Tracking (cars, trucks, buses, motorcycles)
  - Retail Analytics (zone-based dwell time)

---

## Technical Background

### YOLOv8 (You Only Look Once)

YOLO is a state-of-the-art, real-time object detection algorithm. Unlike traditional detection methods that apply classifiers to different regions of an image, YOLO treats detection as a regression problem.

**How it works:**
1. Divides the image into an S×S grid
2. Each grid cell predicts B bounding boxes and confidence scores
3. Each box prediction includes (x, y, w, h, confidence)
4. Non-Maximum Suppression (NMS) removes duplicate detections

**Key advantages:**
- Single forward pass through the network (extremely fast)
- Global context awareness (sees entire image at once)
- Generalizes well to new domains

```
Input Image → CNN Backbone → Feature Pyramid → Detection Head → Bounding Boxes
```

### DeepSORT (Deep Simple Online Realtime Tracking)

DeepSORT extends the SORT algorithm by adding a deep appearance descriptor to reduce identity switches.

**Core Components:**

1. **Kalman Filter**: Predicts object motion between frames
   - State vector: [x, y, a, h, vx, vy, va, vh]
   - (center position, aspect ratio, height, and their velocities)

2. **Hungarian Algorithm**: Optimal assignment between detections and tracks
   - Minimizes total cost of matching
   - O(n³) complexity

3. **Deep Appearance Descriptor**: CNN-based feature extraction
   - 128-dimensional embedding per detection
   - Reduces ID switches during occlusions

**Matching Cascade:**
```
Detections ────┬──→ Kalman Prediction ──→ Hungarian Matching ──→ Track Updates
               │                              ↑
               └──→ ReID Features ────────────┘
```

### Multi-Object Tracking Metrics

- **MOTA** (Multi-Object Tracking Accuracy): Overall tracking performance
- **IDF1**: Identity F1 score for measuring ID consistency
- **ID Switches**: Number of times an object's ID changes incorrectly

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React + Vite)                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │ Mode Select │  │ Video Feed  │  │ Statistics  │              │
│  └─────────────┘  └─────────────┘  └─────────────┘              │
└────────────────────────────┬────────────────────────────────────┘
                             │ WebSocket
┌────────────────────────────▼────────────────────────────────────┐
│                     Backend (FastAPI)                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Video Processing Pipeline              │   │
│  │  ┌──────────┐    ┌──────────┐    ┌──────────┐           │   │
│  │  │  YOLO    │ →  │ DeepSORT │ →  │   App    │           │   │
│  │  │ Detector │    │ Tracker  │    │  Logic   │           │   │
│  │  └──────────┘    └──────────┘    └──────────┘           │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
object-detection-tracking/
├── backend/
│   └── server.py              # FastAPI server with WebSocket
├── frontend/
│   ├── src/
│   │   ├── App.tsx            # Main React component
│   │   └── index.css          # Dark theme styles
│   ├── package.json
│   └── vite.config.ts
├── src/
│   ├── detector.py            # YOLOv8 wrapper
│   ├── tracker.py             # DeepSORT wrapper
│   ├── utils.py               # Drawing and utilities
│   └── applications/
│       ├── people_counter.py  # Counting with line crossing
│       ├── vehicle_tracker.py # Vehicle classification
│       └── retail_analytics.py# Zone-based analytics
├── config/
│   └── config.yaml            # Configuration settings
├── main.py                    # CLI entry point
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.8+
- Node.js 18+
- Webcam or video file

### Backend Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/object-detection-tracking.git
cd object-detection-tracking

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Frontend Setup

```bash
cd frontend
npm install
```

### GPU Acceleration (Optional)

For NVIDIA GPUs with CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## Usage

### Web Interface

Start both backend and frontend:

```bash
# Terminal 1: Backend
cd backend
python server.py
# Runs on http://localhost:8000

# Terminal 2: Frontend
cd frontend
npm run dev
# Runs on http://localhost:3000
```

Open http://localhost:3000 in your browser.

### Command Line Interface

```bash
# People counting with webcam
python main.py --source 0 --mode people --show

# Vehicle tracking with video file
python main.py --source traffic.mp4 --mode vehicle --show --save

# Retail analytics
python main.py --source store.mp4 --mode retail --show --heatmap
```

### CLI Options

| Option | Description | Default |
|--------|-------------|---------|
| `--source` | Video source (0 for webcam, or file path) | `0` |
| `--mode` | Mode: `people`, `vehicle`, `retail`, `detect`, `track` | `people` |
| `--model` | YOLO model size: `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l` | `yolov8n` |
| `--confidence` | Detection confidence threshold (0-1) | `0.5` |
| `--show` | Display output window | `False` |
| `--save` | Save output video | `False` |

### Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset counters |
| `s` | Save snapshot |

---

## Configuration

Edit `config/config.yaml` to customize:

```yaml
detector:
  model: "yolov8n.pt"           # Model size (n/s/m/l/x)
  confidence_threshold: 0.5      # Detection confidence
  device: "auto"                 # auto/cpu/cuda

tracker:
  max_age: 30                    # Frames before track deletion
  n_init: 3                      # Frames before track confirmation
  max_cosine_distance: 0.3       # ReID matching threshold

people_counter:
  line_start: [0.0, 0.5]         # Counting line start (normalized)
  line_end: [1.0, 0.5]           # Counting line end
  direction: "horizontal"         # Line orientation
```

---

## How It Works

### People Counting

1. Detect all persons in frame using YOLOv8
2. Track each person with DeepSORT (assigns persistent ID)
3. Track centroid position over time
4. When centroid crosses the counting line:
   - Determine direction (up/down or left/right)
   - Increment IN or OUT counter

### Vehicle Tracking

1. Detect vehicles (cars, trucks, buses, motorcycles)
2. Classify by COCO class ID
3. Track with DeepSORT
4. Count by vehicle type

### Retail Analytics

1. Define zones of interest in the store
2. Track customers entering each zone
3. Calculate dwell time (time spent in zone)
4. Generate heatmaps of customer presence

---

## Performance Tips

1. **Use smaller models** for faster inference: `yolov8n.pt`
2. **Enable GPU**: Install CUDA-enabled PyTorch
3. **Lower resolution**: Reduce input video resolution
4. **Increase confidence**: Reduces false positives

### Benchmarks (RTX 3060)

| Model | Resolution | FPS |
|-------|------------|-----|
| YOLOv8n | 640×480 | 45 |
| YOLOv8s | 640×480 | 35 |
| YOLOv8m | 640×480 | 25 |

---

## References

- [YOLOv8 by Ultralytics](https://github.com/ultralytics/ultralytics)
- [DeepSORT Paper](https://arxiv.org/abs/1703.07402)
- [SORT Algorithm](https://arxiv.org/abs/1602.00763)
- [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime)

---

## License

MIT License

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -m "Add feature"`
4. Push to branch: `git push origin feature-name`
5. Open a Pull Request
