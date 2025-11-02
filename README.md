# Unusual Object Detection - Interview Submission

## 🎯 What This Does

Detects unusual objects held by people in video footage using:
1. **YOLOv8n** for person detection
2. **MediaPipe** for hand localization (optional)
3. **Classical Computer Vision** for object detection (no ML training needed!)

## ✅ Key Features

- ✅ **Works immediately** - No model training required
- ✅ **Standalone** - Single file (~550 lines)
- ✅ **Classical CV** - Uses skin detection, contour analysis, color variance
- ✅ **Privacy-aware** - Only processes bbox coordinates

## 📦 Installation

### Quick Start (5 minutes)

```bash
# 1. Install dependencies
pip install opencv-python numpy onnxruntime mediapipe

# 2. Ensure model exists
ls models/yolov8n-person.onnx

# 3. Run demo
python -m src.cli.detect.py --input video.mp4 --output result.mp4 --show
```

### Detailed Setup

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements_interview.txt

# Verify installation
python -c "import cv2, onnxruntime; print('✅ Ready!')"
```

## 🚀 Usage

### Basic Usage

```bash
# Process video file
python -m src.cli.detect.py --input input.mp4 --output output.mp4

# With real-time visualization
python -m src.cli.detect.py --input input.mp4 --output output.mp4 --show

# Webcam demo
python -m src.cli.detect.py --input 0 --show
```

### Advanced Options

```bash
# Without MediaPipe (faster, slightly less accurate)
python -m src.cli.detect.py --input video.mp4 --no-mediapipe --show

# Custom model path
python -m src.cli.detect.py --input video.mp4 --model path/to/model.onnx

# Verbose logging
python -m src.cli.detect.py --input video.mp4 --verbose --show
```

## 🧠 How It Works

### Architecture

```
Video Input
    ↓
Person Detector (YOLOv8n ONNX)
    ↓
Hand Localizer (MediaPipe or Heuristic)
    ↓
Classical CV Object Detector
    ├─ Skin tone detection
    ├─ Contour analysis
    ├─ Color variance
    └─ Edge density
    ↓
Visualization & Output
```

### Object Detection Algorithm

The system uses **classical computer vision** (no ML training needed):

1. **Skin Detection**: Detect skin pixels using HSV thresholds
   - Less skin = likely holding object

2. **Contour Analysis**: Find distinct shapes in hand region
   - More contours = complex object present

3. **Color Variance**: Measure color diversity
   - High variance = non-uniform object colors

4. **Edge Density**: Count edge pixels (Canny)
   - Many edges = distinct object boundaries

**Decision Rule:**
- Object detected if confidence > 0.5
- Confidence computed from weighted features
- No ML model required!

### MediaPipe not available
```bash
# System will automatically fall back to heuristic mode
# Or install MediaPipe:
pip install mediapipe
```


## 💡 Design Decisions

### Why Classical CV?

1. **No training data needed** - Works out of the box
2. **Explainable** - Can inspect features (skin ratio, contours, etc.)
3. **Fast** - No GPU required
4. **Privacy-friendly** - No model memorization concerns

### Limitations

1. **Accuracy**: A bit low
2. **Lighting**: Sensitive to illumination changes
3. **Occlusion**: May miss partially occluded objects
4. **False positives**: Complex hand gestures may trigger detection

### Future Improvements

- Add ML classifier for higher accuracy (mobilenetv3)
- Train novelty detector for unusual objects
- Add object tracking for temporal consistency
- Implement SORT tracker for person ID persistence

## 📝 Code Structure

The demo is a project with:

- **Data structures**: BoundingBox, PersonDetection, HandRegion, ObjectAnalysis
- **PersonDetector**: YOLOv8n ONNX inference
- **HandLocalizer**: MediaPipe pose estimation or heuristic fallback
- **ClassicalObjectDetector**: Skin/contour/color/edge analysis
- **Visualizer**: OpenCV drawing utilities
- **UnusualObjectDetector**: Main pipeline orchestrator
- **CLI**: Command-line interface with

