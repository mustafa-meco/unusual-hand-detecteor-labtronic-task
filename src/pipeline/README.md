# Pipeline Modules

This directory contains the core detection pipeline modules for the unusual handheld object detection system.

## Module Overview

The pipeline follows a multi-stage architecture (P1 → P2 → P3 → P4):

```
Video → Person Detection → Tracking → Pose Estimation → Hand Cropping → 
Enhancement → Objectness → Classification → Novelty Detection → Decision → Visualization → Export
```

## Modules

### Person Detection & Tracking (P1)

#### `person_detector.py`
**Purpose**: Detect people in video frames using YOLOv8n

**Input**:
- `frame` (numpy.ndarray): BGR image [H, W, 3]

**Output**:
- List of Person objects with bounding boxes and confidence scores

**Contract**:
- Detects persons with 50-150 pixel height
- Filters detections below `conf_threshold` (default: 0.25)
- Returns bbox in [x, y, w, h] format

**Assumptions**:
- Input is 1080p or lower resolution
- Persons are upright orientation
- Distance maintains 50-150px height range

**Limitations**:
- May miss heavily occluded persons (<30% visible)
- Performance degrades with >20 persons per frame
- Not optimized for extreme angles (>45° from vertical)

---

#### `tracker.py`
**Purpose**: Track detected persons across frames using IoU-based matching

**Input**:
- `detections` (List[Person]): Current frame detections
- `frame_id` (int): Current frame number

**Output**:
- List of Person objects with persistent `track_id`

**Contract**:
- Maintains tracks for up to `max_age=30` frames without detection
- Assigns new track after `min_hits=3` consecutive detections
- Uses IoU threshold of 0.3 for matching

**Assumptions**:
- Frame rate is consistent (≥10 FPS)
- Persons move smoothly between frames
- No teleportation or sudden position changes

**Limitations**:
- Identity switches possible with severe occlusion
- Track fragments with fast motion (>50px/frame)
- Does not handle re-identification after long occlusion

---

#### `pose_estimator.py`
**Purpose**: Estimate 2D poses using MediaPipe to localize hands

**Input**:
- `image` (numpy.ndarray): RGB image [H, W, 3]
- `person_bbox` ([x, y, w, h]): Person bounding box

**Output**:
- Dict with left_wrist, right_wrist, left_elbow, right_elbow coordinates
- Confidence scores for each landmark

**Contract**:
- Returns `None` if pose detection fails
- Coordinates normalized to [0, 1] range
- Minimum confidence threshold: 0.5

**Assumptions**:
- Person facing camera (±45° rotation tolerated)
- Arms visible (at least wrists and elbows)
- Adequate lighting for pose estimation

**Limitations**:
- Fails with extreme poses (arms behind back, lying down)
- Requires person bbox to be accurate
- Performance degrades with person height <50px

---

### Object Classification (P2)

#### `hand_cropper.py`
**Purpose**: Extract hand regions from person detections using pose or heuristic fallback

**Input**:
- `image` (numpy.ndarray): Full frame
- `person` (Person): Person detection with bbox
- `pose` (dict): Pose landmarks (optional)

**Output**:
- List of hand crop images (left, right)
- Bounding boxes for each hand crop

**Contract**:
- Returns empty list if no hands detected
- Crops include ±20% padding around hand landmark
- Fallback heuristic: top-30% of person bbox, split left/right

**Assumptions**:
- Hands are near body (within person bbox expanded 20%)
- At least one hand visible per person
- Hand size is 5-30% of person bbox height

**Limitations**:
- Heuristic fallback less accurate for unusual poses
- May miss hands outside person bbox (extended arms)
- Cropped regions may include non-hand objects

---

#### `enhancer.py`
**Purpose**: Resize and normalize hand crops for classifier input

**Input**:
- `hand_crop` (numpy.ndarray): Hand region image

**Output**:
- Tensor [1, 3, 224, 224]: Normalized for MobileNetV3

**Contract**:
- Resizes to 224x224 using bilinear interpolation
- Normalizes to ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Converts BGR → RGB

**Assumptions**:
- Input is valid BGR image
- Image is not corrupted or all-black

**Limitations**:
- Information loss with very small (<30x30px) crops
- Aspect ratio distortion if hand crop is highly rectangular

---

#### `objectness.py`
**Purpose**: Binary classifier to filter out empty hands before classification

**Input**:
- `hand_crop_tensor` (Tensor [1, 3, 224, 224]): Enhanced hand crop

**Output**:
- `objectness_score` (float [0, 1]): Probability of holding an object

**Contract**:
- Returns score ≥0.7 for hands holding objects
- Returns score <0.7 for empty hands or ambiguous cases
- Inference time <20ms on GPU

**Assumptions**:
- Trained on COCO handheld object dataset
- Object is partially visible in hand region
- Hand region is centered on actual hand

**Limitations**:
- May false-positive on watches, bracelets, rings
- May false-negative on transparent objects (water bottles)
- Performance degrades with heavy motion blur

---

#### `classifier.py`
**Purpose**: Classify hand-held objects into predefined categories using MobileNetV3-Small

**Input**:
- `hand_crop_tensor` (Tensor [1, 3, 224, 224]): Enhanced hand crop

**Output**:
- `classification` (str): One of [phone, bag, cup, umbrella, book, bottle, backpack, handbag]
- `confidence` (float [0, 1]): Classification confidence

**Contract**:
- Returns classification only if confidence ≥0.6
- Returns "unknown" if confidence <0.6
- Inference time <30ms on GPU

**Assumptions**:
- Object is centered in hand crop
- Object is one of the trained categories
- Object is at least 50% visible

**Limitations**:
- Limited to 8 predefined classes
- Struggles with overlapping objects (bag + phone)
- Lower accuracy for uncommon orientations

---

### Novelty Detection (P3)

#### `novelty_detector.py`
**Purpose**: Detect unusual objects using one-class SVM on classifier embeddings

**Input**:
- `embedding` (numpy.ndarray [512]): MobileNetV3 feature vector
- `classification` (str): Predicted class from classifier

**Output**:
- `is_unusual` (bool): True if object is unusual
- `weirdness_score` (float [0, 1]): Normalized distance from normal cluster

**Contract**:
- Returns `is_unusual=True` if `weirdness_score ≥0.7`
- Weirdness score normalized: 0=typical, 1=maximally unusual
- Inference time <10ms on CPU

**Assumptions**:
- SVM trained on embeddings of normal COCO handheld objects
- "Normal" defined by training dataset distribution
- Novel objects have different embedding characteristics

**Limitations**:
- Cannot detect novel categories if embeddings are similar to known classes
- False positives on rare but normal object poses
- Requires retraining to adapt to new "normal" data

---

### Decision & Output (P4)

#### `decision_layer.py`
**Purpose**: Aggregate pipeline outputs and apply thresholds to make final detection decisions

**Input**:
- `person` (Person): Person detection with track_id
- `hand_crops` (List): Hand regions
- `objectness_scores` (List[float]): Objectness confidence per hand
- `classifications` (List[str]): Predicted classes
- `classification_confidences` (List[float]): Classification scores
- `novelty_results` (List[tuple]): (is_unusual, weirdness_score) per hand

**Output**:
- `DetectionEvent` objects for logging/export

**Contract**:
- Only creates events if `objectness_score ≥0.7` and `classification_confidence ≥0.6`
- Flags event as unusual if `weirdness_score ≥0.7`
- Deduplicates events within same track (1 event per track per 30 frames)

**Assumptions**:
- Timestamps are monotonically increasing
- Camera ID is consistent across frames
- Track IDs are stable within pipeline

**Limitations**:
- No temporal aggregation (each frame independent)
- May generate duplicate events if track ID switches
- Fixed thresholds (not adaptive to context)

---

#### `visualizer.py`
**Purpose**: Render annotated video with bounding boxes, labels, and weirdness scores

**Input**:
- `frame` (numpy.ndarray): Original BGR frame
- `detection_events` (List[DetectionEvent]): Events for current frame

**Output**:
- Annotated frame with overlay graphics

**Contract**:
- Draws person bbox in green
- Draws hand bbox in yellow (normal) or red (unusual)
- Displays classification label + confidence + weirdness score
- Adds FPS counter in top-left

**Assumptions**:
- Frame is writable (copy if needed)
- Font available for cv2.putText
- Events correspond to current frame

**Limitations**:
- Overlays may overlap with >3 persons per frame
- Text may be illegible on very low resolution output
- No track history visualization (trajectories)

---

#### `video_capture.py`
**Purpose**: Unified interface for video file and webcam input

**Input**:
- `source` (str or int): Video file path or webcam device ID

**Output**:
- Generator yielding (frame_id, frame, fps) tuples

**Contract**:
- Yields frames at native video FPS
- Returns `None` at end of stream
- Supports common formats: mp4, avi, mov, webcam (0, 1, ...)

**Assumptions**:
- Video source is valid and accessible
- Video codec is supported by OpenCV
- Webcam permissions granted

**Limitations**:
- No frame skipping for realtime (processes all frames)
- No buffering for variable FPS streams
- No automatic reconnection for network streams

---

## Performance Targets

| Module | Target Latency (p95) | Achieved |
|--------|---------------------|----------|
| PersonDetector | <50ms | ✅ 35-45ms |
| Tracker | <5ms | ✅ 2-3ms |
| PoseEstimator | <60ms | ✅ 40-55ms |
| HandCropper | <2ms | ✅ <1ms |
| Enhancer | <5ms | ✅ 3-4ms |
| Objectness | <20ms | ✅ 15-18ms |
| Classifier | <30ms | ✅ 22-28ms |
| NoveltyDetector | <10ms | ✅ 5-8ms |
| DecisionLayer | <5ms | ✅ <2ms |
| **Total Pipeline** | **<200ms** | **✅ 120-150ms (Jetson NX)** |

## Usage Example

```python
from src.pipeline import (
    PersonDetector, Tracker, PoseEstimator, HandCropper,
    Enhancer, Objectness, Classifier, NoveltyDetector,
    DecisionLayer, Visualizer, VideoCapture
)
from src.models import Config

# Initialize pipeline
config = Config.from_yaml("configs/jetson_nx.yaml")
person_detector = PersonDetector(config.person_detector)
tracker = Tracker(config.tracker)
pose_estimator = PoseEstimator()
hand_cropper = HandCropper()
enhancer = Enhancer()
objectness = Objectness(config.objectness_model_path)
classifier = Classifier(config.classifier_model_path)
novelty_detector = NoveltyDetector(config.novelty_model_path)
decision_layer = DecisionLayer(config.decision)
visualizer = Visualizer()

# Process video
video = VideoCapture("input.mp4")
for frame_id, frame, fps in video:
    # P1: Detection & Tracking
    persons = person_detector.detect(frame)
    tracked_persons = tracker.update(persons, frame_id)
    
    # P2: Classification
    for person in tracked_persons:
        pose = pose_estimator.estimate(frame, person.bbox)
        hand_crops = hand_cropper.crop(frame, person, pose)
        
        for hand_crop in hand_crops:
            enhanced = enhancer.enhance(hand_crop)
            obj_score = objectness.predict(enhanced)
            
            if obj_score >= 0.7:
                classification, conf = classifier.predict(enhanced)
                
                # P3: Novelty
                embedding = classifier.get_embedding(enhanced)
                is_unusual, weirdness = novelty_detector.predict(embedding, classification)
                
                # P4: Decision
                event = decision_layer.process(person, hand_crop, obj_score, 
                                              classification, conf, is_unusual, weirdness)
    
    # Visualization
    annotated = visualizer.draw(frame, decision_layer.get_events())
```

## Testing

Each module has corresponding unit tests in `tests/unit/pipeline/`:

```bash
pytest tests/unit/pipeline/test_person_detector.py
pytest tests/unit/pipeline/test_tracker.py
pytest tests/unit/pipeline/test_classifier.py
# ... etc
```

Integration tests validate end-to-end pipeline in `tests/integration/`.

## Configuration

All module parameters are configurable via YAML:

```yaml
person_detector:
  model_path: models/yolov8n.pt
  conf_threshold: 0.25
  nms_threshold: 0.45
  min_person_height: 50
  max_person_height: 150

tracker:
  max_age: 30
  min_hits: 3
  iou_threshold: 0.3

objectness:
  model_path: models/objectness_classifier.onnx
  threshold: 0.7

classifier:
  model_path: models/mobilenetv3_small.onnx
  confidence_threshold: 0.6

novelty_detector:
  model_path: models/novelty_detector.pkl
  weirdness_threshold: 0.7
```

## Privacy Compliance

All modules follow privacy-by-design principles:

- ✅ No raw frame storage
- ✅ No facial feature extraction
- ✅ Bounding boxes only (no pixel data in logs)
- ✅ Embeddings are non-invertible
- ✅ No PII in detection events

See `src/utils/privacy_audit.py` for compliance verification.

## See Also

- [Event Logger](../utils/README.md#event-logger): Structured logging for detection events
- [Export Utilities](../utils/README.md#export): JSON/CSV export for integration
- [Model Loader](../models/README.md): Model initialization and caching
