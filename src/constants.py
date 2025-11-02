"""
Configuration constants for the unusual object detection pipeline.

This module centralizes magic numbers and thresholds used throughout the codebase
for maintainability and transparency (Constitution Principle VII: Code Clarity).

All constants are documented with their rationale and acceptable ranges.
"""

# ============================================================================
# PERSON DETECTION CONSTANTS
# ============================================================================

# Person height constraints (in pixels)
# Rationale: Designed for long-distance surveillance (10-30m range)
# Typical person at 20m distance appears 50-150px tall in 1080p video
PERSON_HEIGHT_MIN = 50  # pixels - Below this likely noise or children
PERSON_HEIGHT_MAX = 150  # pixels - Above this likely too close or misdetection

# YOLOv8 detection thresholds
PERSON_CONF_THRESHOLD_DEFAULT = 0.25  # Confidence threshold for person detection
PERSON_CONF_THRESHOLD_EDGE = 0.30  # Higher threshold for edge devices (reduce false positives)
PERSON_NMS_THRESHOLD = 0.45  # Non-maximum suppression IoU threshold

# ============================================================================
# TRACKING CONSTANTS
# ============================================================================

# IoU-based tracker parameters
# Rationale: Tuned for 10-30 FPS video with smooth person motion
TRACKER_MAX_AGE = 30  # frames - Keep track alive for 30 frames without detection (~1-3 seconds)
TRACKER_MIN_HITS = 3  # detections - Require 3 consecutive detections to confirm track
TRACKER_IOU_THRESHOLD = 0.3  # IoU threshold for matching detections to tracks

# Track deduplication
# Rationale: Prevent duplicate events for same person in short time window
TRACK_EVENT_COOLDOWN_FRAMES = 30  # frames - Min frames between events for same track

# ============================================================================
# POSE ESTIMATION CONSTANTS
# ============================================================================

# MediaPipe pose estimation
POSE_MODEL_COMPLEXITY_LITE = 0  # Fastest, lowest accuracy
POSE_MODEL_COMPLEXITY_FULL = 1  # Balanced (recommended for Jetson NX)
POSE_MODEL_COMPLEXITY_HEAVY = 2  # Slowest, highest accuracy (desktop only)

POSE_MIN_DETECTION_CONFIDENCE = 0.5  # Confidence to detect person in frame
POSE_MIN_TRACKING_CONFIDENCE = 0.5  # Confidence to track landmarks across frames

# Landmark visibility threshold
POSE_LANDMARK_VISIBILITY_THRESHOLD = 0.5  # Require ≥0.5 visibility for wrist/elbow

# ============================================================================
# HAND LOCALIZATION CONSTANTS  
# ============================================================================

# Heuristic hand localization (when pose estimation fails)
# Rationale: Hands typically in upper 30% of person bbox, split left/right
HAND_CROP_TOP_RATIO = 0.0  # Start at top of person bbox
HAND_CROP_HEIGHT_RATIO = 0.3  # Use top 30% of person height
HAND_CROP_WIDTH_RATIO = 0.5  # Split left/right (50% each)

# Hand crop padding (when using pose landmarks)
HAND_CROP_PADDING_RATIO = 0.2  # Expand hand bbox by 20% in all directions

# Hand crop size constraints
HAND_CROP_MIN_SIZE = 30  # pixels - Minimum hand crop dimension
HAND_CROP_MAX_SIZE = 300  # pixels - Maximum hand crop dimension

# ============================================================================
# OBJECTNESS CLASSIFIER CONSTANTS
# ============================================================================

# Binary classifier threshold
# Rationale: Threshold of 0.7 empirically determined to filter empty hands while
# preserving objects. Lower threshold increases false positives (empty hands classified as holding object).
OBJECTNESS_THRESHOLD = 0.7  # Probability that hand is holding an object

# ============================================================================
# OBJECT CLASSIFICATION CONSTANTS
# ============================================================================

# MobileNetV3 classifier confidence threshold
# Rationale: Require 60% confidence to assign classification label
# Lower confidence results labeled as "unknown"
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.6

# Known object categories (trained classes)
KNOWN_OBJECT_CATEGORIES = [
    "phone",
    "bag",
    "cup",
    "umbrella",
    "book",
    "bottle",
    "backpack",
    "handbag",
]

# Unknown classification label
CLASSIFICATION_UNKNOWN = "unknown"

# ============================================================================
# NOVELTY DETECTION CONSTANTS
# ============================================================================

# One-class SVM weirdness threshold
# Rationale: Scores ≥0.7 indicate object is unusual (outside normal distribution)
# Tuned to achieve ≤1 false alarm per 10 hours (SC-006)
NOVELTY_WEIRDNESS_THRESHOLD = 0.7  # Normalized distance from normal cluster [0, 1]

# Weirdness score normalization
# Rationale: SVM decision scores are unbounded, normalize to [0, 1] for interpretability
NOVELTY_SCORE_MIN = -1.0  # Typical "normal" object score
NOVELTY_SCORE_MAX = 3.0  # Typical "unusual" object score (3 std deviations)

# ============================================================================
# IMAGE PREPROCESSING CONSTANTS
# ============================================================================

# MobileNetV3 input size
IMAGE_INPUT_SIZE = 224  # pixels - 224x224 input for MobileNetV3

# ImageNet normalization statistics
# Rationale: MobileNetV3 trained on ImageNet, requires same normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]  # RGB channel means
IMAGENET_STD = [0.229, 0.224, 0.225]  # RGB channel standard deviations

# ============================================================================
# PERFORMANCE CONSTANTS
# ============================================================================

# FPS targets (Constitution Principle II: Real-time by Design)
TARGET_FPS_MIN = 10  # Minimum acceptable FPS (SC-001)
TARGET_FPS_JETSON_NX = 15  # Expected FPS on Jetson NX 15W mode
TARGET_FPS_RTX2060 = 30  # Expected FPS on RTX 2060

# Latency targets (SC-008)
TARGET_LATENCY_P95_MS = 200  # 95th percentile latency must be <200ms per frame

# Memory footprint target (SC-003)
TARGET_MEMORY_MB = 100  # Max memory footprint excluding video buffers

# ============================================================================
# LOGGING CONSTANTS
# ============================================================================

# Event logger buffer size
# Rationale: Buffer 100 events before flushing to disk (balance between latency and I/O)
EVENT_LOGGER_BUFFER_SIZE = 100  # events

# Log file rotation
LOG_ROTATION_SIZE_MB = 100  # Rotate log file every 100 MB
LOG_RETENTION_DAYS = 30  # Keep logs for 30 days

# ============================================================================
# EXPORT CONSTANTS
# ============================================================================

# JSON export schema version
EXPORT_SCHEMA_VERSION = "1.0.0"  # Semantic versioning

# CSV export configuration
CSV_FLOAT_PRECISION = 2  # Decimal places for float values
CSV_COLUMN_COUNT = 17  # Expected number of columns in CSV export

# Export validation
EXPORT_MAX_FILE_SIZE_MB = 5  # Target: exports should be <5 MB for 1000 events
EXPORT_MAX_EVENTS_PER_FILE = 10000  # Recommend splitting beyond 10k events

# ============================================================================
# VISUALIZATION CONSTANTS
# ============================================================================

# Bounding box colors (BGR format for OpenCV)
COLOR_PERSON_BBOX = (0, 255, 0)  # Green
COLOR_HAND_NORMAL = (0, 255, 255)  # Yellow
COLOR_HAND_UNUSUAL = (0, 0, 255)  # Red

# Text rendering
FONT_FACE = 1  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
FONT_THICKNESS = 1
TEXT_COLOR = (255, 255, 255)  # White
TEXT_BACKGROUND_COLOR = (0, 0, 0)  # Black

# Bounding box line thickness
BBOX_THICKNESS_PERSON = 2  # pixels
BBOX_THICKNESS_HAND = 2  # pixels

# ============================================================================
# BATCH PROCESSING CONSTANTS
# ============================================================================

# GPU batch sizes
BATCH_SIZE_CPU = 1  # No batching for CPU inference
BATCH_SIZE_JETSON_NX = 2  # Jetson NX optimal batch size
BATCH_SIZE_RTX2060 = 4  # RTX 2060 optimal batch size
BATCH_SIZE_RTX3090 = 8  # RTX 3090 optimal batch size

# ============================================================================
# CAMERA INPUT CONSTANTS
# ============================================================================

# Video capture buffer size
VIDEO_CAPTURE_BUFFER_FRAMES = 3  # Keep 3-frame buffer for smoothing

# RTSP stream configuration
RTSP_TRANSPORT_TCP = "tcp"  # Reliable but higher latency
RTSP_TRANSPORT_UDP = "udp"  # Lower latency but may drop packets
RTSP_LATENCY_MS = 100  # Target latency for RTSP streams
RTSP_RETRY_INTERVAL_SEC = 5  # Retry connection every 5 seconds on failure

# ============================================================================
# PRIVACY & SECURITY CONSTANTS
# ============================================================================

# Privacy-by-design constraints (Constitution Principle IV)
# Rationale: Ensure no PII leakage in logs or exports

PRIVACY_NO_RAW_FRAMES = True  # Never store raw video frames
PRIVACY_NO_FACIAL_FEATURES = True  # Never extract facial landmarks
PRIVACY_BBOX_ONLY = True  # Only store bounding box coordinates

# Detection event fields (allowlist)
PRIVACY_ALLOWED_FIELDS = [
    "event_id",
    "timestamp",
    "camera_id",
    "track_id",
    "person_bbox",
    "person_confidence",
    "object_bbox",
    "object_classification",
    "object_confidence",
    "is_unusual",
    "weirdness_score",
]

# ============================================================================
# MODEL FILE PATHS (relative to project root)
# ============================================================================

MODEL_YOLOV8N_DEFAULT = "models/yolov8n.pt"
MODEL_YOLOV8N_ONNX = "models/yolov8n.onnx"
MODEL_YOLOV8N_TENSORRT = "models/yolov8n.trt"

MODEL_OBJECTNESS_ONNX = "models/objectness_classifier.onnx"
MODEL_CLASSIFIER_ONNX = "models/mobilenetv3_small.onnx"
MODEL_NOVELTY_PKL = "models/novelty_detector.pkl"

# ============================================================================
# CONFIGURATION VALIDATION RANGES
# ============================================================================

# Valid ranges for user-configurable parameters
# Used by config validator to catch invalid configurations

VALID_RANGE_PERSON_CONF = (0.1, 0.9)  # Person confidence threshold
VALID_RANGE_OBJECTNESS = (0.5, 0.95)  # Objectness threshold
VALID_RANGE_CLASSIFICATION_CONF = (0.3, 0.95)  # Classification confidence
VALID_RANGE_WEIRDNESS = (0.5, 0.95)  # Weirdness threshold

VALID_RANGE_BATCH_SIZE = (1, 16)  # Batch size
VALID_RANGE_PERSON_HEIGHT_MIN = (30, 100)  # Min person height
VALID_RANGE_PERSON_HEIGHT_MAX = (100, 300)  # Max person height

VALID_RANGE_TRACKER_MAX_AGE = (10, 100)  # Tracker max age
VALID_RANGE_TRACKER_MIN_HITS = (1, 10)  # Tracker min hits

# ============================================================================
# SUCCESS CRITERIA CONSTANTS (from spec.md)
# ============================================================================

# SC-001: Throughput
SC_001_MIN_FPS = 10  # frames per second

# SC-002: Latency
SC_002_MAX_LATENCY_MS = 200  # milliseconds (p95)

# SC-003: Memory
SC_003_MAX_MEMORY_MB = 100  # megabytes (excluding video buffers)

# SC-004: Classification Accuracy
SC_004_MIN_ACCURACY = 0.80  # 80% accuracy on known objects

# SC-005: Tracking Accuracy
SC_005_MIN_IDF1 = 0.70  # 70% IDF1 score

# SC-006: False Alarm Rate
SC_006_MAX_FALSE_ALARMS_PER_10H = 1  # ≤1 false alarm per 10 hours

# SC-007: Export Performance
SC_007_MAX_EXPORT_TIME_1000_EVENTS_SEC = 2  # ≤2 seconds for 1000 events
SC_007_MAX_OPERATOR_REVIEW_TIME_8H_MIN = 2  # ≤2 minutes to review 8-hour log

# SC-008: Privacy Compliance
SC_008_NO_RAW_FRAMES = True  # No raw video frames in logs
SC_008_NO_FACIAL_FEATURES = True  # No facial features in logs
SC_008_SCHEMA_COMPLIANCE = True  # DetectionEvent schema compliance

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def get_batch_size_for_device(device: str) -> int:
    """
    Get recommended batch size for device type.
    
    Args:
        device: Device string ("cpu", "cuda", "cuda:0", etc.)
        
    Returns:
        Recommended batch size
    """
    if "cpu" in device.lower():
        return BATCH_SIZE_CPU
    # Default to Jetson NX batch size for unknown CUDA devices
    return BATCH_SIZE_JETSON_NX


def validate_person_height_range(min_height: int, max_height: int) -> bool:
    """
    Validate person height range is within acceptable bounds.
    
    Args:
        min_height: Minimum person height in pixels
        max_height: Maximum person height in pixels
        
    Returns:
        True if valid, False otherwise
    """
    if min_height < VALID_RANGE_PERSON_HEIGHT_MIN[0]:
        return False
    if max_height > VALID_RANGE_PERSON_HEIGHT_MAX[1]:
        return False
    if min_height >= max_height:
        return False
    return True


def validate_threshold(value: float, valid_range: tuple) -> bool:
    """
    Validate a threshold is within valid range.
    
    Args:
        value: Threshold value
        valid_range: (min, max) tuple
        
    Returns:
        True if valid, False otherwise
    """
    return valid_range[0] <= value <= valid_range[1]


# ============================================================================
# DEPRECATION WARNINGS
# ============================================================================

# If constants need to change in future versions, add deprecation warnings here:
# import warnings
# warnings.warn("CONSTANT_NAME is deprecated, use NEW_CONSTANT_NAME instead",
#               DeprecationWarning, stacklevel=2)
