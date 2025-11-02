"""Pipeline modules for real-time object detection and analysis.

This package contains the core processing pipeline modules:
- video_capture: Video input handling and frame extraction
- person_detector: YOLOv8n-based person detection
- tracker: Multi-object tracking with ByteTrack/SORT
- pose_estimator: MediaPipe-based pose estimation and hand localization  
- hand_cropper: Hand region cropping and preprocessing
- enhancer: Image enhancement for object detection
- objectness_detector: Objectness scoring for unusual object detection
- object_classifier: Object classification and novelty detection
- visualizer: Detection visualization and annotation
- pipeline: Main processing pipeline orchestrator
"""

from .video_capture import VideoCapture, VideoWriter, create_test_video
from .person_detector import PersonDetector, create_test_detector, benchmark_detector
from .tracker import Tracker
from .pose_estimator import PoseEstimator, benchmark_pose_estimator
from .hand_cropper import HandCropper, benchmark_hand_cropper
from .enhancer import Enhancer, benchmark_enhancer
from .objectness import ObjectnessClassifier, benchmark_objectness_classifier
from .visualizer import Visualizer, create_test_visualizer, benchmark_visualizer

__all__ = [
    # Video I/O
    'VideoCapture',
    'VideoWriter', 
    'create_test_video',
    
    # Person Detection
    'PersonDetector',
    'create_test_detector',
    'benchmark_detector',
    
    # Multi-Object Tracking
    'Tracker',
    
    # Pose Estimation and Hand Processing
    'PoseEstimator',
    'benchmark_pose_estimator',
    'HandCropper',
    'benchmark_hand_cropper',
    'Enhancer',
    'benchmark_enhancer',
    
    # Object Detection and Classification
    'ObjectnessClassifier',
    'benchmark_objectness_classifier',
    
    # Visualization
    'Visualizer',
    'create_test_visualizer',
    'benchmark_visualizer',
]
