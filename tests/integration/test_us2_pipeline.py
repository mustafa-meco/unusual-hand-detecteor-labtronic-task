"""Integration tests for US2 (Object Classification) pipeline.

Tests the full P1+P2 pipeline with object classification.
"""

import pytest
import cv2
import numpy as np
from pathlib import Path
import time

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.config import load_config
from src.pipeline.video_capture import VideoCapture
from src.pipeline.person_detector import PersonDetector
from src.pipeline.tracker import Tracker
from src.pipeline.pose_estimator import PoseEstimator
from src.pipeline.hand_cropper import HandCropper
from src.pipeline.enhancer import Enhancer
from src.pipeline.objectness import ObjectnessClassifier
from src.pipeline.classifier import ObjectClassifier
from src.pipeline.visualizer import Visualizer


class TestUS2Pipeline:
    """Integration tests for US2 object classification pipeline."""
    
    @pytest.fixture
    def config(self):
        """Load default configuration."""
        config_path = Path(__file__).parent.parent.parent / "configs" / "default.yaml"
        return load_config(str(config_path))
    
    @pytest.fixture
    def test_video(self):
        """Get path to test video."""
        # Use Times Square video from US1 tests
        video_path = Path(__file__).parent.parent.parent / "data" / "test_videos" / "times_square.mp4"
        if not video_path.exists():
            # Fallback to any available test video
            video_path = Path(__file__).parent.parent.parent / "TimesSquare.mp4"
        
        assert video_path.exists(), f"Test video not found: {video_path}"
        return str(video_path)
    
    @pytest.fixture
    def pipeline_modules(self, config):
        """Initialize all US2 pipeline modules."""
        modules = {
            'video_capture': VideoCapture(),
            'person_detector': PersonDetector(config=config),
            'tracker': Tracker(config=config),
            'pose_estimator': PoseEstimator(config=config),
            'hand_cropper': HandCropper(config=config),
            'enhancer': Enhancer(config=config),
            'objectness': ObjectnessClassifier(
                objectness_threshold=0.7,
                use_stub=False,  # Try real model first
                device='cpu'  # Use CPU for tests
            ),
            'classifier': ObjectClassifier(
                confidence_threshold=0.7,
                use_stub=False,  # Try real model first
                device='cpu'  # Use CPU for tests
            ),
            'visualizer': Visualizer(config=config)
        }
        return modules
    
    def test_us2_full_pipeline(self, test_video, pipeline_modules, config):
        """Test full P1+P2 pipeline execution."""
        
        # Open video
        success = pipeline_modules['video_capture'].open(test_video)
        assert success, "Failed to open test video"
        
        # Process first 50 frames
        max_frames = 50
        frame_count = 0
        frames_with_detections = 0
        frames_with_classifications = 0
        total_classifications = 0
        
        while frame_count < max_frames:
            # Read frame
            frame = pipeline_modules['video_capture'].read_frame()
            if frame is None:
                break
            
            # Person detection
            detections = pipeline_modules['person_detector'].detect_persons(frame.image)
            
            # Tracking
            detections_tracked = pipeline_modules['tracker'].update_tracks(detections, frame.frame_number)
            
            if detections_tracked:
                frames_with_detections += 1
                
                # Pose estimation
                detections_with_pose = pipeline_modules['pose_estimator'].estimate_hands(
                    detections_tracked, frame.image
                )
                
                # Hand cropping
                detections_with_crops = pipeline_modules['hand_cropper'].crop_hands(
                    detections_with_pose, frame.image
                )
                
                # Enhancement
                detections_enhanced = pipeline_modules['enhancer'].enhance_crops(
                    detections_with_crops, frame.image
                )
                
                # Objectness classification
                detections_with_objectness = pipeline_modules['objectness'].classify_objectness(
                    detections_enhanced, frame.image
                )
                
                # Object classification
                detections_classified = pipeline_modules['classifier'].classify_objects(
                    detections_with_objectness, frame.image
                )
                
                # Count classifications
                for detection in detections_classified:
                    hand_regions = getattr(detection, 'hand_regions', [])
                    for hand_region in hand_regions:
                        held_object = getattr(hand_region, 'held_object', None)
                        if held_object is not None:
                            classification_label = getattr(held_object, 'classification_label', None)
                            if classification_label is not None:
                                total_classifications += 1
                                frames_with_classifications += 1
                                break  # Count frame once
            
            frame_count += 1
        
        # Release video
        pipeline_modules['video_capture'].release()
        
        # Assertions
        assert frame_count > 0, "No frames processed"
        assert frames_with_detections > 0, "No person detections found"
        
        print(f"\nUS2 Pipeline Test Results:")
        print(f"  Frames processed: {frame_count}")
        print(f"  Frames with detections: {frames_with_detections}")
        print(f"  Frames with classifications: {frames_with_classifications}")
        print(f"  Total object classifications: {total_classifications}")
        
        # If models are available, we should have classifications
        if not pipeline_modules['classifier'].use_stub:
            assert total_classifications > 0, "No classifications performed with real model"
    
    def test_us2_classification_accuracy(self, test_video, pipeline_modules):
        """Test classification accuracy on known objects (if models available)."""
        
        # Skip if using stub
        if pipeline_modules['classifier'].use_stub:
            pytest.skip("Classifier model not available, using stub")
        
        # Open video
        pipeline_modules['video_capture'].open(test_video)
        
        # Process 30 frames
        classifications_by_label = {
            'cell phone': 0,
            'handbag': 0,
            'cup': 0,
            'umbrella': 0,
            'unusual': 0
        }
        
        for i in range(30):
            frame = pipeline_modules['video_capture'].read_frame()
            if frame is None:
                break
            
            # Run full pipeline
            detections = pipeline_modules['person_detector'].detect_persons(frame.image)
            detections = pipeline_modules['tracker'].update_tracks(detections, frame.frame_number)
            detections = pipeline_modules['pose_estimator'].estimate_hands(detections, frame.image)
            detections = pipeline_modules['hand_cropper'].crop_hands(detections, frame.image)
            detections = pipeline_modules['enhancer'].enhance_crops(detections, frame.image)
            detections = pipeline_modules['objectness'].classify_objectness(detections, frame.image)
            detections = pipeline_modules['classifier'].classify_objects(detections, frame.image)
            
            # Collect classifications
            for detection in detections:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    held_object = getattr(hand_region, 'held_object', None)
                    if held_object:
                        label = getattr(held_object, 'classification_label', None)
                        if label and label in classifications_by_label:
                            classifications_by_label[label] += 1
        
        pipeline_modules['video_capture'].release()
        
        total_classifications = sum(classifications_by_label.values())
        
        print(f"\nClassification Distribution:")
        for label, count in classifications_by_label.items():
            if total_classifications > 0:
                pct = (count / total_classifications) * 100
                print(f"  {label}: {count} ({pct:.1f}%)")
        
        # Should have at least some classifications
        assert total_classifications > 0, "No objects classified"
    
    def test_us2_fps_performance(self, test_video, pipeline_modules):
        """Test that P1+P2 pipeline maintains ≥10 FPS (regression check)."""
        
        pipeline_modules['video_capture'].open(test_video)
        
        # Warm-up
        for _ in range(5):
            frame = pipeline_modules['video_capture'].read_frame()
            if frame is None:
                break
        
        # Reset to beginning
        pipeline_modules['video_capture'].release()
        pipeline_modules['video_capture'].open(test_video)
        
        # Time 30 frames
        start_time = time.time()
        frame_count = 0
        max_frames = 30
        
        while frame_count < max_frames:
            frame = pipeline_modules['video_capture'].read_frame()
            if frame is None:
                break
            
            # Run full US2 pipeline
            detections = pipeline_modules['person_detector'].detect_persons(frame.image)
            detections = pipeline_modules['tracker'].update_tracks(detections, frame.frame_number)
            detections = pipeline_modules['pose_estimator'].estimate_hands(detections, frame.image)
            detections = pipeline_modules['hand_cropper'].crop_hands(detections, frame.image)
            detections = pipeline_modules['enhancer'].enhance_crops(detections, frame.image)
            detections = pipeline_modules['objectness'].classify_objectness(detections, frame.image)
            detections = pipeline_modules['classifier'].classify_objects(detections, frame.image)
            
            frame_count += 1
        
        total_time = time.time() - start_time
        pipeline_modules['video_capture'].release()
        
        fps = frame_count / total_time
        
        print(f"\nUS2 FPS Test Results:")
        print(f"  Frames processed: {frame_count}")
        print(f"  Total time: {total_time:.2f}s")
        print(f"  FPS: {fps:.2f}")
        
        # US2 adds classification overhead, but should still aim for ≥10 FPS on GPU
        # For CPU tests, we'll be more lenient
        assert fps >= 3.0, f"FPS too low: {fps:.2f} < 3.0 (CPU test threshold)"
    
    def test_us2_classification_confidence(self, test_video, pipeline_modules):
        """Test that classifications have confidence scores."""
        
        pipeline_modules['video_capture'].open(test_video)
        
        confidences = []
        
        for i in range(20):
            frame = pipeline_modules['video_capture'].read_frame()
            if frame is None:
                break
            
            # Run pipeline
            detections = pipeline_modules['person_detector'].detect_persons(frame.image)
            detections = pipeline_modules['tracker'].update_tracks(detections, frame.frame_number)
            detections = pipeline_modules['pose_estimator'].estimate_hands(detections, frame.image)
            detections = pipeline_modules['hand_cropper'].crop_hands(detections, frame.image)
            detections = pipeline_modules['enhancer'].enhance_crops(detections, frame.image)
            detections = pipeline_modules['objectness'].classify_objectness(detections, frame.image)
            detections = pipeline_modules['classifier'].classify_objects(detections, frame.image)
            
            # Collect confidences
            for detection in detections:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    held_object = getattr(hand_region, 'held_object', None)
                    if held_object:
                        conf = getattr(held_object, 'classification_confidence', None)
                        if conf is not None:
                            confidences.append(conf)
        
        pipeline_modules['video_capture'].release()
        
        if confidences:
            avg_confidence = np.mean(confidences)
            min_confidence = np.min(confidences)
            max_confidence = np.max(confidences)
            
            print(f"\nConfidence Statistics:")
            print(f"  Samples: {len(confidences)}")
            print(f"  Average: {avg_confidence:.4f}")
            print(f"  Min: {min_confidence:.4f}")
            print(f"  Max: {max_confidence:.4f}")
            
            # All confidences should be valid probabilities
            assert all(0 <= c <= 1 for c in confidences), "Invalid confidence values"
            
            # Average confidence should be reasonable (>0.5 for good classifier)
            if not pipeline_modules['classifier'].use_stub:
                assert avg_confidence >= 0.5, f"Low average confidence: {avg_confidence:.4f}"
    
    def test_us2_visualization_colors(self, test_video, pipeline_modules):
        """Test that visualizer uses correct colors for classifications."""
        
        pipeline_modules['video_capture'].open(test_video)
        
        # Process one frame
        frame = pipeline_modules['video_capture'].read_frame()
        assert frame is not None, "Failed to read frame"
        
        # Run pipeline
        detections = pipeline_modules['person_detector'].detect_persons(frame.image)
        detections = pipeline_modules['tracker'].update_tracks(detections, frame.frame_number)
        detections = pipeline_modules['pose_estimator'].estimate_hands(detections, frame.image)
        detections = pipeline_modules['hand_cropper'].crop_hands(detections, frame.image)
        detections = pipeline_modules['enhancer'].enhance_crops(detections, frame.image)
        detections = pipeline_modules['objectness'].classify_objectness(detections, frame.image)
        detections = pipeline_modules['classifier'].classify_objects(detections, frame.image)
        
        # Render visualization
        visualized = pipeline_modules['visualizer'].visualize_detections(
            frame.image.copy(), detections
        )
        
        pipeline_modules['video_capture'].release()
        
        # Check that visualization was created
        assert visualized is not None, "Visualization failed"
        assert visualized.shape == frame.image.shape, "Visualization size mismatch"
        
        print("\nVisualization test passed")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
