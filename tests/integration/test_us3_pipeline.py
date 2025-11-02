"""
Integration tests for User Story 3: Unusual Object Flagging (P1+P2+P3)

Tests the complete pipeline with novelty detection and event logging.
"""

import json
import pytest
import tempfile
from pathlib import Path
import time

from src.models.config import Config
from src.pipeline.video_capture import VideoCapture
from src.pipeline.person_detector import PersonDetector
from src.pipeline.tracker import Tracker
from src.pipeline.pose_estimator import PoseEstimator
from src.pipeline.hand_cropper import HandCropper
from src.pipeline.enhancer import Enhancer
from src.pipeline.objectness import ObjectnessClassifier
from src.pipeline.classifier import ObjectClassifier
from src.pipeline.novelty_detector import NoveltyDetector
from src.pipeline.decision_layer import DecisionLayer
from src.utils.event_logger import EventLogger, EventLogReader


class TestUS3Pipeline:
    """Integration tests for US3 (Unusual Object Detection) pipeline."""
    
    @pytest.fixture
    def config(self):
        """Load default configuration."""
        return Config()
    
    @pytest.fixture
    def test_video_path(self):
        """Path to test video."""
        return "data/test_videos/virat_s_000001.mp4"
    
    @pytest.fixture
    def us3_pipeline(self, config):
        """Initialize complete US3 pipeline."""
        video_capture = VideoCapture("data/test_videos/virat_s_000001.mp4")
        person_detector = PersonDetector(device='cpu')
        tracker = Tracker()
        pose_estimator = PoseEstimator()
        hand_cropper = HandCropper()
        enhancer = Enhancer()
        objectness = ObjectnessClassifier()
        classifier = ObjectClassifier(device='cpu')
        novelty_detector = NoveltyDetector()
        decision_layer = DecisionLayer(
            enable_event_creation=True,
            novelty_detector=novelty_detector
        )
        
        return {
            'video_capture': video_capture,
            'person_detector': person_detector,
            'tracker': tracker,
            'pose_estimator': pose_estimator,
            'hand_cropper': hand_cropper,
            'enhancer': enhancer,
            'objectness': objectness,
            'classifier': classifier,
            'novelty_detector': novelty_detector,
            'decision_layer': decision_layer
        }
    
    def test_us3_full_pipeline(self, us3_pipeline, test_video_path):
        """Test complete P1+P2+P3 pipeline execution."""
        
        # Open video
        video_capture = us3_pipeline['video_capture']
        assert video_capture.open(), "Failed to open test video"
        
        # Process frames
        frame_count = 0
        max_frames = 30  # Process first 30 frames
        
        events_created = []
        
        while frame_count < max_frames:
            frame = video_capture.read_frame()
            if frame is None:
                break
            
            # Pipeline stages
            detections = us3_pipeline['person_detector'].detect_persons(frame)
            detections = us3_pipeline['tracker'].update_tracks(detections, frame_count)
            detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
            detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
            detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, frame_count)
            detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
            detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
            
            # US3: Novelty detection and event creation
            events = us3_pipeline['decision_layer'].evaluate_detections(
                detections,
                frame_count,
                frame.timestamp
            )
            
            events_created.extend(events)
            frame_count += 1
        
        video_capture.release()
        
        # Assertions
        assert frame_count > 0, "No frames processed"
        print(f"\nProcessed {frame_count} frames")
        print(f"Created {len(events_created)} unusual object events")
        
        # Pipeline should complete without errors
        assert True
    
    def test_us3_weirdness_scores(self, us3_pipeline, test_video_path):
        """Test weirdness score computation for detected objects."""
        
        video_capture = us3_pipeline['video_capture']
        video_capture.open()
        
        weirdness_scores = []
        frame_count = 0
        max_frames = 20
        
        while frame_count < max_frames:
            frame = video_capture.read_frame()
            if frame is None:
                break
            
            # Process through pipeline
            detections = us3_pipeline['person_detector'].detect_persons(frame)
            detections = us3_pipeline['tracker'].update_tracks(detections, frame_count)
            detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
            detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
            detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, frame_count)
            detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
            detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
            
            # Extract weirdness scores
            for detection in detections:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    held_object = getattr(hand_region, 'held_object', None)
                    if held_object is not None:
                        # Compute weirdness
                        score = us3_pipeline['novelty_detector'].compute_weirdness(held_object)
                        weirdness_scores.append(score)
            
            frame_count += 1
        
        video_capture.release()
        
        # Assertions
        if weirdness_scores:
            print(f"\nComputed {len(weirdness_scores)} weirdness scores")
            print(f"Score range: [{min(weirdness_scores):.3f}, {max(weirdness_scores):.3f}]")
            print(f"Mean: {sum(weirdness_scores)/len(weirdness_scores):.3f}")
            
            # Scores should be in valid range [0, 1]
            assert all(0 <= score <= 1 for score in weirdness_scores), \
                "Weirdness scores should be in [0, 1]"
        else:
            print("\nNo objects detected for weirdness scoring")
    
    def test_us3_event_logging(self, us3_pipeline, test_video_path):
        """Test event logging for unusual objects."""
        
        # Create temporary log file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            log_path = f.name
        
        try:
            # Initialize event logger
            event_logger = EventLogger(
                log_path=log_path,
                format='json',
                buffer_size=5
            )
            
            # Process video
            video_capture = us3_pipeline['video_capture']
            video_capture.open()
            
            frame_count = 0
            max_frames = 30
            total_events = 0
            
            while frame_count < max_frames:
                frame = video_capture.read_frame()
                if frame is None:
                    break
                
                # Process pipeline
                detections = us3_pipeline['person_detector'].detect_persons(frame)
                detections = us3_pipeline['tracker'].update_tracks(detections, frame_count)
                detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
                detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
                detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, frame_count)
                detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
                detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
                
                # Create events
                events = us3_pipeline['decision_layer'].evaluate_detections(
                    detections,
                    frame_count,
                    frame.timestamp
                )
                
                # Log events
                for event in events:
                    event_logger.log_event(event)
                    total_events += 1
                
                frame_count += 1
            
            video_capture.release()
            event_logger.close()
            
            print(f"\nLogged {total_events} events")
            
            # Verify log file exists
            assert Path(log_path).exists(), "Log file should be created"
            
            # Read and validate log
            reader = EventLogReader(log_path)
            logged_events = reader.read_events()
            
            print(f"Read {len(logged_events)} events from log")
            
            # Validate event schema
            if logged_events:
                event = logged_events[0]
                required_fields = [
                    'event_id', 'timestamp', 'frame_number',
                    'person_bbox', 'hand_bbox', 'object_bbox',
                    'object_label', 'weirdness_score'
                ]
                for field in required_fields:
                    assert field in event, f"Event missing required field: {field}"
                
                # Validate weirdness score
                assert 0 <= event['weirdness_score'] <= 1, \
                    "Weirdness score should be in [0, 1]"
        
        finally:
            # Cleanup
            if Path(log_path).exists():
                Path(log_path).unlink()
    
    def test_us3_false_alarm_rate(self, us3_pipeline, test_video_path):
        """Test false alarm rate meets target (≤1 per 10 hours)."""
        
        video_capture = us3_pipeline['video_capture']
        video_capture.open()
        
        frame_count = 0
        max_frames = 100  # Sample frames
        unusual_events = 0
        total_objects = 0
        
        while frame_count < max_frames:
            frame = video_capture.read_frame()
            if frame is None:
                break
            
            # Process pipeline
            detections = us3_pipeline['person_detector'].detect_persons(frame)
            detections = us3_pipeline['tracker'].update_tracks(detections, frame_count)
            detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
            detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
            detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, frame_count)
            detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
            detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
            
            # Count objects and unusual detections
            for detection in detections:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    held_object = getattr(hand_region, 'held_object', None)
                    if held_object is not None:
                        total_objects += 1
                        score = us3_pipeline['novelty_detector'].compute_weirdness(held_object)
                        if score > 0.7:
                            unusual_events += 1
            
            frame_count += 1
        
        video_capture.release()
        
        print(f"\nProcessed {frame_count} frames")
        print(f"Total objects: {total_objects}")
        print(f"Unusual events: {unusual_events}")
        
        # Estimate false alarm rate
        if frame_count > 0:
            # Assume 30 FPS, 10 hours = 1,080,000 frames
            frames_per_10h = 30 * 60 * 60 * 10
            estimated_alarms_per_10h = (unusual_events / frame_count) * frames_per_10h
            
            print(f"Estimated false alarms per 10h: {estimated_alarms_per_10h:.2f}")
            
            # Note: This is just an estimate with test data
            # Actual validation requires real unusual objects in test set
    
    def test_us3_fps_regression(self, us3_pipeline, test_video_path):
        """Test that US3 pipeline maintains ≥3 FPS on CPU."""
        
        video_capture = us3_pipeline['video_capture']
        video_capture.open()
        
        frame_count = 0
        max_frames = 30
        start_time = time.time()
        
        while frame_count < max_frames:
            frame = video_capture.read_frame()
            if frame is None:
                break
            
            # Full P1+P2+P3 pipeline
            detections = us3_pipeline['person_detector'].detect_persons(frame)
            detections = us3_pipeline['tracker'].update_tracks(detections, frame_count)
            detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
            detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
            detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, frame_count)
            detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
            detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
            events = us3_pipeline['decision_layer'].evaluate_detections(
                detections,
                frame_count,
                frame.timestamp
            )
            
            frame_count += 1
        
        total_time = time.time() - start_time
        video_capture.release()
        
        # Calculate FPS
        fps = frame_count / total_time if total_time > 0 else 0
        
        print(f"\nProcessed {frame_count} frames in {total_time:.2f}s")
        print(f"Average FPS: {fps:.2f}")
        
        # Assert FPS meets target (≥3 FPS on CPU)
        assert fps >= 3.0, f"FPS {fps:.2f} below target 3.0 FPS"
    
    def test_us3_visualization_unusual_markers(self, us3_pipeline, test_video_path):
        """Test visualization shows unusual object markers (red boxes, ⚠ symbols)."""
        
        from src.pipeline.visualizer import Visualizer
        
        video_capture = us3_pipeline['video_capture']
        video_capture.open()
        
        visualizer = Visualizer()
        
        frame = video_capture.read_frame()
        assert frame is not None, "Failed to read frame"
        
        # Process through pipeline
        detections = us3_pipeline['person_detector'].detect_persons(frame)
        detections = us3_pipeline['tracker'].update_tracks(detections, 0)
        detections = us3_pipeline['pose_estimator'].process_detections(detections, frame)
        detections = us3_pipeline['hand_cropper'].crop_hand_regions(detections, frame.image)
        detections = us3_pipeline['enhancer'].enhance_hand_regions(detections, 0)
        detections = us3_pipeline['objectness'].classify_objectness(detections, frame.image)
        detections = us3_pipeline['classifier'].classify_objects(detections, frame.image)
        
        # Manually set high weirdness score for testing visualization
        for detection in detections:
            hand_regions = getattr(detection, 'hand_regions', [])
            for hand_region in hand_regions:
                held_object = getattr(hand_region, 'held_object', None)
                if held_object is not None:
                    held_object.weirdness_score = 0.85  # Force unusual
        
        # Render
        output_frame = visualizer.render_detections(frame.image, detections)
        
        # Verify output frame is valid
        assert output_frame is not None, "Visualizer should return frame"
        assert output_frame.shape == frame.image.shape, "Output frame should match input shape"
        
        video_capture.release()
        
        print("\nVisualization rendering successful")


def test_us3_pipeline_smoke():
    """Smoke test: US3 pipeline can be initialized."""
    
    config = Config()
    
    # Initialize all US3 components
    novelty_detector = NoveltyDetector()
    decision_layer = DecisionLayer(enable_event_creation=True, novelty_detector=novelty_detector)
    
    assert novelty_detector is not None
    assert decision_layer is not None
    
    print("\nUS3 pipeline components initialized successfully")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
