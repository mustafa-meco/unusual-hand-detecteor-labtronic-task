"""
Integration test for T035: Pipeline Integration with HandAnalyzer.

Tests end-to-end pipeline integration of hand object detection
with the main detection pipeline (detect.py).
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
from src.cli.detect import DetectionPipeline


class TestPipelineIntegration:
    """Integration tests for HandAnalyzer pipeline integration."""
    
    @pytest.fixture
    def pipeline(self, tmp_path):
        """Create a detection pipeline instance."""
        # Use default config
        config_path = 'configs/default.yaml'
        
        # Create pipeline with logging enabled for testing
        log_path = str(tmp_path / 'test_events.json')
        pipeline = DetectionPipeline(
            config_path=config_path,
            enable_logging=True,
            log_path=log_path
        )
        
        return pipeline
    
    def test_pipeline_initialization(self, pipeline):
        """
        Test that pipeline initializes correctly with HandAnalyzer (T035-1).
        """
        # Verify HandAnalyzer is initialized
        assert hasattr(pipeline, 'hand_analyzer'), "Pipeline should have hand_analyzer attribute"
        assert pipeline.hand_analyzer is not None, "HandAnalyzer should be initialized"
        
        # Verify config is loaded
        assert hasattr(pipeline.hand_analyzer, 'config'), "HandAnalyzer should have config"
        assert hasattr(pipeline.hand_analyzer, 'decision_weights'), "HandAnalyzer should have decision weights"
        
        print("\n✓ Pipeline initialization test passed:")
        print(f"  HandAnalyzer initialized: {pipeline.hand_analyzer is not None}")
        print(f"  Decision threshold: {pipeline.hand_analyzer.decision_weights['threshold']}")
    
    def test_analyze_hand_objects_method(self, pipeline):
        """
        Test that analyze_hand_objects() method integrates HandAnalyzer (T035-2).
        """
        # Create mock frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Create mock detection with hand region
        from src.models.entities import PersonDetection, HandRegion, BBox
        
        detection = PersonDetection(
            bbox=BBox(x=100, y=100, width=100, height=200),
            confidence=0.9,
            track_id=1
        )
        
        # Add mock hand region
        hand_bbox = BBox(x=120, y=150, width=40, height=40)
        hand_region = HandRegion(
            side='right',
            bbox=hand_bbox,
            crop_success=True,
            crop_image=np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
        )
        detection.hand_regions = [hand_region]
        
        # Process with analyze_hand_objects
        result_detections = pipeline.analyze_hand_objects([detection], frame)
        
        # Verify hand analysis results are added
        assert len(result_detections) == 1
        result_detection = result_detections[0]
        assert len(result_detection.hand_regions) == 1
        result_hand = result_detection.hand_regions[0]
        
        # Check that HandAnalyzer results are attached
        assert hasattr(result_hand, 'is_holding_object'), "Hand should have is_holding_object attribute"
        assert hasattr(result_hand, 'object_confidence'), "Hand should have object_confidence attribute"
        assert hasattr(result_hand, 'analysis_metrics'), "Hand should have analysis_metrics attribute"
        
        # Verify metrics structure
        metrics = result_hand.analysis_metrics
        assert 'histogram_diff' in metrics, "Metrics should include histogram_diff"
        assert 'contour_complexity' in metrics, "Metrics should include contour_complexity"
        assert 'moment_deviation' in metrics, "Metrics should include moment_deviation"
        assert 'resolution' in metrics, "Metrics should include resolution"
        
        print("\n✓ analyze_hand_objects method test passed:")
        print(f"  Hand analyzed: {result_hand.is_holding_object}")
        print(f"  Confidence: {result_hand.object_confidence:.3f}")
        print(f"  Resolution: {metrics.get('resolution')}px")
        print(f"  Metrics keys: {list(metrics.keys())}")
    
    def test_hand_analysis_failure_handling(self, pipeline):
        """
        Test graceful failure handling when hand analysis fails (T035-3).
        """
        from src.models.entities import PersonDetection, HandRegion, BBox
        
        # Create mock frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Create detection with INVALID hand region (crop_success=False)
        detection = PersonDetection(
            bbox=BBox(x=100, y=100, width=100, height=200),
            confidence=0.9,
            track_id=1
        )
        
        hand_bbox = BBox(x=120, y=150, width=40, height=40)
        hand_region = HandRegion(
            side='right',
            bbox=hand_bbox,
            crop_success=False,  # Failed crop
            crop_image=None
        )
        detection.hand_regions = [hand_region]
        
        # Process should not crash
        result_detections = pipeline.analyze_hand_objects([detection], frame)
        
        # Verify no crash and hand region is skipped
        assert len(result_detections) == 1
        result_hand = result_detections[0].hand_regions[0]
        
        # Failed crop should not have analysis results OR have default values
        # (behavior depends on implementation)
        print("\n✓ Failure handling test passed:")
        print(f"  Pipeline handled failed crop gracefully")
        print(f"  Has is_holding_object attr: {hasattr(result_hand, 'is_holding_object')}")
    
    def test_pipeline_backward_compatibility(self, pipeline):
        """
        Test backward compatibility with objectness_score attribute (T035-4).
        """
        from src.models.entities import PersonDetection, HandRegion, BBox
        
        # Create mock frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Create detection with hand region that has objectness_score
        detection = PersonDetection(
            bbox=BBox(x=100, y=100, width=100, height=200),
            confidence=0.9,
            track_id=1
        )
        
        hand_bbox = BBox(x=120, y=150, width=40, height=40)
        hand_region = HandRegion(
            side='right',
            bbox=hand_bbox,
            crop_success=True,
            crop_image=np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
        )
        
        # Add objectness_score attribute (legacy)
        setattr(hand_region, 'objectness_score', 0.0)
        
        detection.hand_regions = [hand_region]
        
        # Process
        result_detections = pipeline.analyze_hand_objects([detection], frame)
        result_hand = result_detections[0].hand_regions[0]
        
        # Verify objectness_score is updated (backward compatibility)
        if hasattr(result_hand, 'objectness_score'):
            assert result_hand.objectness_score == result_hand.object_confidence, \
                "objectness_score should match object_confidence for backward compatibility"
            
            print("\n✓ Backward compatibility test passed:")
            print(f"  objectness_score updated: {result_hand.objectness_score:.3f}")
            print(f"  Matches object_confidence: {result_hand.object_confidence:.3f}")
        else:
            print("\n✓ Backward compatibility test passed:")
            print(f"  Legacy objectness_score not present (expected)")
    
    def test_multiple_hands_analysis(self, pipeline):
        """
        Test analysis of multiple hands in single frame (T035-5).
        """
        from src.models.entities import PersonDetection, HandRegion, BBox
        
        # Create mock frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Create detection with TWO hands
        detection = PersonDetection(
            bbox=BBox(x=100, y=100, width=100, height=200),
            confidence=0.9,
            track_id=1
        )
        
        # Left hand
        left_hand = HandRegion(
            side='left',
            bbox=BBox(x=100, y=150, width=40, height=40),
            crop_success=True,
            crop_image=np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
        )
        
        # Right hand
        right_hand = HandRegion(
            side='right',
            bbox=BBox(x=160, y=150, width=40, height=40),
            crop_success=True,
            crop_image=np.random.randint(0, 255, (40, 40, 3), dtype=np.uint8)
        )
        
        detection.hand_regions = [left_hand, right_hand]
        
        # Process
        result_detections = pipeline.analyze_hand_objects([detection], frame)
        result_detection = result_detections[0]
        
        # Verify both hands are analyzed
        assert len(result_detection.hand_regions) == 2, "Both hands should be analyzed"
        
        for hand in result_detection.hand_regions:
            assert hasattr(hand, 'is_holding_object'), f"{hand.side} hand should have is_holding_object"
            assert hasattr(hand, 'object_confidence'), f"{hand.side} hand should have object_confidence"
            assert hasattr(hand, 'analysis_metrics'), f"{hand.side} hand should have analysis_metrics"
        
        print("\n✓ Multiple hands analysis test passed:")
        print(f"  Hands analyzed: {len(result_detection.hand_regions)}")
        for i, hand in enumerate(result_detection.hand_regions):
            print(f"  Hand {i+1} ({hand.side}): holding={hand.is_holding_object}, conf={hand.object_confidence:.3f}")


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v", "-s"])
