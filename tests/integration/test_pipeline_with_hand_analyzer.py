"""Integration test: Full pipeline with HandAnalyzer.

Tests T-INT-009: Integration test - full pipeline
"""

import pytest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.cli.detect import DetectionPipeline
from src.models.entities import Frame


@pytest.mark.integration
def test_pipeline_initializes_with_hand_analyzer():
    """Test pipeline initializes HandAnalyzer correctly."""
    
    # Initialize pipeline
    pipeline = DetectionPipeline(
        config_path='configs/default.yaml',
        enable_logging=False
    )
    
    # Verify HandAnalyzer is initialized
    assert hasattr(pipeline, 'hand_analyzer')
    assert pipeline.hand_analyzer is not None
    
    # Verify it's the correct type
    from src.models.hand_analyzer import HandAnalyzer
    assert isinstance(pipeline.hand_analyzer, HandAnalyzer)
    
    pipeline.cleanup()
    print("✅ Pipeline initializes HandAnalyzer correctly")


@pytest.mark.integration
def test_pipeline_has_analyze_hand_objects_method():
    """Test pipeline has the new analyze_hand_objects method."""
    
    pipeline = DetectionPipeline(
        config_path='configs/default.yaml',
        enable_logging=False
    )
    
    # Verify method exists
    assert hasattr(pipeline, 'analyze_hand_objects')
    assert callable(pipeline.analyze_hand_objects)
    
    pipeline.cleanup()
    print("✅ Pipeline has analyze_hand_objects method")


@pytest.mark.integration
def test_hand_analysis_in_process_frame():
    """Test hand analysis is called during frame processing."""
    
    from datetime import datetime
    
    pipeline = DetectionPipeline(
        config_path='configs/default.yaml',
        enable_logging=False
    )
    
    # Create test frame with proper signature
    test_frame = Frame(
        frame_number=1,
        timestamp=datetime.now(),
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        source_id="test",
        resolution=(640, 480)
    )
    
    # Process frame (may not detect anything, but should not crash)
    output = pipeline.process_frame(test_frame, frame_number=1)
    
    assert output is not None
    assert output.shape == (480, 640, 3)
    
    pipeline.cleanup()
    print("✅ Frame processing works with HandAnalyzer")


@pytest.mark.integration
@pytest.mark.slow
def test_pipeline_with_hand_analyzer_on_video():
    """Test full pipeline with HandAnalyzer on real video."""
    
    # Look for test video
    test_videos = ['uid_vid_00015.mp4', 'uid_vid_00010.mp4', 'uid_vid_00003.mp4']
    test_video = None
    
    for video in test_videos:
        if Path(video).exists():
            test_video = video
            break
    
    if not test_video:
        pytest.skip(f"No test video found: {test_videos}")
    
    # Initialize pipeline
    pipeline = DetectionPipeline(
        config_path='configs/default.yaml',
        enable_logging=False
    )
    
    # Process limited frames
    try:
        pipeline.run(
            input_source=test_video,
            output_path=None,
            show_output=False,
            max_frames=10
        )
        
        # Check pipeline processed frames
        assert pipeline.frame_count > 0
        assert pipeline.frame_count <= 10
        
        print(f"✅ Pipeline processed {pipeline.frame_count} frames successfully")
        
    finally:
        pipeline.cleanup()


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
