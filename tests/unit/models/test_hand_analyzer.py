"""
Unit tests for HandAnalyzer class.

Tests the core hand analysis functionality including:
- Configuration loading
- Input validation
- Empty hand detection
- Object hand detection
- Edge cases
"""

import pytest
import numpy as np
from src.models import HandAnalyzer, HandAnalysisResult


class TestHandAnalyzer:
    """Test suite for HandAnalyzer class."""
    
    @pytest.fixture
    def analyzer(self):
        """Create a HandAnalyzer instance for testing."""
        return HandAnalyzer(debug=False)
    
    def test_initialization(self, analyzer):
        """Test HandAnalyzer initialization."""
        assert analyzer is not None
        assert analyzer.config is not None
    
    def test_analyze_valid_input(self, analyzer):
        """Test analyze() with valid input."""
        # Create a dummy BGR frame (100x100, blue background)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :, 0] = 255  # Blue channel
        
        # Define a valid bounding box
        bbox = (10, 10, 50, 50)  # x, y, w, h
        
        # Call analyze
        result = analyzer.analyze(frame, bbox)
        
        # Verify result structure
        assert isinstance(result, HandAnalysisResult)
        assert isinstance(result.is_holding_object, bool)
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.metrics, dict)
    
    def test_analyze_invalid_frame_type(self, analyzer):
        """Test analyze() with invalid frame type."""
        bbox = (10, 10, 50, 50)
        
        with pytest.raises(ValueError, match="Frame cannot be None"):
            analyzer.analyze(None, bbox)
    
    def test_analyze_invalid_color_space(self, analyzer):
        """Test analyze() with non-BGR frame."""
        # Create a grayscale frame (2D array)
        frame = np.zeros((100, 100), dtype=np.uint8)
        bbox = (10, 10, 50, 50)
        
        with pytest.raises(ValueError, match="Frame must be BGR"):
            analyzer.analyze(frame, bbox)
    
    def test_analyze_out_of_bounds_bbox(self, analyzer):
        """Test analyze() with out-of-bounds bounding box."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Bounding box extends beyond frame
        bbox = (90, 90, 50, 50)
        
        with pytest.raises(ValueError, match="exceeds frame width"):
            analyzer.analyze(frame, bbox)
    
    def test_analyze_too_small_bbox(self, analyzer):
        """Test analyze() with too small bounding box."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Bounding box smaller than minimum (20px)
        bbox = (10, 10, 15, 15)
        
        with pytest.raises(ValueError, match="Hand region too small"):
            analyzer.analyze(frame, bbox)
    
    def test_analyze_minimum_size(self, analyzer):
        """Test analyze() with minimum acceptable size."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Minimum acceptable size (20x20)
        bbox = (10, 10, 20, 20)
        
        # Should not raise error
        result = analyzer.analyze(frame, bbox)
        assert isinstance(result, HandAnalysisResult)
    
    # TODO: Add tests after T010-T016 implementation:
    # - test_analyze_empty_hand (high confidence, not holding)
    # - test_analyze_object_hand (high confidence, holding)
    # - test_analyze_small_object (medium confidence, holding)
    # - test_metrics_in_range (all metrics in [0,1])
