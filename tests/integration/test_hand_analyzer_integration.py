"""Integration tests for HandAnalyzer in main pipeline.

Tests T-INT-008: Unit test - import & initialization
"""

import pytest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.hand_analyzer import HandAnalyzer
from src.models.hand_analysis_result import HandAnalysisResult


def test_hand_analyzer_import():
    """Test HandAnalyzer can be imported."""
    analyzer = HandAnalyzer()
    assert analyzer is not None
    print("✅ HandAnalyzer import successful")


def test_hand_analyzer_initialization():
    """Test HandAnalyzer initializes correctly."""
    analyzer = HandAnalyzer(
        config_path='configs/hand_analysis.yaml',
        debug=False
    )
    assert analyzer.config is not None
    assert analyzer.skin_baseline is not None
    print("✅ HandAnalyzer initialization successful")


def test_hand_analyzer_analyze_basic():
    """Test HandAnalyzer.analyze() returns HandAnalysisResult."""
    analyzer = HandAnalyzer()
    
    # Create test frame and bbox
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bbox = (100, 100, 50, 50)
    
    result = analyzer.analyze(frame, bbox)
    
    assert isinstance(result, HandAnalysisResult)
    assert isinstance(result.is_holding_object, bool)
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.metrics, dict)
    print("✅ HandAnalyzer.analyze() works correctly")


def test_hand_analyzer_with_config_path():
    """Test HandAnalyzer loads configuration from file."""
    config_path = 'configs/hand_analysis.yaml'
    
    # Check config file exists
    assert Path(config_path).exists(), f"Config file not found: {config_path}"
    
    # Initialize with config
    analyzer = HandAnalyzer(config_path=config_path)
    
    # Verify config is loaded (analyzer.config is a HandAnalysisConfig object)
    assert analyzer.config is not None
    # Check it has the .config dict attribute
    assert hasattr(analyzer.config, 'config')
    assert isinstance(analyzer.config.config, dict)
    assert 'hand_analysis' in analyzer.config.config
    
    print("✅ HandAnalyzer loads configuration correctly")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
