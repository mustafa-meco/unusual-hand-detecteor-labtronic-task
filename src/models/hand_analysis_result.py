"""
Hand Analysis Result Data Structure

This module defines the output structure for hand region object detection analysis.
Part of Feature 002: Hand Region Object Detection (Classical Computer Vision)
"""

from collections import namedtuple
from typing import Dict, Optional
import numpy as np


# Named tuple for hand analysis results
HandAnalysisResult = namedtuple('HandAnalysisResult', [
    'is_holding_object',  # bool: True if object detected, False otherwise
    'confidence',         # float: Combined confidence score in [0.0, 1.0]
    'metrics',            # Dict[str, float]: Interpretable metrics
    'debug_image'         # Optional[np.ndarray]: 4-quadrant visualization (BGR)
])


def validate_result(result: HandAnalysisResult) -> bool:
    """
    Validate HandAnalysisResult structure and constraints.
    
    Args:
        result: HandAnalysisResult instance to validate
        
    Returns:
        True if valid
        
    Raises:
        ValueError: If validation fails with descriptive message
    """
    # Check type
    if not isinstance(result, HandAnalysisResult):
        raise ValueError(f"Expected HandAnalysisResult, got {type(result)}")
    
    # Validate is_holding_object
    if not isinstance(result.is_holding_object, bool):
        raise ValueError(f"is_holding_object must be bool, got {type(result.is_holding_object)}")
    
    # Validate confidence range
    if not isinstance(result.confidence, (int, float)):
        raise ValueError(f"confidence must be numeric, got {type(result.confidence)}")
    if not (0.0 <= result.confidence <= 1.0):
        raise ValueError(f"confidence must be in [0.0, 1.0], got {result.confidence}")
    
    # Validate metrics dictionary
    if not isinstance(result.metrics, dict):
        raise ValueError(f"metrics must be dict, got {type(result.metrics)}")
    
    # Check required metric keys (updated to match implementation)
    required_keys = {'histogram_diff', 'contour_complexity', 'moment_deviation'}
    missing_keys = required_keys - set(result.metrics.keys())
    if missing_keys:
        raise ValueError(f"Missing required metrics: {missing_keys}")
    
    # Validate metric values
    for key in required_keys:
        value = result.metrics[key]
        if not isinstance(value, (int, float)):
            raise ValueError(f"Metric '{key}' must be numeric, got {type(value)}")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"Metric '{key}' must be in [0.0, 1.0], got {value}")
    
    # Validate debug_image if present
    if result.debug_image is not None:
        if not isinstance(result.debug_image, np.ndarray):
            raise ValueError(f"debug_image must be np.ndarray or None, got {type(result.debug_image)}")
        if result.debug_image.ndim != 3 or result.debug_image.shape[2] != 3:
            raise ValueError(f"debug_image must be BGR (H, W, 3), got shape {result.debug_image.shape}")
    
    return True


def format_result(result: HandAnalysisResult) -> str:
    """
    Format HandAnalysisResult as human-readable string.
    
    Args:
        result: HandAnalysisResult instance
        
    Returns:
        Formatted string representation
    """
    holding_str = "OBJECT DETECTED" if result.is_holding_object else "EMPTY HAND"
    
    output = [
        f"Hand Analysis Result: {holding_str}",
        f"  Confidence: {result.confidence:.3f}",
        f"  Metrics:",
        f"    - Histogram Diff:      {result.metrics.get('hist_diff', 0):.3f}",
        f"    - Contour Complexity:  {result.metrics.get('contour_complexity', 0):.3f}",
        f"    - Moment Deviation:    {result.metrics.get('moment_deviation', 0):.3f}",
    ]
    
    # Add optional metrics
    if 'blur_score' in result.metrics:
        output.append(f"    - Blur Score:          {result.metrics['blur_score']:.3f}")
    if 'resolution' in result.metrics:
        output.append(f"    - Resolution:          {result.metrics['resolution']}px")
    
    if result.debug_image is not None:
        output.append(f"  Debug Image: {result.debug_image.shape}")
    
    return '\n'.join(output)


# Add __str__ method to HandAnalysisResult
HandAnalysisResult.__str__ = lambda self: format_result(self)
HandAnalysisResult.__repr__ = lambda self: (
    f"HandAnalysisResult(is_holding={self.is_holding_object}, "
    f"confidence={self.confidence:.3f}, "
    f"metrics={len(self.metrics)} keys)"
)
