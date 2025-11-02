"""Data models and entities for the detection system."""

# Hand analysis module (Feature 002)
from .hand_analysis_result import HandAnalysisResult, validate_result, format_result
from .hand_analyzer import (
    HandAnalyzer,
    HandAnalysisConfig,
    SkinToneBaseline,
    EmptyHandBaseline
)

__all__ = [
    'HandAnalysisResult',
    'validate_result',
    'format_result',
    'HandAnalyzer',
    'HandAnalysisConfig',
    'SkinToneBaseline',
    'EmptyHandBaseline',
]
