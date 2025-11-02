"""Command-line interface for the unusual object detection system.

Provides CLI commands for running detection pipelines, training models,
and managing the system configuration.
"""

from .detect import DetectionPipeline, main

__all__ = [
    'DetectionPipeline',
    'main'
]
