"""
Export utilities for detection events.

Implements JSON and CSV export per contracts/data-formats.md.
Provides atomic writes, schema validation, and proper formatting.
"""

import json
import csv
import tempfile
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from src.models.entities import DetectionEvent


def export_json(events: List[DetectionEvent], 
                output_path: str,
                metadata: Optional[Dict] = None) -> None:
    """
    Export detection events to JSON file per contracts/data-formats.md.
    
    Args:
        events: List of DetectionEvent objects
        output_path: File path for JSON output
        metadata: Session metadata (camera_id, timestamps, version)
        
    Output:
        JSON file matching schema specification v1.0.0
        
    Guarantees:
        - Valid JSON structure (parseable by json.load)
        - Schema version "1.0.0" included
        - Events sorted by timestamp
        - File atomically written (temp file + rename)
        
    Raises:
        ValueError: If events list is empty or metadata incomplete
        IOError: If file write fails
    """
    if not events:
        raise ValueError("Events list cannot be empty")
    
    # Sort events by timestamp
    sorted_events = sorted(events, key=lambda e: e.timestamp)
    
    # Build metadata
    if metadata is None:
        metadata = {}
    
    # Use first/last event timestamps if not provided
    if 'session_start' not in metadata:
        metadata['session_start'] = sorted_events[0].timestamp
    if 'session_end' not in metadata:
        metadata['session_end'] = sorted_events[-1].timestamp
    if 'total_events' not in metadata:
        metadata['total_events'] = len(sorted_events)
    
    # Set defaults for required fields
    metadata.setdefault('camera_id', 'camera_001')
    metadata.setdefault('software_version', '0.1.0')
    
    # Build JSON structure per schema
    output_data = {
        "schema_version": "1.0.0",
        "metadata": metadata,
        "events": []
    }
    
    # Convert events to JSON structure
    for event in sorted_events:
        # Validate DetectionEvent schema
        if not hasattr(event, 'event_id'):
            raise ValueError("DetectionEvent missing required field: event_id")
        if not hasattr(event, 'timestamp'):
            raise ValueError("DetectionEvent missing required field: timestamp")
        if not hasattr(event, 'person_bbox'):
            raise ValueError("DetectionEvent missing required field: person_bbox")
        if not hasattr(event, 'object_bbox'):
            raise ValueError("DetectionEvent missing required field: object_bbox")
        
        # Build event object
        event_obj = {
            "event_id": event.event_id,
            "timestamp": event.timestamp,
            "camera_id": metadata['camera_id'],
            "frame_number": event.frame_number,
            "person": {
                "bbox": {
                    "x": int(event.person_bbox[0]),
                    "y": int(event.person_bbox[1]),
                    "width": int(event.person_bbox[2]),
                    "height": int(event.person_bbox[3])
                },
                "confidence": round(float(event.person_confidence), 2),
                "track_id": int(event.track_id) if event.track_id is not None else None
            },
            "object": {
                "bbox": {
                    "x": int(event.object_bbox[0]),
                    "y": int(event.object_bbox[1]),
                    "width": int(event.object_bbox[2]),
                    "height": int(event.object_bbox[3])
                },
                "classification": event.object_label,
                "confidence": round(float(event.object_confidence), 2),
                "weirdness_score": round(float(event.weirdness_score), 2)
            }
        }
        
        output_data["events"].append(event_obj)
    
    # Atomic write: write to temp file, then rename
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(
        mode='w',
        dir=output_dir,
        delete=False,
        suffix='.json'
    ) as temp_file:
        temp_path = temp_file.name
        json.dump(output_data, temp_file, indent=2)
    
    # Rename temp file to final path
    Path(temp_path).rename(output_path)


def export_csv(events: List[DetectionEvent], 
               output_path: str,
               include_metadata: bool = True) -> None:
    """
    Export detection events to CSV file per contracts/data-formats.md.
    
    Args:
        events: List of DetectionEvent objects
        output_path: File path for CSV output
        include_metadata: Include metadata comment lines (default: True)
        
    Output:
        CSV file with 17 columns matching specification
        
    Guarantees:
        - Header row included
        - All rows have exactly 17 columns
        - Float precision: 2 decimal places
        - track_id empty string if None
        - File atomically written (temp file + rename)
        
    Raises:
        ValueError: If events list is empty
        IOError: If file write fails
    """
    if not events:
        raise ValueError("Events list cannot be empty")
    
    # Sort events by timestamp
    sorted_events = sorted(events, key=lambda e: e.timestamp)
    
    # CSV column names per schema (17 columns)
    fieldnames = [
        'event_id', 'timestamp', 'camera_id', 'frame_number',
        'person_bbox_x', 'person_bbox_y', 'person_bbox_width', 'person_bbox_height',
        'person_confidence', 'track_id',
        'object_bbox_x', 'object_bbox_y', 'object_bbox_width', 'object_bbox_height',
        'object_classification', 'object_confidence', 'weirdness_score'
    ]
    
    # Atomic write: write to temp file, then rename
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with tempfile.NamedTemporaryFile(
        mode='w',
        dir=output_dir,
        delete=False,
        suffix='.csv',
        newline=''
    ) as temp_file:
        temp_path = temp_file.name
        
        # Write metadata comment lines (optional)
        if include_metadata:
            temp_file.write(f"# schema_version: 1.0.0\n")
            temp_file.write(f"# camera_id: camera_001\n")
            temp_file.write(f"# session_start: {sorted_events[0].timestamp}\n")
            temp_file.write(f"# session_end: {sorted_events[-1].timestamp}\n")
            temp_file.write(f"# software_version: 0.1.0\n")
        
        # Write CSV data
        writer = csv.DictWriter(temp_file, fieldnames=fieldnames)
        writer.writeheader()
        
        # Write event rows
        for event in sorted_events:
            # Flatten DetectionEvent to 17 columns
            row = {
                'event_id': event.event_id,
                'timestamp': event.timestamp,
                'camera_id': 'camera_001',  # Default camera ID
                'frame_number': event.frame_number,
                'person_bbox_x': int(event.person_bbox[0]),
                'person_bbox_y': int(event.person_bbox[1]),
                'person_bbox_width': int(event.person_bbox[2]),
                'person_bbox_height': int(event.person_bbox[3]),
                'person_confidence': f"{event.person_confidence:.2f}",
                'track_id': str(int(event.track_id)) if event.track_id is not None else '',
                'object_bbox_x': int(event.object_bbox[0]),
                'object_bbox_y': int(event.object_bbox[1]),
                'object_bbox_width': int(event.object_bbox[2]),
                'object_bbox_height': int(event.object_bbox[3]),
                'object_classification': event.object_label,
                'object_confidence': f"{event.object_confidence:.2f}",
                'weirdness_score': f"{event.weirdness_score:.2f}"
            }
            
            writer.writerow(row)
    
    # Rename temp file to final path
    Path(temp_path).rename(output_path)


def get_export_stats(file_path: str) -> Dict:
    """
    Get statistics about an exported file.
    
    Args:
        file_path: Path to exported JSON or CSV file
        
    Returns:
        Dict with file_size_bytes, event_count, format
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    stats = {
        'file_size_bytes': file_path.stat().st_size,
        'file_size_mb': file_path.stat().st_size / (1024 * 1024),
        'format': file_path.suffix[1:].upper()  # .json -> JSON
    }
    
    # Count events
    if file_path.suffix == '.json':
        with open(file_path, 'r') as f:
            data = json.load(f)
            stats['event_count'] = len(data.get('events', []))
    elif file_path.suffix == '.csv':
        with open(file_path, 'r') as f:
            # Count non-comment, non-header rows
            lines = [line for line in f if not line.startswith('#')]
            stats['event_count'] = len(lines) - 1  # Subtract header row
    else:
        stats['event_count'] = 0
    
    return stats
