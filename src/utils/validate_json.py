"""
JSON validation utilities for detection event exports.

Validates JSON files against the schema defined in contracts/data-formats.md.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime


def validate_json_file(file_path: str) -> Tuple[bool, Dict]:
    """
    Validate JSON file against detection event schema.
    
    Validates per contracts/data-formats.md:
    - Schema version present
    - All required fields present
    - Timestamp format ISO 8601 with UTC
    - Bbox coordinates ≥0
    - Confidence/weirdness scores in [0, 1]
    - Events sorted by timestamp
    
    Args:
        file_path: Path to JSON file to validate
        
    Returns:
        Tuple of (is_valid, report)
        - is_valid: True if all validations pass
        - report: Dict with validation results and errors
    """
    report = {
        'file_path': file_path,
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check file exists
    if not Path(file_path).exists():
        report['is_valid'] = False
        report['errors'].append(f"File not found: {file_path}")
        return False, report
    
    # Load JSON file
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        report['is_valid'] = False
        report['errors'].append(f"Invalid JSON: {e}")
        return False, report
    except Exception as e:
        report['is_valid'] = False
        report['errors'].append(f"Failed to read file: {e}")
        return False, report
    
    # Validate root structure
    if not isinstance(data, dict):
        report['is_valid'] = False
        report['errors'].append("Root element must be an object")
        return False, report
    
    # Check required root fields
    required_root_fields = ['schema_version', 'metadata', 'events']
    for field in required_root_fields:
        if field not in data:
            report['is_valid'] = False
            report['errors'].append(f"Missing required root field: {field}")
    
    # Validate schema_version
    if 'schema_version' in data:
        version = data['schema_version']
        if not re.match(r'^\d+\.\d+\.\d+$', version):
            report['is_valid'] = False
            report['errors'].append(f"Invalid schema_version format: {version}")
    
    # Validate metadata
    if 'metadata' in data:
        metadata = data['metadata']
        if not isinstance(metadata, dict):
            report['is_valid'] = False
            report['errors'].append("metadata must be an object")
        else:
            required_metadata = ['camera_id', 'session_start', 'session_end', 'total_events', 'software_version']
            for field in required_metadata:
                if field not in metadata:
                    report['is_valid'] = False
                    report['errors'].append(f"Missing required metadata field: {field}")
            
            # Validate timestamps
            for ts_field in ['session_start', 'session_end']:
                if ts_field in metadata:
                    if not _validate_iso8601_timestamp(metadata[ts_field]):
                        report['is_valid'] = False
                        report['errors'].append(f"Invalid {ts_field} timestamp format: {metadata[ts_field]}")
            
            # Validate total_events
            if 'total_events' in metadata:
                if not isinstance(metadata['total_events'], int) or metadata['total_events'] < 0:
                    report['is_valid'] = False
                    report['errors'].append(f"total_events must be non-negative integer: {metadata['total_events']}")
    
    # Validate events array
    if 'events' not in data:
        return report['is_valid'], report
    
    events = data['events']
    if not isinstance(events, list):
        report['is_valid'] = False
        report['errors'].append("events must be an array")
        return report['is_valid'], report
    
    report['stats']['event_count'] = len(events)
    
    # Validate each event
    prev_timestamp = None
    for idx, event in enumerate(events):
        event_errors = _validate_event(event, idx)
        if event_errors:
            report['is_valid'] = False
            report['errors'].extend(event_errors)
        
        # Check timestamp ordering
        if 'timestamp' in event:
            if prev_timestamp is not None:
                if event['timestamp'] < prev_timestamp:
                    report['warnings'].append(f"Event {idx}: timestamp not sorted (expected ascending order)")
            prev_timestamp = event['timestamp']
    
    # Verify total_events matches actual count
    if 'metadata' in data and 'total_events' in data['metadata']:
        if data['metadata']['total_events'] != len(events):
            report['warnings'].append(
                f"total_events mismatch: metadata says {data['metadata']['total_events']}, "
                f"but found {len(events)} events"
            )
    
    return report['is_valid'], report


def _validate_iso8601_timestamp(timestamp: str) -> bool:
    """
    Validate ISO 8601 timestamp with UTC timezone.
    
    Format: YYYY-MM-DDTHH:MM:SS.ffffffZ
    """
    if not isinstance(timestamp, str):
        return False
    
    # Check format with regex
    pattern = r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$'
    if not re.match(pattern, timestamp):
        return False
    
    # Try parsing to verify valid datetime
    try:
        datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        return True
    except ValueError:
        return False


def _validate_event(event: Dict, idx: int) -> List[str]:
    """
    Validate a single event object.
    
    Returns:
        List of error messages (empty if valid)
    """
    errors = []
    
    # Check required fields
    required_fields = ['event_id', 'timestamp', 'camera_id', 'frame_number', 'person', 'object']
    for field in required_fields:
        if field not in event:
            errors.append(f"Event {idx}: missing required field '{field}'")
    
    # Validate event_id (UUID format)
    if 'event_id' in event:
        uuid_pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
        if not re.match(uuid_pattern, event['event_id'], re.IGNORECASE):
            errors.append(f"Event {idx}: invalid event_id UUID format: {event['event_id']}")
    
    # Validate timestamp
    if 'timestamp' in event:
        if not _validate_iso8601_timestamp(event['timestamp']):
            errors.append(f"Event {idx}: invalid timestamp format: {event['timestamp']}")
    
    # Validate frame_number
    if 'frame_number' in event:
        if not isinstance(event['frame_number'], int) or event['frame_number'] < 0:
            errors.append(f"Event {idx}: frame_number must be non-negative integer")
    
    # Validate person object
    if 'person' in event:
        person_errors = _validate_person_object(event['person'], idx)
        errors.extend(person_errors)
    
    # Validate object object
    if 'object' in event:
        object_errors = _validate_object_object(event['object'], idx)
        errors.extend(object_errors)
    
    return errors


def _validate_person_object(person: Dict, event_idx: int) -> List[str]:
    """Validate person object within event."""
    errors = []
    
    # Required fields
    required = ['bbox', 'confidence']
    for field in required:
        if field not in person:
            errors.append(f"Event {event_idx}: person missing required field '{field}'")
    
    # Validate bbox
    if 'bbox' in person:
        bbox_errors = _validate_bbox(person['bbox'], event_idx, 'person')
        errors.extend(bbox_errors)
    
    # Validate confidence
    if 'confidence' in person:
        if not _validate_score(person['confidence']):
            errors.append(f"Event {event_idx}: person.confidence must be in [0.0, 1.0]")
    
    # Validate track_id (optional, can be null or int)
    if 'track_id' in person:
        track_id = person['track_id']
        if track_id is not None:
            if not isinstance(track_id, int) or track_id < 0:
                errors.append(f"Event {event_idx}: person.track_id must be null or non-negative integer")
    
    return errors


def _validate_object_object(obj: Dict, event_idx: int) -> List[str]:
    """Validate object object within event."""
    errors = []
    
    # Required fields
    required = ['bbox', 'classification', 'confidence', 'weirdness_score']
    for field in required:
        if field not in obj:
            errors.append(f"Event {event_idx}: object missing required field '{field}'")
    
    # Validate bbox
    if 'bbox' in obj:
        bbox_errors = _validate_bbox(obj['bbox'], event_idx, 'object')
        errors.extend(bbox_errors)
    
    # Validate classification enum
    if 'classification' in obj:
        valid_labels = ['phone', 'bag', 'cup', 'umbrella', 'unusual']
        if obj['classification'] not in valid_labels:
            errors.append(
                f"Event {event_idx}: object.classification must be one of {valid_labels}, "
                f"got '{obj['classification']}'"
            )
    
    # Validate confidence
    if 'confidence' in obj:
        if not _validate_score(obj['confidence']):
            errors.append(f"Event {event_idx}: object.confidence must be in [0.0, 1.0]")
    
    # Validate weirdness_score
    if 'weirdness_score' in obj:
        if not _validate_score(obj['weirdness_score']):
            errors.append(f"Event {event_idx}: object.weirdness_score must be in [0.0, 1.0]")
    
    return errors


def _validate_bbox(bbox: Dict, event_idx: int, obj_type: str) -> List[str]:
    """Validate bounding box coordinates."""
    errors = []
    
    # Required fields
    required = ['x', 'y', 'width', 'height']
    for field in required:
        if field not in bbox:
            errors.append(f"Event {event_idx}: {obj_type}.bbox missing required field '{field}'")
    
    # Validate coordinates are non-negative integers
    for coord in ['x', 'y']:
        if coord in bbox:
            if not isinstance(bbox[coord], int) or bbox[coord] < 0:
                errors.append(f"Event {event_idx}: {obj_type}.bbox.{coord} must be non-negative integer")
    
    # Validate dimensions are positive integers
    for dim in ['width', 'height']:
        if dim in bbox:
            if not isinstance(bbox[dim], int) or bbox[dim] <= 0:
                errors.append(f"Event {event_idx}: {obj_type}.bbox.{dim} must be positive integer")
    
    return errors


def _validate_score(score) -> bool:
    """Validate that score is a number in [0.0, 1.0]."""
    if not isinstance(score, (int, float)):
        return False
    return 0.0 <= score <= 1.0


def print_validation_report(report: Dict) -> None:
    """
    Print validation report in human-readable format.
    
    Args:
        report: Validation report from validate_json_file()
    """
    print("\n" + "=" * 70)
    print("JSON VALIDATION REPORT")
    print("=" * 70)
    print(f"File: {report['file_path']}")
    print(f"Status: {'✓ PASS' if report['is_valid'] else '✗ FAIL'}")
    
    if report['stats']:
        print(f"\nStatistics:")
        for key, value in report['stats'].items():
            print(f"  {key}: {value}")
    
    if report['errors']:
        print(f"\nErrors ({len(report['errors'])}):")
        for error in report['errors']:
            print(f"  ✗ {error}")
    
    if report['warnings']:
        print(f"\nWarnings ({len(report['warnings'])}):")
        for warning in report['warnings']:
            print(f"  ⚠ {warning}")
    
    print("=" * 70)
