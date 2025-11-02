"""
CSV validation utilities for detection event exports.

Validates CSV files against the schema defined in contracts/data-formats.md.
"""

import csv
from pathlib import Path
from typing import Dict, List, Tuple
import re


def validate_csv_file(file_path: str) -> Tuple[bool, Dict]:
    """
    Validate CSV file against detection event schema.
    
    Validates per contracts/data-formats.md:
    - Exactly 17 columns present
    - Header row matches schema
    - Row-level constraints (track_id empty or int, floats in [0, 1])
    - Bbox coordinates ≥0
    - Valid classification labels
    
    Args:
        file_path: Path to CSV file to validate
        
    Returns:
        Tuple of (is_valid, report)
        - is_valid: True if all validations pass
        - report: Dict with validation results and row-level errors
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
    
    # Expected column names (17 columns)
    expected_columns = [
        'event_id', 'timestamp', 'camera_id', 'frame_number',
        'person_bbox_x', 'person_bbox_y', 'person_bbox_width', 'person_bbox_height',
        'person_confidence', 'track_id',
        'object_bbox_x', 'object_bbox_y', 'object_bbox_width', 'object_bbox_height',
        'object_classification', 'object_confidence', 'weirdness_score'
    ]
    
    # Load CSV file
    try:
        with open(file_path, 'r') as f:
            # Skip metadata comment lines
            lines = []
            for line in f:
                if not line.startswith('#'):
                    lines.append(line)
            
            # Parse CSV from remaining lines
            if not lines:
                report['is_valid'] = False
                report['errors'].append("CSV file is empty")
                return False, report
            
            # Parse with csv.DictReader
            reader = csv.DictReader(lines)
            
            # Validate header row
            if reader.fieldnames is None:
                report['is_valid'] = False
                report['errors'].append("CSV file has no header row")
                return False, report
            
            actual_columns = reader.fieldnames
            
            # Check column count
            if len(actual_columns) != 17:
                report['is_valid'] = False
                report['errors'].append(
                    f"Expected 17 columns, found {len(actual_columns)}"
                )
            
            # Check column names match
            for i, (expected, actual) in enumerate(zip(expected_columns, actual_columns)):
                if expected != actual:
                    report['is_valid'] = False
                    report['errors'].append(
                        f"Column {i}: expected '{expected}', found '{actual}'"
                    )
            
            # Validate each row
            row_count = 0
            for row_num, row in enumerate(reader, start=2):  # Start at 2 (header is row 1)
                row_count += 1
                row_errors = _validate_row(row, row_num, expected_columns)
                if row_errors:
                    report['is_valid'] = False
                    report['errors'].extend(row_errors)
                
                # Stop after first 1000 errors to avoid overwhelming output
                if len(report['errors']) > 1000:
                    report['warnings'].append("Validation stopped after 1000 errors")
                    break
            
            report['stats']['row_count'] = row_count
            report['stats']['column_count'] = len(actual_columns)
            
    except Exception as e:
        report['is_valid'] = False
        report['errors'].append(f"Failed to read CSV file: {e}")
        return False, report
    
    return report['is_valid'], report


def _validate_row(row: Dict, row_num: int, expected_columns: List[str]) -> List[str]:
    """
    Validate a single CSV row.
    
    Returns:
        List of error messages (empty if valid)
    """
    errors = []
    
    # Check all columns present
    if len(row) != len(expected_columns):
        errors.append(f"Row {row_num}: expected {len(expected_columns)} columns, found {len(row)}")
        return errors  # Can't continue validation if column count wrong
    
    # Validate event_id (UUID format)
    if 'event_id' in row:
        uuid_pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
        if not re.match(uuid_pattern, row['event_id'], re.IGNORECASE):
            errors.append(f"Row {row_num}: invalid event_id UUID format")
    
    # Validate timestamp (ISO 8601 format)
    if 'timestamp' in row:
        timestamp_pattern = r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$'
        if not re.match(timestamp_pattern, row['timestamp']):
            errors.append(f"Row {row_num}: invalid timestamp format (expected ISO 8601 with UTC)")
    
    # Validate frame_number (non-negative integer)
    if 'frame_number' in row:
        try:
            frame_num = int(row['frame_number'])
            if frame_num < 0:
                errors.append(f"Row {row_num}: frame_number must be non-negative")
        except ValueError:
            errors.append(f"Row {row_num}: frame_number must be an integer")
    
    # Validate person bbox coordinates (non-negative integers)
    for coord in ['person_bbox_x', 'person_bbox_y']:
        if coord in row:
            try:
                value = int(row[coord])
                if value < 0:
                    errors.append(f"Row {row_num}: {coord} must be non-negative")
            except ValueError:
                errors.append(f"Row {row_num}: {coord} must be an integer")
    
    # Validate person bbox dimensions (positive integers)
    for dim in ['person_bbox_width', 'person_bbox_height']:
        if dim in row:
            try:
                value = int(row[dim])
                if value <= 0:
                    errors.append(f"Row {row_num}: {dim} must be positive")
            except ValueError:
                errors.append(f"Row {row_num}: {dim} must be an integer")
    
    # Validate person_confidence (float in [0, 1])
    if 'person_confidence' in row:
        try:
            conf = float(row['person_confidence'])
            if not (0.0 <= conf <= 1.0):
                errors.append(f"Row {row_num}: person_confidence must be in [0.0, 1.0]")
        except ValueError:
            errors.append(f"Row {row_num}: person_confidence must be a float")
    
    # Validate track_id (empty string or non-negative integer)
    if 'track_id' in row:
        track_id = row['track_id']
        if track_id != '':  # Empty string is valid
            try:
                tid = int(track_id)
                if tid < 0:
                    errors.append(f"Row {row_num}: track_id must be empty or non-negative integer")
            except ValueError:
                errors.append(f"Row {row_num}: track_id must be empty string or integer")
    
    # Validate object bbox coordinates (non-negative integers)
    for coord in ['object_bbox_x', 'object_bbox_y']:
        if coord in row:
            try:
                value = int(row[coord])
                if value < 0:
                    errors.append(f"Row {row_num}: {coord} must be non-negative")
            except ValueError:
                errors.append(f"Row {row_num}: {coord} must be an integer")
    
    # Validate object bbox dimensions (positive integers)
    for dim in ['object_bbox_width', 'object_bbox_height']:
        if dim in row:
            try:
                value = int(row[dim])
                if value <= 0:
                    errors.append(f"Row {row_num}: {dim} must be positive")
            except ValueError:
                errors.append(f"Row {row_num}: {dim} must be an integer")
    
    # Validate object_classification (enum)
    if 'object_classification' in row:
        valid_labels = ['phone', 'bag', 'cup', 'umbrella', 'unusual']
        if row['object_classification'] not in valid_labels:
            errors.append(
                f"Row {row_num}: object_classification must be one of {valid_labels}, "
                f"got '{row['object_classification']}'"
            )
    
    # Validate object_confidence (float in [0, 1])
    if 'object_confidence' in row:
        try:
            conf = float(row['object_confidence'])
            if not (0.0 <= conf <= 1.0):
                errors.append(f"Row {row_num}: object_confidence must be in [0.0, 1.0]")
        except ValueError:
            errors.append(f"Row {row_num}: object_confidence must be a float")
    
    # Validate weirdness_score (float in [0, 1])
    if 'weirdness_score' in row:
        try:
            score = float(row['weirdness_score'])
            if not (0.0 <= score <= 1.0):
                errors.append(f"Row {row_num}: weirdness_score must be in [0.0, 1.0]")
        except ValueError:
            errors.append(f"Row {row_num}: weirdness_score must be a float")
    
    return errors


def print_validation_report(report: Dict) -> None:
    """
    Print validation report in human-readable format.
    
    Args:
        report: Validation report from validate_csv_file()
    """
    print("\n" + "=" * 70)
    print("CSV VALIDATION REPORT")
    print("=" * 70)
    print(f"File: {report['file_path']}")
    print(f"Status: {'✓ PASS' if report['is_valid'] else '✗ FAIL'}")
    
    if report['stats']:
        print(f"\nStatistics:")
        for key, value in report['stats'].items():
            print(f"  {key}: {value}")
    
    if report['errors']:
        print(f"\nErrors ({len(report['errors'])}):")
        # Show first 20 errors to avoid overwhelming output
        for error in report['errors'][:20]:
            print(f"  ✗ {error}")
        if len(report['errors']) > 20:
            print(f"  ... and {len(report['errors']) - 20} more errors")
    
    if report['warnings']:
        print(f"\nWarnings ({len(report['warnings'])}):")
        for warning in report['warnings']:
            print(f"  ⚠ {warning}")
    
    print("=" * 70)
