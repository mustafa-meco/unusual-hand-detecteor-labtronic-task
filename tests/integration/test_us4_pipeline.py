"""
Integration tests for User Story 4: Structured Output Export.

Tests the complete P1+P2+P3+P4 pipeline with event logging and export.
"""

import pytest
import json
import csv
import tempfile
from pathlib import Path
import uuid
from datetime import datetime

from src.models.entities import DetectionEvent
from src.utils.event_logger import EventLogger, EventLogReader
from src.utils.export import export_json, export_csv, get_export_stats
from src.utils.validate_json import validate_json_file
from src.utils.validate_csv import validate_csv_file


class TestUS4Export:
    """Integration tests for US4 (Structured Output Export)."""
    
    @pytest.fixture
    def sample_events(self):
        """Create sample detection events for testing."""
        events = []
        base_time = "2025-10-08T14:30:00.000000Z"
        
        for i in range(10):
            event = DetectionEvent(
                event_id=str(uuid.uuid4()),
                timestamp=f"2025-10-08T14:30:{i:02d}.000000Z",
                frame_number=i * 30,
                person_bbox=(100 + i*10, 150, 80, 120),
                person_confidence=0.90 + i*0.01,
                track_id=i % 3,  # 3 different tracks
                hand_bbox=(140 + i*10, 200, 30, 40),
                object_bbox=(145 + i*10, 205, 25, 35),
                object_label='phone' if i % 2 == 0 else 'unusual',
                object_confidence=0.85 + i*0.01,
                weirdness_score=0.15 + i*0.07  # Increasing weirdness
            )
            events.append(event)
        
        return events
    
    def test_us4_json_export(self, sample_events):
        """Test JSON export functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_export.json"
            
            # Build metadata
            metadata = {
                'camera_id': 'camera_test',
                'session_start': sample_events[0].timestamp,
                'session_end': sample_events[-1].timestamp,
                'total_events': len(sample_events),
                'software_version': '0.1.0'
            }
            
            # Export to JSON
            export_json(sample_events, str(output_path), metadata)
            
            # Verify file exists
            assert output_path.exists(), "JSON file should be created"
            
            # Load and verify structure
            with open(output_path, 'r') as f:
                data = json.load(f)
            
            # Check root structure
            assert 'schema_version' in data
            assert data['schema_version'] == '1.0.0'
            assert 'metadata' in data
            assert 'events' in data
            
            # Check metadata
            assert data['metadata']['camera_id'] == 'camera_test'
            assert data['metadata']['total_events'] == len(sample_events)
            
            # Check events
            assert len(data['events']) == len(sample_events)
            
            # Verify first event structure
            event = data['events'][0]
            assert 'event_id' in event
            assert 'timestamp' in event
            assert 'person' in event
            assert 'object' in event
            assert 'bbox' in event['person']
            assert 'bbox' in event['object']
            
            print(f"\n✓ JSON export successful: {len(data['events'])} events")
    
    def test_us4_csv_export(self, sample_events):
        """Test CSV export functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_export.csv"
            
            # Export to CSV
            export_csv(sample_events, str(output_path), include_metadata=True)
            
            # Verify file exists
            assert output_path.exists(), "CSV file should be created"
            
            # Load and verify structure
            with open(output_path, 'r') as f:
                lines = f.readlines()
            
            # Check metadata comments
            metadata_lines = [l for l in lines if l.startswith('#')]
            assert len(metadata_lines) >= 5, "Should have metadata comment lines"
            
            # Check CSV data
            csv_lines = [l for l in lines if not l.startswith('#')]
            reader = csv.DictReader(csv_lines)
            rows = list(reader)
            
            # Verify row count
            assert len(rows) == len(sample_events), f"Should have {len(sample_events)} rows"
            
            # Verify header (17 columns)
            assert len(reader.fieldnames) == 17, "Should have exactly 17 columns"
            
            # Verify first row
            row = rows[0]
            assert 'event_id' in row
            assert 'timestamp' in row
            assert 'person_confidence' in row
            assert 'object_classification' in row
            assert 'weirdness_score' in row
            
            # Verify track_id handling (can be empty or integer)
            assert row['track_id'] == '0' or row['track_id'] == ''
            
            print(f"\n✓ CSV export successful: {len(rows)} rows, {len(reader.fieldnames)} columns")
    
    def test_us4_json_validation(self, sample_events):
        """Test JSON validation against schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_validation.json"
            
            # Export to JSON
            metadata = {
                'camera_id': 'camera_test',
                'session_start': sample_events[0].timestamp,
                'session_end': sample_events[-1].timestamp,
                'total_events': len(sample_events),
                'software_version': '0.1.0'
            }
            export_json(sample_events, str(output_path), metadata)
            
            # Validate JSON file
            is_valid, report = validate_json_file(str(output_path))
            
            # Check validation results
            assert is_valid, f"JSON should be valid. Errors: {report['errors']}"
            assert len(report['errors']) == 0, "Should have no errors"
            assert report['stats']['event_count'] == len(sample_events)
            
            print(f"\n✓ JSON validation passed: {report['stats']['event_count']} events validated")
    
    def test_us4_csv_validation(self, sample_events):
        """Test CSV validation against schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_validation.csv"
            
            # Export to CSV
            export_csv(sample_events, str(output_path), include_metadata=True)
            
            # Validate CSV file
            is_valid, report = validate_csv_file(str(output_path))
            
            # Check validation results
            assert is_valid, f"CSV should be valid. Errors: {report['errors']}"
            assert len(report['errors']) == 0, "Should have no errors"
            assert report['stats']['row_count'] == len(sample_events)
            assert report['stats']['column_count'] == 17
            
            print(f"\n✓ CSV validation passed: {report['stats']['row_count']} rows validated")
    
    def test_us4_format_equivalence(self, sample_events):
        """Test that JSON and CSV exports contain identical data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "test.json"
            csv_path = Path(tmpdir) / "test.csv"
            
            # Export to both formats
            metadata = {
                'camera_id': 'camera_test',
                'session_start': sample_events[0].timestamp,
                'session_end': sample_events[-1].timestamp,
                'total_events': len(sample_events),
                'software_version': '0.1.0'
            }
            export_json(sample_events, str(json_path), metadata)
            export_csv(sample_events, str(csv_path), include_metadata=True)
            
            # Load JSON events
            with open(json_path, 'r') as f:
                json_data = json.load(f)
            json_events = json_data['events']
            
            # Load CSV events
            with open(csv_path, 'r') as f:
                csv_lines = [l for l in f if not l.startswith('#')]
            reader = csv.DictReader(csv_lines)
            csv_events = list(reader)
            
            # Compare event counts
            assert len(json_events) == len(csv_events), "Same number of events in both formats"
            
            # Compare event data
            for json_event, csv_event in zip(json_events, csv_events):
                # Compare event_id
                assert json_event['event_id'] == csv_event['event_id']
                
                # Compare timestamps
                assert json_event['timestamp'] == csv_event['timestamp']
                
                # Compare person bbox
                assert json_event['person']['bbox']['x'] == int(csv_event['person_bbox_x'])
                assert json_event['person']['bbox']['y'] == int(csv_event['person_bbox_y'])
                
                # Compare object classification
                assert json_event['object']['classification'] == csv_event['object_classification']
                
                # Compare weirdness scores (with tolerance for float precision)
                json_weirdness = json_event['object']['weirdness_score']
                csv_weirdness = float(csv_event['weirdness_score'])
                assert abs(json_weirdness - csv_weirdness) < 0.01
            
            print(f"\n✓ Format equivalence verified: JSON and CSV contain identical data")
    
    def test_us4_event_logger_export_pipeline(self):
        """Test full pipeline: EventLogger -> Export -> Validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "detection_log.json"
            export_json_path = Path(tmpdir) / "export.json"
            export_csv_path = Path(tmpdir) / "export.csv"
            
            # Create event logger
            event_logger = EventLogger(str(log_path), format='json')
            
            # Log some events
            for i in range(5):
                event = DetectionEvent(
                    event_id=str(uuid.uuid4()),
                    timestamp=f"2025-10-08T15:00:{i:02d}.000000Z",
                    frame_number=i * 30,
                    person_bbox=(200, 300, 90, 130),
                    person_confidence=0.92,
                    track_id=1,
                    hand_bbox=(230, 350, 35, 45),
                    object_bbox=(235, 355, 30, 40),
                    object_label='unusual',
                    object_confidence=0.45,
                    weirdness_score=0.85
                )
                event_logger.log_event(event)
            
            # Close logger to flush
            event_logger.close()
            
            # Verify log file exists
            assert log_path.exists(), "Event log should be created"
            
            # Read events from log
            reader = EventLogReader(str(log_path))
            logged_events = reader.read_events()
            assert len(logged_events) == 5, "Should have 5 logged events"
            
            # Convert to DetectionEvent objects for export
            detection_events = []
            for event in logged_events:
                det_event = DetectionEvent(
                    event_id=event['event_id'],
                    timestamp=event['timestamp'],
                    frame_number=event['frame_number'],
                    person_bbox=tuple([
                        event['person_bbox']['x'],
                        event['person_bbox']['y'],
                        event['person_bbox']['width'],
                        event['person_bbox']['height']
                    ]),
                    person_confidence=event['person_bbox']['confidence'],
                    track_id=event['person_bbox'].get('track_id'),
                    hand_bbox=tuple([
                        event['hand_bbox']['x'],
                        event['hand_bbox']['y'],
                        event['hand_bbox']['width'],
                        event['hand_bbox']['height']
                    ]),
                    object_bbox=tuple([
                        event['object_bbox']['x'],
                        event['object_bbox']['y'],
                        event['object_bbox']['width'],
                        event['object_bbox']['height']
                    ]),
                    object_label=event['object_label'],
                    object_confidence=event.get('object_confidence', 0.0),
                    weirdness_score=event['weirdness_score']
                )
                detection_events.append(det_event)
            
            # Export to JSON
            metadata = {
                'camera_id': 'camera_test',
                'session_start': detection_events[0].timestamp,
                'session_end': detection_events[-1].timestamp,
                'total_events': len(detection_events),
                'software_version': '0.1.0'
            }
            export_json(detection_events, str(export_json_path), metadata)
            
            # Export to CSV
            export_csv(detection_events, str(export_csv_path), include_metadata=True)
            
            # Validate JSON export
            is_valid_json, json_report = validate_json_file(str(export_json_path))
            assert is_valid_json, f"JSON export should be valid: {json_report['errors']}"
            
            # Validate CSV export
            is_valid_csv, csv_report = validate_csv_file(str(export_csv_path))
            assert is_valid_csv, f"CSV export should be valid: {csv_report['errors']}"
            
            print(f"\n✓ Full pipeline validated: EventLogger -> Export -> Validation")
            print(f"  Logged events: {len(logged_events)}")
            print(f"  JSON export: {json_report['stats']['event_count']} events")
            print(f"  CSV export: {csv_report['stats']['row_count']} rows")
    
    def test_us4_export_file_sizes(self, sample_events):
        """Test export file sizes meet specifications (<5 MB for 1000 events)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "large_export.json"
            csv_path = Path(tmpdir) / "large_export.csv"
            
            # Create 1000 events
            large_event_set = []
            for i in range(1000):
                event = DetectionEvent(
                    event_id=str(uuid.uuid4()),
                    timestamp=f"2025-10-08T{14 + i//3600:02d}:{(i%3600)//60:02d}:{i%60:02d}.000000Z",
                    frame_number=i * 30,
                    person_bbox=(100 + i%100, 150, 80, 120),
                    person_confidence=0.90,
                    track_id=i % 10,
                    hand_bbox=(140, 200, 30, 40),
                    object_bbox=(145, 205, 25, 35),
                    object_label='unusual',
                    object_confidence=0.85,
                    weirdness_score=0.75
                )
                large_event_set.append(event)
            
            # Export to both formats
            metadata = {
                'camera_id': 'camera_test',
                'session_start': large_event_set[0].timestamp,
                'session_end': large_event_set[-1].timestamp,
                'total_events': len(large_event_set),
                'software_version': '0.1.0'
            }
            export_json(large_event_set, str(json_path), metadata)
            export_csv(large_event_set, str(csv_path), include_metadata=True)
            
            # Check file sizes
            json_stats = get_export_stats(str(json_path))
            csv_stats = get_export_stats(str(csv_path))
            
            print(f"\n✓ File size check (1000 events):")
            print(f"  JSON: {json_stats['file_size_mb']:.2f} MB ({json_stats['file_size_bytes']:,} bytes)")
            print(f"  CSV: {csv_stats['file_size_mb']:.2f} MB ({csv_stats['file_size_bytes']:,} bytes)")
            
            # Verify sizes are reasonable (should be <5 MB per spec)
            assert json_stats['file_size_mb'] < 5.0, f"JSON file should be <5 MB, got {json_stats['file_size_mb']:.2f} MB"
            assert csv_stats['file_size_mb'] < 5.0, f"CSV file should be <5 MB, got {csv_stats['file_size_mb']:.2f} MB"


def test_us4_export_smoke():
    """Smoke test: Export utilities can be imported."""
    from src.utils.export import export_json, export_csv, get_export_stats
    from src.utils.validate_json import validate_json_file
    from src.utils.validate_csv import validate_csv_file
    
    assert export_json is not None
    assert export_csv is not None
    assert get_export_stats is not None
    assert validate_json_file is not None
    assert validate_csv_file is not None
    
    print("\n✓ US4 export utilities imported successfully")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
