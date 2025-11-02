"""
Export CLI - Convert detection logs to standardized formats.

Exports detection events from internal logs to JSON or CSV per
contracts/data-formats.md.
"""

import argparse
import sys
from pathlib import Path

from src.utils.event_logger import EventLogReader
from src.utils.export import export_json, export_csv, get_export_stats


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Export detection events to JSON or CSV format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Export to JSON
  python -m src.cli.export --input logs/detection.json --output exports/detections.json --format json
  
  # Export to CSV
  python -m src.cli.export --input logs/detection.json --output exports/detections.csv --format csv
  
  # Filter by weirdness threshold
  python -m src.cli.export --input logs/detection.json --output exports/unusual.json --min-weirdness 0.8
        """
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input detection log file (JSON format from EventLogger)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output file path for export'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        choices=['json', 'csv'],
        required=True,
        help='Export format (json or csv)'
    )
    
    parser.add_argument(
        '--min-weirdness',
        type=float,
        default=0.0,
        help='Minimum weirdness score to include (default: 0.0 = include all)'
    )
    
    parser.add_argument(
        '--camera-id',
        type=str,
        default='camera_001',
        help='Camera identifier for metadata (default: camera_001)'
    )
    
    parser.add_argument(
        '--no-metadata',
        action='store_true',
        help='Exclude metadata comment lines in CSV output'
    )
    
    return parser.parse_args()


def main():
    """Main export CLI entry point."""
    args = parse_arguments()
    
    # Validate input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Load detection log
    print(f"Loading detection log: {args.input}")
    try:
        reader = EventLogReader(args.input)
        events = reader.read_events()
    except Exception as e:
        print(f"Error: Failed to load detection log: {e}")
        sys.exit(1)
    
    if not events:
        print("Warning: No events found in input file")
        sys.exit(0)
    
    print(f"Loaded {len(events)} events")
    
    # Filter events by min-weirdness if specified
    if args.min_weirdness > 0.0:
        filtered_events = [
            e for e in events 
            if e.get('weirdness_score', 0.0) >= args.min_weirdness
        ]
        print(f"Filtered to {len(filtered_events)} events with weirdness >= {args.min_weirdness}")
        events = filtered_events
        
        if not events:
            print("No events match the weirdness threshold")
            sys.exit(0)
    
    # Convert events dict list to DetectionEvent objects
    from src.models.entities import DetectionEvent
    
    detection_events = []
    for event in events:
        try:
            # Create DetectionEvent from dict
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
        except KeyError as e:
            print(f"Warning: Skipping event with missing field: {e}")
            continue
    
    if not detection_events:
        print("Error: No valid events to export")
        sys.exit(1)
    
    # Build metadata
    metadata = {
        'camera_id': args.camera_id,
        'session_start': detection_events[0].timestamp,
        'session_end': detection_events[-1].timestamp,
        'total_events': len(detection_events),
        'software_version': '0.1.0'
    }
    
    # Export to specified format
    output_path = args.output
    
    try:
        if args.format == 'json':
            print(f"Exporting to JSON: {output_path}")
            export_json(detection_events, output_path, metadata)
        elif args.format == 'csv':
            print(f"Exporting to CSV: {output_path}")
            include_metadata = not args.no_metadata
            export_csv(detection_events, output_path, include_metadata)
        else:
            print(f"Error: Unknown format: {args.format}")
            sys.exit(1)
        
        # Display export summary
        stats = get_export_stats(output_path)
        print("\n" + "=" * 60)
        print("EXPORT SUMMARY")
        print("=" * 60)
        print(f"Output file: {output_path}")
        print(f"Format: {stats['format']}")
        print(f"Event count: {stats['event_count']}")
        print(f"File size: {stats['file_size_mb']:.2f} MB ({stats['file_size_bytes']} bytes)")
        print("=" * 60)
        print("\n✓ Export completed successfully")
        
    except Exception as e:
        print(f"Error: Export failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
