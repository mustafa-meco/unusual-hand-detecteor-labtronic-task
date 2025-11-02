"""Event logging module for detection events.

Implements buffered writes, log rotation, and atomic file operations.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import threading

from ..models.entities import DetectionEvent
from .logging import setup_logging

logger = setup_logging().logger


class EventLogger:
    """Logger for detection events with buffering and rotation."""
    
    def __init__(self,
                 log_path: str = "logs/detection_events.json",
                 format: str = "json",
                 buffer_size: int = 10,
                 flush_interval: float = 5.0,
                 max_log_size: int = 100 * 1024 * 1024):  # 100 MB
        """Initialize event logger.
        
        Args:
            log_path: Path to log file
            format: 'json' or 'csv'
            buffer_size: Number of events to buffer before flush
            flush_interval: Maximum seconds between flushes
            max_log_size: Maximum log file size in bytes
        """
        self.log_path = Path(log_path)
        self.format = format.lower()
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval
        self.max_log_size = max_log_size
        
        # Create log directory
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Event buffer
        self.buffer: List[DetectionEvent] = []
        self.buffer_lock = threading.Lock()
        
        # Timing
        self.last_flush_time = time.time()
        
        # Statistics
        self.total_events_logged = 0
        self.total_flushes = 0
        self.total_rotations = 0
        
        # Initialize log file
        self._initialize_log_file()
        
        logger.info(f"EventLogger initialized:")
        logger.info(f"  - Log path: {self.log_path}")
        logger.info(f"  - Format: {self.format}")
        logger.info(f"  - Buffer size: {buffer_size} events")
        logger.info(f"  - Flush interval: {flush_interval}s")
        logger.info(f"  - Max log size: {max_log_size / (1024*1024):.1f} MB")
    
    def _initialize_log_file(self):
        """Initialize log file with header."""
        if self.format == "json":
            if not self.log_path.exists():
                # Create empty JSON array
                with open(self.log_path, 'w') as f:
                    json.dump([], f)
        elif self.format == "csv":
            if not self.log_path.exists():
                # Write CSV header
                with open(self.log_path, 'w') as f:
                    f.write("event_id,timestamp,frame_number,track_id,")
                    f.write("person_x1,person_y1,person_x2,person_y2,person_confidence,")
                    f.write("hand_x1,hand_y1,hand_x2,hand_y2,")
                    f.write("object_x1,object_y1,object_x2,object_y2,")
                    f.write("object_label,classification_confidence,")
                    f.write("objectness_score,weirdness_score\n")
    
    def log_event(self, event: DetectionEvent):
        """Log a detection event (buffered).
        
        Args:
            event: DetectionEvent to log
        """
        with self.buffer_lock:
            self.buffer.append(event)
            
            # Check if we should flush
            buffer_full = len(self.buffer) >= self.buffer_size
            time_exceeded = (time.time() - self.last_flush_time) >= self.flush_interval
            
            if buffer_full or time_exceeded:
                self._flush()
    
    def _flush(self):
        """Flush buffered events to disk (atomic write)."""
        if not self.buffer:
            return
        
        try:
            # Check if rotation needed
            if self.log_path.exists() and self.log_path.stat().st_size >= self.max_log_size:
                self._rotate_log()
            
            # Write events
            if self.format == "json":
                self._flush_json()
            else:
                self._flush_csv()
            
            # Update statistics
            self.total_events_logged += len(self.buffer)
            self.total_flushes += 1
            self.last_flush_time = time.time()
            
            logger.debug(f"Flushed {len(self.buffer)} events to {self.log_path}")
            
            # Clear buffer
            self.buffer.clear()
            
        except Exception as e:
            logger.error(f"Failed to flush events: {e}")
    
    def _flush_json(self):
        """Flush events to JSON file (atomic write)."""
        # Read existing events
        existing_events = []
        if self.log_path.exists():
            try:
                with open(self.log_path, 'r') as f:
                    existing_events = json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Corrupted JSON log file, starting fresh")
                existing_events = []
        
        # Convert events to dicts
        new_events = [self._event_to_dict(event) for event in self.buffer]
        
        # Combine
        all_events = existing_events + new_events
        
        # Atomic write: write to temp file then rename
        temp_path = self.log_path.with_suffix('.tmp')
        with open(temp_path, 'w') as f:
            json.dump(all_events, f, indent=2)
        
        # Atomic rename
        temp_path.rename(self.log_path)
    
    def _flush_csv(self):
        """Flush events to CSV file (append)."""
        with open(self.log_path, 'a') as f:
            for event in self.buffer:
                csv_line = self._event_to_csv(event)
                f.write(csv_line + '\n')
    
    def _event_to_dict(self, event: DetectionEvent) -> dict:
        """Convert DetectionEvent to dictionary.
        
        Args:
            event: DetectionEvent
            
        Returns:
            dict representation
        """
        return {
            'event_id': event.event_id,
            'timestamp': event.timestamp,
            'frame_number': event.frame_number,
            'track_id': event.track_id,
            'person_bbox': event.person_bbox,
            'hand_bbox': event.hand_bbox,
            'object_bbox': event.object_bbox,
            'object_label': event.object_label,
            'classification_confidence': round(event.classification_confidence, 3),
            'objectness_score': round(event.objectness_score, 3),
            'weirdness_score': round(event.weirdness_score, 3)
        }
    
    def _event_to_csv(self, event: DetectionEvent) -> str:
        """Convert DetectionEvent to CSV line.
        
        Args:
            event: DetectionEvent
            
        Returns:
            CSV line string
        """
        person_bbox = event.person_bbox
        hand_bbox = event.hand_bbox
        object_bbox = event.object_bbox
        
        fields = [
            event.event_id,
            event.timestamp,
            str(event.frame_number),
            event.track_id if event.track_id else "",
            f"{person_bbox['x1']:.2f}",
            f"{person_bbox['y1']:.2f}",
            f"{person_bbox['x2']:.2f}",
            f"{person_bbox['y2']:.2f}",
            f"{person_bbox.get('confidence', 0.0):.2f}",
            f"{hand_bbox['x1']:.2f}",
            f"{hand_bbox['y1']:.2f}",
            f"{hand_bbox['x2']:.2f}",
            f"{hand_bbox['y2']:.2f}",
            f"{object_bbox['x1']:.2f}",
            f"{object_bbox['y1']:.2f}",
            f"{object_bbox['x2']:.2f}",
            f"{object_bbox['y2']:.2f}",
            event.object_label,
            f"{event.classification_confidence:.2f}",
            f"{event.objectness_score:.2f}",
            f"{event.weirdness_score:.2f}"
        ]
        
        return ','.join(fields)
    
    def _rotate_log(self):
        """Rotate log file when it exceeds max size."""
        if not self.log_path.exists():
            return
        
        # Create rotated filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rotated_path = self.log_path.parent / f"{self.log_path.stem}_{timestamp}{self.log_path.suffix}"
        
        # Rename current log
        self.log_path.rename(rotated_path)
        
        # Initialize new log
        self._initialize_log_file()
        
        self.total_rotations += 1
        logger.info(f"Log rotated: {rotated_path}")
    
    def flush(self):
        """Manually flush buffered events."""
        with self.buffer_lock:
            self._flush()
    
    def close(self):
        """Close logger and flush remaining events."""
        with self.buffer_lock:
            if self.buffer:
                self._flush()
        
        logger.info(f"EventLogger closed. Total events logged: {self.total_events_logged}")
    
    def get_stats(self) -> dict:
        """Get logger statistics.
        
        Returns:
            dict: Statistics
        """
        return {
            'total_events_logged': self.total_events_logged,
            'total_flushes': self.total_flushes,
            'total_rotations': self.total_rotations,
            'buffer_size': len(self.buffer),
            'log_path': str(self.log_path),
            'format': self.format,
            'log_file_size_mb': self.log_path.stat().st_size / (1024*1024) if self.log_path.exists() else 0
        }


class EventLogReader:
    """Reader for event log files."""
    
    def __init__(self, log_path: str):
        """Initialize log reader.
        
        Args:
            log_path: Path to log file
        """
        self.log_path = Path(log_path)
        self.format = self.log_path.suffix.lower()
        
        if self.format == '.json':
            self.format = 'json'
        elif self.format == '.csv':
            self.format = 'csv'
        else:
            # Try to infer from content
            self.format = 'json'  # default
    
    def read_events(self, max_events: Optional[int] = None) -> List[dict]:
        """Read events from log file.
        
        Args:
            max_events: Maximum number of events to read (None = all)
            
        Returns:
            List of event dicts
        """
        if not self.log_path.exists():
            logger.warning(f"Log file not found: {self.log_path}")
            return []
        
        if self.format == 'json':
            return self._read_json(max_events)
        else:
            return self._read_csv(max_events)
    
    def _read_json(self, max_events: Optional[int] = None) -> List[dict]:
        """Read events from JSON file."""
        with open(self.log_path, 'r') as f:
            events = json.load(f)
        
        if max_events is not None:
            events = events[:max_events]
        
        return events
    
    def _read_csv(self, max_events: Optional[int] = None) -> List[dict]:
        """Read events from CSV file."""
        import csv
        
        events = []
        with open(self.log_path, 'r') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if max_events is not None and i >= max_events:
                    break
                
                # Parse CSV row to event dict
                event = {
                    'event_id': row['event_id'],
                    'timestamp': row['timestamp'],
                    'frame_number': int(row['frame_number']),
                    'track_id': row['track_id'],
                    'person_bbox': {
                        'x1': float(row['person_x1']),
                        'y1': float(row['person_y1']),
                        'x2': float(row['person_x2']),
                        'y2': float(row['person_y2']),
                        'confidence': float(row['person_confidence'])
                    },
                    'hand_bbox': {
                        'x1': float(row['hand_x1']),
                        'y1': float(row['hand_y1']),
                        'x2': float(row['hand_x2']),
                        'y2': float(row['hand_y2'])
                    },
                    'object_bbox': {
                        'x1': float(row['object_x1']),
                        'y1': float(row['object_y1']),
                        'x2': float(row['object_x2']),
                        'y2': float(row['object_y2'])
                    },
                    'object_label': row['object_label'],
                    'classification_confidence': float(row['classification_confidence']),
                    'objectness_score': float(row['objectness_score']),
                    'weirdness_score': float(row['weirdness_score'])
                }
                events.append(event)
        
        return events
    
    def count_events(self) -> int:
        """Count total events in log file."""
        if self.format == 'json':
            with open(self.log_path, 'r') as f:
                events = json.load(f)
            return len(events)
        else:
            with open(self.log_path, 'r') as f:
                return sum(1 for _ in f) - 1  # Subtract header
