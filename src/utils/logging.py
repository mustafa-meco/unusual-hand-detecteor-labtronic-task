"""Privacy-safe logging utilities for the unusual object detection system.

Provides structured logging with automatic log rotation and privacy compliance.
"""

import json
import logging
import logging.handlers
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import sys


class PrivacySafeFormatter(logging.Formatter):
    """Custom formatter that ensures no sensitive data is logged."""
    
    # Sensitive keys that should never be logged
    SENSITIVE_KEYS = {
        'image', 'frame', 'raw_image', 'video_data', 'pixel_data',
        'face_data', 'biometric', 'identity', 'name', 'personal_id'
    }
    
    def __init__(self, format_type: str = "json"):
        """Initialize formatter.
        
        Args:
            format_type: "json" or "text"
        """
        self.format_type = format_type
        
        if format_type == "text":
            super().__init__(
                fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%dT%H:%M:%S'
            )
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record with privacy filtering."""
        
        # Filter sensitive data from record
        if hasattr(record, 'args') and isinstance(record.args, dict):
            record.args = self._filter_sensitive_data(record.args)
        
        if hasattr(record, 'extra') and isinstance(record.extra, dict):
            record.extra = self._filter_sensitive_data(record.extra)
        
        if self.format_type == "json":
            return self._format_json(record)
        else:
            return super().format(record)
    
    def _filter_sensitive_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Remove sensitive keys from data dictionary."""
        if not isinstance(data, dict):
            return data
        
        filtered = {}
        for key, value in data.items():
            if key.lower() in self.SENSITIVE_KEYS:
                filtered[key] = "<FILTERED>"
            elif isinstance(value, dict):
                filtered[key] = self._filter_sensitive_data(value)
            else:
                filtered[key] = value
        
        return filtered
    
    def _format_json(self, record: logging.LogRecord) -> str:
        """Format as JSON."""
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        # Add extra fields if present
        if hasattr(record, 'extra') and isinstance(record.extra, dict):
            log_entry.update(record.extra)
        
        return json.dumps(log_entry, ensure_ascii=False)


class DetectionLogger:
    """Specialized logger for detection events with privacy compliance."""
    
    def __init__(self, 
                 log_dir: str = "logs",
                 format_type: str = "json",
                 max_file_size_mb: int = 100,
                 backup_count: int = 5,
                 level: str = "INFO"):
        """Initialize detection logger.
        
        Args:
            log_dir: Directory for log files
            format_type: "json" or "text"
            max_file_size_mb: Maximum log file size in MB
            backup_count: Number of backup files to keep
            level: Logging level
        """
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        self.format_type = format_type
        self.max_file_size_mb = max_file_size_mb
        self.backup_count = backup_count
        
        # Create logger
        self.logger = logging.getLogger("unusual_object_detector")
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Setup handlers
        self._setup_file_handler()
        self._setup_console_handler()
    
    def _setup_file_handler(self):
        """Setup rotating file handler."""
        log_file = self.log_dir / f"detection.{self.format_type.lower()}"
        
        handler = logging.handlers.RotatingFileHandler(
            filename=log_file,
            maxBytes=self.max_file_size_mb * 1024 * 1024,
            backupCount=self.backup_count,
            encoding='utf-8'
        )
        
        formatter = PrivacySafeFormatter(self.format_type)
        handler.setFormatter(formatter)
        
        self.logger.addHandler(handler)
    
    def _setup_console_handler(self):
        """Setup console handler."""
        handler = logging.StreamHandler(sys.stdout)
        formatter = PrivacySafeFormatter("text")
        handler.setFormatter(formatter)
        
        self.logger.addHandler(handler)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(message, extra=kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(message, extra=kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(message, extra=kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(message, extra=kwargs)
    
    def log_detection(self, 
                     frame_number: int,
                     person_count: int,
                     object_count: int,
                     unusual_count: int,
                     processing_time_ms: float,
                     **kwargs):
        """Log detection statistics."""
        self.info(
            f"Frame {frame_number}: {person_count} people, {object_count} objects, {unusual_count} unusual",
            frame_number=frame_number,
            person_count=person_count,
            object_count=object_count,
            unusual_count=unusual_count,
            processing_time_ms=processing_time_ms,
            **kwargs
        )
    
    def log_performance(self,
                       fps: float,
                       avg_latency_ms: float,
                       memory_usage_mb: float,
                       **kwargs):
        """Log performance metrics."""
        self.info(
            f"Performance: {fps:.1f} FPS, {avg_latency_ms:.1f}ms latency, {memory_usage_mb:.1f}MB memory",
            fps=fps,
            avg_latency_ms=avg_latency_ms,
            memory_usage_mb=memory_usage_mb,
            **kwargs
        )
    
    def log_unusual_detection(self,
                            event_id: str,
                            camera_id: str,
                            frame_number: int,
                            weirdness_score: float,
                            classification_label: str,
                            **kwargs):
        """Log unusual object detection event."""
        self.warning(
            f"UNUSUAL OBJECT DETECTED: {classification_label} (weirdness: {weirdness_score:.3f})",
            event_id=event_id,
            camera_id=camera_id,
            frame_number=frame_number,
            weirdness_score=weirdness_score,
            classification_label=classification_label,
            **kwargs
        )
    
    def log_module_timing(self,
                         module_name: str,
                         processing_time_ms: float,
                         frame_number: int,
                         **kwargs):
        """Log individual module processing time."""
        self.debug(
            f"Module {module_name}: {processing_time_ms:.2f}ms",
            module_name=module_name,
            processing_time_ms=processing_time_ms,
            frame_number=frame_number,
            **kwargs
        )
    
    def log_error(self,
                  error_type: str,
                  error_message: str,
                  frame_number: Optional[int] = None,
                  **kwargs):
        """Log system error."""
        self.error(
            f"ERROR: {error_type} - {error_message}",
            error_type=error_type,
            error_message=error_message,
            frame_number=frame_number,
            **kwargs
        )


def setup_logging(log_dir: str = "logs",
                 format_type: str = "json", 
                 max_file_size_mb: int = 100,
                 backup_count: int = 5,
                 level: str = "INFO") -> DetectionLogger:
    """Setup logging for the detection system.
    
    Args:
        log_dir: Directory for log files
        format_type: "json" or "text"
        max_file_size_mb: Maximum log file size in MB
        backup_count: Number of backup files to keep
        level: Logging level
        
    Returns:
        DetectionLogger: Configured logger instance
    """
    return DetectionLogger(
        log_dir=log_dir,
        format_type=format_type,
        max_file_size_mb=max_file_size_mb,
        backup_count=backup_count,
        level=level
    )


def validate_privacy_compliance(log_file: str) -> Dict[str, Any]:
    """Validate that log file contains no sensitive data.
    
    Args:
        log_file: Path to log file to validate
        
    Returns:
        Dict: Validation report with compliance status
    """
    
    report = {
        "file": log_file,
        "compliant": True,
        "violations": [],
        "total_lines": 0,
        "checked_at": datetime.now().isoformat()
    }
    
    sensitive_patterns = [
        "image", "frame", "pixel", "raw_video", "face_data",
        "biometric", "identity", "personal", "name", "address"
    ]
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                report["total_lines"] = line_no
                
                line_lower = line.lower()
                for pattern in sensitive_patterns:
                    if pattern in line_lower and "<FILTERED>" not in line:
                        report["compliant"] = False
                        report["violations"].append({
                            "line": line_no,
                            "pattern": pattern,
                            "excerpt": line[:100] + "..." if len(line) > 100 else line
                        })
    
    except FileNotFoundError:
        report["compliant"] = False
        report["violations"] = [{"error": "Log file not found"}]
    
    return report
