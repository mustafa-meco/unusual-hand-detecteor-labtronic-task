"""Data model entities for the unusual object detection system.

This module contains all data structures used throughout the pipeline,
following privacy-by-design principles and supporting modular architecture.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional, Tuple, Union
import uuid
import numpy as np


class SourceType(Enum):
    """Video source types."""
    FILE = "file"
    STREAM = "stream"


@dataclass
class BoundingBox:
    """Value object representing a rectangular region in pixel coordinates."""
    
    x: int  # Left coordinate
    y: int  # Top coordinate  
    width: int  # Box width
    height: int  # Box height
    
    def __post_init__(self):
        """Validate bounding box constraints."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("BoundingBox width and height must be positive")
        if self.x < 0 or self.y < 0:
            raise ValueError("BoundingBox coordinates must be non-negative")
    
    @property
    def center(self) -> Tuple[int, int]:
        """Center point of the bounding box."""
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    @property
    def area(self) -> int:
        """Area of the bounding box."""
        return self.width * self.height
    
    @property
    def x2(self) -> int:
        """Right coordinate (x + width)."""
        return self.x + self.width
    
    @property
    def y2(self) -> int:
        """Bottom coordinate (y + height)."""
        return self.y + self.height
    
    def iou(self, other: 'BoundingBox') -> float:
        """Calculate Intersection over Union with another bounding box."""
        # Calculate intersection
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def expand(self, factor: float) -> 'BoundingBox':
        """Expand bounding box by given factor (e.g., 1.5 = 50% larger)."""
        new_width = int(self.width * factor)
        new_height = int(self.height * factor)
        
        # Center the expansion
        dx = (new_width - self.width) // 2
        dy = (new_height - self.height) // 2
        
        return BoundingBox(
            x=max(0, self.x - dx),
            y=max(0, self.y - dy),
            width=new_width,
            height=new_height
        )
    
    def clip(self, frame_width: int, frame_height: int) -> 'BoundingBox':
        """Clip bounding box to frame boundaries."""
        return BoundingBox(
            x=max(0, min(self.x, frame_width - 1)),
            y=max(0, min(self.y, frame_height - 1)),
            width=min(self.width, frame_width - self.x),
            height=min(self.height, frame_height - self.y)
        )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization.""" 
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height
        }


@dataclass
class VideoSource:
    """Configuration for a video input source."""
    
    source_id: str
    source_type: SourceType
    source_uri: str
    resolution: Tuple[int, int]  # (width, height)
    fps: float
    camera_id: Optional[str] = None
    
    def __post_init__(self):
        """Validate video source constraints."""
        # Resolution constraints
        width, height = self.resolution
        if not (640 <= width <= 1920 and 480 <= height <= 1080):
            raise ValueError("Resolution must be between (640,480) and (1920,1080)")
        
        # FPS constraint
        if self.fps <= 0:
            raise ValueError("FPS must be positive")


@dataclass  
class Frame:
    """A single video frame (in-memory only, never persisted)."""
    
    frame_number: int
    timestamp: datetime
    image: np.ndarray  # HxWxC BGR format
    source_id: str
    resolution: Tuple[int, int]  # (width, height)
    
    def __post_init__(self):
        """Validate frame constraints."""
        if self.image.dtype != np.uint8:
            raise ValueError("Frame image must be uint8 dtype")
        
        height, width = self.image.shape[:2]
        expected_width, expected_height = self.resolution
        if width != expected_width or height != expected_height:
            raise ValueError(f"Image shape {(width, height)} doesn't match resolution {self.resolution}")


@dataclass
class PersonDetection:
    """A detected person in a video frame."""
    
    detection_id: str
    frame_number: int
    timestamp: datetime
    bbox: BoundingBox
    confidence: float
    track_id: Optional[int] = None
    
    def __post_init__(self):
        """Validate person detection constraints."""
        if self.confidence < 0.3:
            raise ValueError("Person detection confidence must be >= 0.3")
        
        person_height = self.bbox.height
        if not (20 <= person_height <= 800):
            raise ValueError(f"Person height {person_height}px must be between 20-800px")
    
    @property
    def person_height_px(self) -> int:
        """Height of person in pixels."""
        return self.bbox.height
    
    @classmethod
    def create(cls, frame_number: int, timestamp: datetime, bbox: BoundingBox, 
               confidence: float, track_id: Optional[int] = None) -> 'PersonDetection':
        """Factory method to create PersonDetection with generated ID."""
        return cls(
            detection_id=str(uuid.uuid4()),
            frame_number=frame_number,
            timestamp=timestamp,
            bbox=bbox,
            confidence=confidence,
            track_id=track_id
        )


@dataclass
class HandRegion:
    """Hand region within a person detection."""
    
    person_detection_id: str
    hand_type: str  # "left", "right", "heuristic"
    bbox: BoundingBox
    confidence: float  # Pose estimation confidence
    keypoint_source: str  # "mediapipe" or "heuristic"
    
    def __post_init__(self):
        """Validate hand region constraints."""
        if self.hand_type not in ["left", "right", "heuristic"]:
            raise ValueError("Hand type must be 'left', 'right', or 'heuristic'")
        
        if self.keypoint_source not in ["mediapipe", "heuristic"]:
            raise ValueError("Keypoint source must be 'mediapipe' or 'heuristic'")
        
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Hand region confidence must be between 0.0 and 1.0")


@dataclass
class HeldObject:
    """Object detected within a hand region."""
    
    hand_region_id: str  # Reference to HandRegion
    bbox: BoundingBox
    objectness_score: float  # 0.0-1.0, empty hands = 0.0
    classification_label: Optional[str] = None  # "phone", "bag", "cup", "umbrella", "unusual", None
    classification_confidence: Optional[float] = None
    weirdness_score: Optional[float] = None  # 0.0-1.0, >0.7 = unusual
    embedding: Optional[np.ndarray] = None  # 960-dim feature vector for novelty detection
    
    def __post_init__(self):
        """Validate held object constraints."""
        if not (0.0 <= self.objectness_score <= 1.0):
            raise ValueError("Objectness score must be between 0.0 and 1.0")
        
        if self.classification_confidence is not None:
            if not (0.0 <= self.classification_confidence <= 1.0):
                raise ValueError("Classification confidence must be between 0.0 and 1.0")
        
        if self.weirdness_score is not None:
            if not (0.0 <= self.weirdness_score <= 1.0):
                raise ValueError("Weirdness score must be between 0.0 and 1.0")
        
        if self.classification_label is not None:
            valid_labels = ["phone", "bag", "cup", "umbrella", "unusual"]
            if self.classification_label not in valid_labels:
                raise ValueError(f"Classification label must be one of {valid_labels}")
    
    @property
    def is_unusual(self) -> bool:
        """Check if object is flagged as unusual (weirdness > 0.7)."""
        return self.weirdness_score is not None and self.weirdness_score > 0.7


@dataclass  
class DetectionEvent:
    """Logged occurrence of an unusual object detection."""
    
    event_id: str
    timestamp: datetime
    camera_id: str
    frame_number: int
    person_bbox: dict  # BoundingBox.to_dict()
    object_bbox: dict  # BoundingBox.to_dict()
    classification_label: str
    weirdness_score: float
    track_id: Optional[int] = None
    
    def __post_init__(self):
        """Validate detection event constraints."""
        if not (0.0 <= self.weirdness_score <= 1.0):
            raise ValueError("Weirdness score must be between 0.0 and 1.0")
        
        # Validate bbox dictionaries
        required_keys = {"x", "y", "width", "height"}
        if not (required_keys.issubset(self.person_bbox.keys()) and 
                required_keys.issubset(self.object_bbox.keys())):
            raise ValueError("Bounding box dictionaries must contain x, y, width, height")
    
    @classmethod
    def create(cls, timestamp: datetime, camera_id: str, frame_number: int,
               person_bbox: BoundingBox, object_bbox: BoundingBox, 
               classification_label: str, weirdness_score: float,
               track_id: Optional[int] = None) -> 'DetectionEvent':
        """Factory method to create DetectionEvent with generated ID."""
        return cls(
            event_id=str(uuid.uuid4()),
            timestamp=timestamp,
            camera_id=camera_id,
            frame_number=frame_number,
            person_bbox=person_bbox.to_dict(),
            object_bbox=object_bbox.to_dict(),
            classification_label=classification_label,
            weirdness_score=weirdness_score,
            track_id=track_id
        )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat(),
            "camera_id": self.camera_id,
            "frame_number": self.frame_number,
            "person_bbox": self.person_bbox,
            "object_bbox": self.object_bbox,
            "classification_label": self.classification_label,
            "weirdness_score": self.weirdness_score,
            "track_id": self.track_id
        }
