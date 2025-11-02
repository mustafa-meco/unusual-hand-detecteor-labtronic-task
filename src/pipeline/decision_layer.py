"""Decision layer for detecting unusual objects and creating alert events.

Implements full novelty detection for Phase 5 (US3).
"""

import logging
import uuid
from datetime import datetime
from typing import List, Optional
import time

from ..models.entities import PersonDetection, HandRegion, HeldObject, DetectionEvent
from ..utils.logging import setup_logging
from .novelty_detector import NoveltyDetector

logger = setup_logging().logger


class DecisionLayer:
    """Decision layer for unusual object detection and event creation."""
    
    def __init__(self, 
                 weirdness_threshold: float = 0.7,
                 enable_event_creation: bool = True,
                 novelty_detector: Optional[NoveltyDetector] = None):
        """Initialize decision layer.
        
        Args:
            weirdness_threshold: Threshold for unusual object detection (0-1)
            enable_event_creation: Enable event creation (False for US2, True for US3)
            novelty_detector: NoveltyDetector instance (creates default if None)
        """
        
        self.weirdness_threshold = weirdness_threshold
        self.enable_event_creation = enable_event_creation
        
        # Initialize novelty detector
        if novelty_detector is None:
            self.novelty_detector = NoveltyDetector(
                weirdness_threshold=weirdness_threshold
            )
        else:
            self.novelty_detector = novelty_detector
        
        # Statistics
        self.total_evaluations = 0
        self.events_created = 0
        self.total_evaluation_time = 0.0
        
        logger.info(f"DecisionLayer initialized:")
        logger.info(f"  - Weirdness threshold: {weirdness_threshold}")
        logger.info(f"  - Event creation: {'ENABLED' if enable_event_creation else 'DISABLED'}")
        logger.info(f"  - Novelty detector: {'Loaded' if not self.novelty_detector.use_stub else 'Stub'}")
    
    def evaluate_detections(self, 
                           detections: List[PersonDetection],
                           frame_number: int,
                           timestamp: float) -> List[DetectionEvent]:
        """Evaluate detections and create events for unusual objects.
        
        Args:
            detections: List of person detections with classified objects
            frame_number: Current frame number
            timestamp: Frame timestamp
            
        Returns:
            List of DetectionEvents (empty if no unusual objects)
        """
        
        start_time = time.time()
        self.total_evaluations += 1
        
        if not self.enable_event_creation:
            # US2 mode - no event creation
            return []
        
        events = []
        
        # Process each detection
        for detection in detections:
            hand_regions = getattr(detection, 'hand_regions', [])
            
            for hand_region in hand_regions:
                held_object = getattr(hand_region, 'held_object', None)
                
                if held_object is not None:
                    # Compute weirdness score
                    weirdness_score = self.novelty_detector.compute_weirdness(held_object)
                    
                    # Check if unusual
                    if weirdness_score > self.weirdness_threshold:
                        # Create detection event
                        event = self.create_event(
                            detection=detection,
                            hand_region=hand_region,
                            held_object=held_object,
                            frame_number=frame_number,
                            timestamp=timestamp,
                            weirdness_score=weirdness_score
                        )
                        events.append(event)
                        self.events_created += 1
        
        # Update statistics
        self.total_evaluation_time += time.time() - start_time
        
        if events:
            logger.info(f"Frame {frame_number}: Created {len(events)} unusual object event(s)")
        
        return events
    
    def create_event(self,
                    detection: PersonDetection,
                    hand_region: HandRegion,
                    held_object: HeldObject,
                    frame_number: int,
                    timestamp: float,
                    weirdness_score: float) -> DetectionEvent:
        """Create a detection event for unusual object.
        
        Args:
            detection: Person detection with unusual object
            hand_region: Hand region containing object
            held_object: Held object with classification
            frame_number: Frame number where detected
            timestamp: Detection timestamp
            weirdness_score: Calculated weirdness score
            
        Returns:
            DetectionEvent
        """
        
        # Generate unique event ID
        event_id = str(uuid.uuid4())
        
        # ISO 8601 timestamp
        event_timestamp = datetime.fromtimestamp(timestamp).isoformat()
        
        # Serialize bounding boxes
        person_bbox_dict = {
            'x1': detection.bbox.x1,
            'y1': detection.bbox.y1,
            'x2': detection.bbox.x2,
            'y2': detection.bbox.y2,
            'confidence': detection.confidence
        }
        
        hand_bbox_dict = {
            'x1': hand_region.bbox.x1,
            'y1': hand_region.bbox.y1,
            'x2': hand_region.bbox.x2,
            'y2': hand_region.bbox.y2
        }
        
        object_bbox_dict = {
            'x1': held_object.bbox.x1,
            'y1': held_object.bbox.y1,
            'x2': held_object.bbox.x2,
            'y2': held_object.bbox.y2
        }
        
        # Create event
        event = DetectionEvent(
            event_id=event_id,
            timestamp=event_timestamp,
            frame_number=frame_number,
            person_bbox=person_bbox_dict,
            hand_bbox=hand_bbox_dict,
            object_bbox=object_bbox_dict,
            track_id=detection.track_id if detection.track_id is not None else "",
            object_label=getattr(held_object, 'classification_label', 'unknown'),
            classification_confidence=getattr(held_object, 'classification_confidence', 0.0),
            objectness_score=held_object.objectness_score,
            weirdness_score=weirdness_score
        )
        
        return event
    
    def get_stats(self) -> dict:
        """Get decision layer statistics.
        
        Returns:
            dict: Statistics
        """
        avg_time_ms = 0.0
        if self.total_evaluations > 0:
            avg_time_ms = (self.total_evaluation_time / self.total_evaluations) * 1000
        
        event_rate = 0.0
        if self.total_evaluations > 0:
            event_rate = self.events_created / self.total_evaluations
        
        novelty_stats = self.novelty_detector.get_stats()
        
        return {
            'total_evaluations': self.total_evaluations,
            'total_time': self.total_evaluation_time,
            'avg_time_ms': avg_time_ms,
            'events_created': self.events_created,
            'event_rate': event_rate,
            'threshold': self.weirdness_threshold,
            'event_creation_enabled': self.enable_event_creation,
            'novelty_detector': novelty_stats
        }
    
    def reset_stats(self):
        """Reset decision layer statistics."""
        self.total_evaluations = 0
        self.events_created = 0
        self.total_evaluation_time = 0.0
        self.novelty_detector.reset_stats()
        logger.info("Decision layer statistics reset")


def benchmark_decision_layer(decision_layer: DecisionLayer,
                             test_data: List[tuple],
                             num_runs: int = 10) -> dict:
    """Benchmark decision layer performance.
    
    Args:
        decision_layer: DecisionLayer instance
        test_data: List of (detections, frame_number, timestamp) tuples
        num_runs: Number of runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Benchmarking decision layer with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    total_evaluations = 0
    total_events = 0
    
    for run in range(num_runs):
        for detections, frame_num, ts in test_data:
            events = decision_layer.evaluate_detections(detections, frame_num, ts)
            total_evaluations += 1
            total_events += len(events)
    
    total_time = time.time() - start_time
    
    stats = decision_layer.get_stats()
    
    return {
        'total_samples': len(test_data) * num_runs,
        'total_time': total_time,
        'fps': (len(test_data) * num_runs) / total_time,
        'total_evaluations': total_evaluations,
        'total_events': total_events,
        'event_rate': total_events / max(1, total_evaluations),
        'decision_layer_stats': stats
    }
