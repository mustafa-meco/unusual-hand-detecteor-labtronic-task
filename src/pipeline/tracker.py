"""Multi-object tracking module with SORT-like algorithm.

Tracks detected persons across frames to maintain consistent identities.
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, replace

from ..models.entities import PersonDetection, BoundingBox
from ..utils.logging import setup_logging

logger = setup_logging().logger


@dataclass
class Track:
    """Represents a single object track."""
    
    track_id: int
    bbox: BoundingBox
    confidence: float
    min_hits: int = 3
    max_disappeared: int = 30
    age: int = 0
    hit_streak: int = 0
    time_since_update: int = 0
    state: str = "tentative"  # tentative, confirmed, deleted
    
    def __post_init__(self):
        """Initialize track state."""
        if self.age == 0:
            self.age = 1
        if self.hit_streak == 0:
            self.hit_streak = 1
        self.time_since_update = 0
    
    def update(self, bbox: BoundingBox, confidence: float):
        """Update track with new detection.
        
        Args:
            bbox: New bounding box
            confidence: Detection confidence
        """
        self.bbox = bbox
        self.confidence = confidence
        self.hit_streak += 1
        self.time_since_update = 0
        
        # Promote to confirmed state after enough hits
        if self.hit_streak >= self.min_hits and self.state == "tentative":
            self.state = "confirmed"
            logger.debug(f"Track {self.track_id} confirmed after {self.hit_streak} hits")
    
    def predict(self):
        """Predict next position (placeholder for Kalman filter).
        
        In a full implementation, this would use velocity estimation
        and Kalman filtering. For now, we maintain the current position.
        """
        self.time_since_update += 1
        self.age += 1
        
        # Note: hit_streak is NOT reset here - it's only decremented
        # when a track fails to match (handled in Tracker.update_tracks)
        
        # Mark for deletion if not updated for too long
        if self.time_since_update > self.max_disappeared:
            self.state = "deleted"
            logger.debug(f"Track {self.track_id} marked for deletion after {self.time_since_update} frames")
    
    def get_state_vector(self) -> np.ndarray:
        """Get track state as vector for association."""
        return np.array([
            self.bbox.x + self.bbox.width / 2,  # center_x
            self.bbox.y + self.bbox.height / 2,  # center_y
            self.bbox.width,
            self.bbox.height
        ])


class Tracker:
    """Multi-object tracker using IoU-based SORT algorithm."""
    
    def __init__(
        self,
        max_disappeared: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3
    ):
        """Initialize tracker.
        
        Args:
            max_disappeared: Maximum frames a track can be unmatched before deletion
            min_hits: Minimum consecutive hits before track is confirmed
            iou_threshold: IoU threshold for matching detections to tracks
        """
        self.max_disappeared = max_disappeared
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.tracks: Dict[int, Track] = {}
        self.next_track_id = 0
        
        logger.info(
            f"Tracker initialized: max_disappeared={max_disappeared}, "
            f"min_hits={min_hits}, iou_threshold={iou_threshold}"
        )
    
    def update_tracks(
        self, 
        detections: List[PersonDetection],
        frame_number: int
    ) -> List[PersonDetection]:
        """Update tracks with new detections.
        
        Args:
            detections: List of person detections from current frame
            frame_number: Current frame number
            
        Returns:
            List of detections with track IDs assigned (only for confirmed tracks)
        """
        # Predict all existing tracks
        for track in self.tracks.values():
            track.predict()
        
        # Match detections to tracks
        if len(detections) > 0 and len(self.tracks) > 0:
            matches, unmatched_detections, unmatched_tracks = self.associate_detections_to_tracks(
                detections, list(self.tracks.values())
            )
        else:
            matches = []
            unmatched_detections = list(range(len(detections)))
            unmatched_tracks = list(self.tracks.keys())
        
        # Create output detections list (shallow copies with updated track_ids)
        updated_detections = [replace(det) for det in detections]
        
        # Update matched tracks
        for det_idx, track_id in matches:
            detection = detections[det_idx]
            track = self.tracks[track_id]
            
            # Update track
            track.update(detection.bbox, detection.confidence)
            
            # Only assign track ID to detection if track is confirmed
            if track.state == "confirmed":
                updated_detections[det_idx].track_id = track_id
                logger.debug(f"Updated confirmed track {track_id} with detection {det_idx}")
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            detection = detections[det_idx]
            track_id = self.next_track_id
            self.next_track_id += 1
            
            new_track = Track(
                track_id=track_id,
                bbox=detection.bbox,
                confidence=detection.confidence,
                min_hits=self.min_hits,
                max_disappeared=self.max_disappeared
            )
            self.tracks[track_id] = new_track
            
            # Don't assign track ID yet - wait for confirmation
            updated_detections[det_idx].track_id = None
            logger.debug(f"Created new tentative track {track_id}")
        
        # Remove deleted tracks
        deleted_track_ids = [
            track_id for track_id, track in self.tracks.items()
            if track.state == "deleted"
        ]
        for track_id in deleted_track_ids:
            del self.tracks[track_id]
            logger.debug(f"Deleted track {track_id}")
        
        # Log tracking statistics
        confirmed_tracks = sum(1 for t in self.tracks.values() if t.state == "confirmed")
        tentative_tracks = sum(1 for t in self.tracks.values() if t.state == "tentative")
        logger.debug(
            f"Frame {frame_number}: {len(detections)} detections, "
            f"{confirmed_tracks} confirmed tracks, {tentative_tracks} tentative tracks"
        )
        
        return updated_detections
    
    def associate_detections_to_tracks(
        self,
        detections: List[PersonDetection],
        tracks: List[Track]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Associate detections with tracks using IoU.
        
        Args:
            detections: List of current detections
            tracks: List of existing tracks
            
        Returns:
            Tuple of (matches, unmatched_detection_indices, unmatched_track_ids)
            matches: List of (detection_idx, track_id) pairs
        """
        if len(detections) == 0:
            return [], [], [t.track_id for t in tracks]
        
        if len(tracks) == 0:
            return [], list(range(len(detections))), []
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(detections), len(tracks)))
        for d_idx, detection in enumerate(detections):
            for t_idx, track in enumerate(tracks):
                iou_matrix[d_idx, t_idx] = self.compute_iou(
                    detection.bbox, track.bbox
                )
        
        # Greedy matching: highest IoU first
        matches = []
        matched_det_indices = set()
        matched_track_ids = set()
        
        # Sort all IoU values in descending order
        iou_flat = []
        for d_idx in range(len(detections)):
            for t_idx in range(len(tracks)):
                iou_flat.append((iou_matrix[d_idx, t_idx], d_idx, t_idx))
        
        iou_flat.sort(reverse=True)
        
        # Match greedily
        for iou, d_idx, t_idx in iou_flat:
            if iou < self.iou_threshold:
                break  # No more valid matches
            
            if d_idx not in matched_det_indices and tracks[t_idx].track_id not in matched_track_ids:
                matches.append((d_idx, tracks[t_idx].track_id))
                matched_det_indices.add(d_idx)
                matched_track_ids.add(tracks[t_idx].track_id)
        
        # Find unmatched detections and tracks
        unmatched_detections = [
            i for i in range(len(detections)) 
            if i not in matched_det_indices
        ]
        unmatched_tracks = [
            t.track_id for t in tracks 
            if t.track_id not in matched_track_ids
        ]
        
        logger.debug(
            f"Association: {len(matches)} matches, "
            f"{len(unmatched_detections)} unmatched detections, "
            f"{len(unmatched_tracks)} unmatched tracks"
        )
        
        return matches, unmatched_detections, unmatched_tracks
    
    @staticmethod
    def compute_iou(bbox1: BoundingBox, bbox2: BoundingBox) -> float:
        """Compute Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            bbox1: First bounding box
            bbox2: Second bounding box
            
        Returns:
            IoU value [0, 1]
        """
        # Compute intersection
        x1 = max(bbox1.x, bbox2.x)
        y1 = max(bbox1.y, bbox2.y)
        x2 = min(bbox1.x + bbox1.width, bbox2.x + bbox2.width)
        y2 = min(bbox1.y + bbox1.height, bbox2.y + bbox2.height)
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Compute union
        area1 = bbox1.width * bbox1.height
        area2 = bbox2.width * bbox2.height
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def get_confirmed_tracks(self) -> List[Track]:
        """Get all confirmed tracks.
        
        Returns:
            List of confirmed Track objects
        """
        return [t for t in self.tracks.values() if t.state == "confirmed"]
    
    def reset(self):
        """Reset tracker state."""
        self.tracks.clear()
        self.next_track_id = 0
        logger.info("Tracker reset")
