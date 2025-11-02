"""Pose estimation module using MediaPipe for hand localization.

Estimates pose keypoints to identify wrist locations for hand region extraction.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple
import time

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    mp = None

from ..models.entities import Frame, PersonDetection, HandRegion, BoundingBox
from ..utils.logging import setup_logging

logger = setup_logging().logger


class PoseEstimator:
    """MediaPipe-based pose estimator for hand localization."""
    
    # MediaPipe pose keypoint indices
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    
    def __init__(self, 
                 confidence_threshold: float = 0.5,
                 hand_region_expansion: float = 1.5,
                 enable_segmentation: bool = False):
        """Initialize pose estimator.
        
        Args:
            confidence_threshold: Minimum pose confidence for keypoint extraction
            hand_region_expansion: Expansion factor for hand regions
            enable_segmentation: Whether to enable pose segmentation
        """
        
        if not MEDIAPIPE_AVAILABLE:
            raise RuntimeError("MediaPipe not available. Please install mediapipe package.")
        
        self.confidence_threshold = confidence_threshold
        self.hand_region_expansion = hand_region_expansion
        self.enable_segmentation = enable_segmentation
        
        # Initialize MediaPipe pose
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # Balance between speed and accuracy
            enable_segmentation=enable_segmentation,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Statistics
        self.pose_count = 0
        self.hands_detected = 0
        self.total_inference_time = 0.0
        
        logger.info(f"PoseEstimator initialized:")
        logger.info(f"  - Confidence threshold: {confidence_threshold}")
        logger.info(f"  - Hand expansion factor: {hand_region_expansion}")
        logger.info(f"  - Segmentation enabled: {enable_segmentation}")
    
    def extract_person_crop(self, frame: Frame, person: PersonDetection) -> np.ndarray:
        """Extract person region from frame.
        
        Args:
            frame: Input frame
            person: Person detection
            
        Returns:
            np.ndarray: Cropped person region
        """
        bbox = person.bbox
        
        # Clip bounding box to frame boundaries
        x1 = max(0, bbox.x)
        y1 = max(0, bbox.y)
        x2 = min(frame.resolution[0], bbox.x + bbox.width)
        y2 = min(frame.resolution[1], bbox.y + bbox.height)
        
        # Extract crop
        person_crop = frame.image[y1:y2, x1:x2]
        
        return person_crop
    
    def keypoint_to_bbox_coords(self, 
                               keypoint, 
                               crop_width: int, 
                               crop_height: int,
                               person_bbox: BoundingBox) -> Tuple[int, int]:
        """Convert normalized keypoint to bounding box coordinates.
        
        Args:
            keypoint: MediaPipe keypoint
            crop_width: Width of person crop
            crop_height: Height of person crop
            person_bbox: Person bounding box in frame coordinates
            
        Returns:
            Tuple[int, int]: (x, y) coordinates in frame space
        """
        # Convert from normalized coordinates to crop coordinates
        crop_x = int(keypoint.x * crop_width)
        crop_y = int(keypoint.y * crop_height)
        
        # Convert to frame coordinates
        frame_x = person_bbox.x + crop_x
        frame_y = person_bbox.y + crop_y
        
        return frame_x, frame_y
    
    def create_hand_region_from_keypoint(self, 
                                       keypoint,
                                       crop_width: int,
                                       crop_height: int,
                                       person_bbox: BoundingBox,
                                       hand_type: str) -> HandRegion:
        """Create hand region from wrist keypoint.
        
        Args:
            keypoint: Wrist keypoint
            crop_width: Width of person crop
            crop_height: Height of person crop
            person_bbox: Person bounding box
            hand_type: "left" or "right"
            
        Returns:
            HandRegion: Hand region with bounding box
        """
        # Get keypoint coordinates in frame space
        center_x, center_y = self.keypoint_to_bbox_coords(
            keypoint, crop_width, crop_height, person_bbox
        )
        
        # Calculate hand region size based on person size
        person_width = person_bbox.width
        person_height = person_bbox.height
        
        # Base hand size as proportion of person size
        base_hand_size = min(person_width * 0.15, person_height * 0.08)
        
        # Apply expansion factor
        hand_size = int(base_hand_size * self.hand_region_expansion)
        
        # Ensure minimum size
        hand_size = max(hand_size, 40)
        
        # Create bounding box centered on wrist
        hand_bbox = BoundingBox(
            x=center_x - hand_size // 2,
            y=center_y - hand_size // 2,
            width=hand_size,
            height=hand_size
        )
        
        # Clip to person bbox boundaries
        clipped_bbox = hand_bbox.clip(
            person_bbox.x + person_bbox.width,
            person_bbox.y + person_bbox.height
        )
        
        # Further clip to ensure within person region
        clipped_bbox.x = max(clipped_bbox.x, person_bbox.x)
        clipped_bbox.y = max(clipped_bbox.y, person_bbox.y)
        
        return HandRegion(
            person_detection_id="",  # Will be set by caller
            hand_type=hand_type,
            bbox=clipped_bbox,
            confidence=keypoint.visibility,
            keypoint_source="mediapipe"
        )
    
    def create_heuristic_hand_regions(self, person_bbox: BoundingBox) -> List[HandRegion]:
        """Create heuristic hand regions when pose estimation fails.
        
        Args:
            person_bbox: Person bounding box
            
        Returns:
            List[HandRegion]: Heuristic hand regions
        """
        # Use lower 30% of person bbox as specified
        person_width = person_bbox.width
        person_height = person_bbox.height
        
        # Hand region size (20% of person width as mentioned in hand cropper)
        hand_size = int(person_width * 0.2)
        
        # Position hands in lower 30% of person
        lower_region_start = person_bbox.y + int(person_height * 0.7)
        hand_y = lower_region_start + (person_height - lower_region_start) // 2 - hand_size // 2
        
        # Left hand (person's left, image right)
        left_hand_x = person_bbox.x + int(person_width * 0.7) - hand_size // 2
        left_hand_bbox = BoundingBox(
            x=left_hand_x,
            y=hand_y,
            width=hand_size,
            height=hand_size
        )
        
        # Right hand (person's right, image left)
        right_hand_x = person_bbox.x + int(person_width * 0.3) - hand_size // 2
        right_hand_bbox = BoundingBox(
            x=right_hand_x,
            y=hand_y,
            width=hand_size,
            height=hand_size
        )
        
        # Clip to person boundaries
        left_hand_bbox = left_hand_bbox.clip(
            person_bbox.x + person_bbox.width,
            person_bbox.y + person_bbox.height
        )
        right_hand_bbox = right_hand_bbox.clip(
            person_bbox.x + person_bbox.width,
            person_bbox.y + person_bbox.height
        )
        
        hand_regions = []
        
        # Only add regions that are valid (within person bbox)
        if (left_hand_bbox.x >= person_bbox.x and 
            left_hand_bbox.y >= person_bbox.y):
            hand_regions.append(HandRegion(
                person_detection_id="",  # Will be set by caller  
                hand_type="left",
                bbox=left_hand_bbox,
                confidence=0.3,  # Low confidence for heuristic
                keypoint_source="heuristic"
            ))
        
        if (right_hand_bbox.x >= person_bbox.x and 
            right_hand_bbox.y >= person_bbox.y):
            hand_regions.append(HandRegion(
                person_detection_id="",  # Will be set by caller
                hand_type="right", 
                bbox=right_hand_bbox,
                confidence=0.3,  # Low confidence for heuristic
                keypoint_source="heuristic"
            ))
        
        return hand_regions
    
    def estimate_hands(self, person: PersonDetection, frame: Frame) -> List[HandRegion]:
        """Estimate hand regions for a person.
        
        Args:
            person: Person detection
            frame: Input frame
            
        Returns:
            List[HandRegion]: Detected hand regions
        """
        
        start_time = time.time()
        
        try:
            # Extract person crop
            person_crop = self.extract_person_crop(frame, person)
            
            if person_crop.size == 0:
                logger.warning(f"Empty person crop for person {person.detection_id}")
                return self.create_heuristic_hand_regions(person.bbox)
            
            crop_height, crop_width = person_crop.shape[:2]
            
            # Convert BGR to RGB for MediaPipe
            rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            
            # Run pose estimation
            results = self.pose.process(rgb_crop)
            
            hand_regions = []
            
            if results.pose_landmarks and results.pose_landmarks.landmark:
                landmarks = results.pose_landmarks.landmark
                
                # Check overall pose confidence
                # MediaPipe doesn't provide overall confidence, use visibility of key points
                key_landmarks = [landmarks[self.LEFT_SHOULDER], landmarks[self.RIGHT_SHOULDER]]
                avg_visibility = sum(lm.visibility for lm in key_landmarks) / len(key_landmarks)
                
                if avg_visibility >= self.confidence_threshold:
                    # Extract wrist keypoints
                    left_wrist = landmarks[self.LEFT_WRIST]
                    right_wrist = landmarks[self.RIGHT_WRIST]
                    
                    # Create hand regions from wrists if visible enough
                    if left_wrist.visibility >= self.confidence_threshold:
                        left_hand = self.create_hand_region_from_keypoint(
                            left_wrist, crop_width, crop_height, person.bbox, "left"
                        )
                        hand_regions.append(left_hand)
                    
                    if right_wrist.visibility >= self.confidence_threshold:
                        right_hand = self.create_hand_region_from_keypoint(
                            right_wrist, crop_width, crop_height, person.bbox, "right"
                        )
                        hand_regions.append(right_hand)
                    
                    if hand_regions:
                        logger.debug(f"Pose-based hands detected: {len(hand_regions)}")
                        self.hands_detected += len(hand_regions)
                    else:
                        # Keypoints not confident enough, use heuristic
                        hand_regions = self.create_heuristic_hand_regions(person.bbox)
                        logger.debug("Using heuristic hand regions (low keypoint confidence)")
                else:
                    # Overall pose confidence too low, use heuristic
                    hand_regions = self.create_heuristic_hand_regions(person.bbox)
                    logger.debug("Using heuristic hand regions (low pose confidence)")
            else:
                # No pose detected, use heuristic
                hand_regions = self.create_heuristic_hand_regions(person.bbox)
                logger.debug("Using heuristic hand regions (no pose detected)")
            
            # Update statistics
            inference_time = time.time() - start_time
            self.total_inference_time += inference_time
            self.pose_count += 1
            
            return hand_regions
            
        except Exception as e:
            logger.error(f"Error in pose estimation: {e}")
            # Fallback to heuristic regions
            return self.create_heuristic_hand_regions(person.bbox)
    
    def get_stats(self) -> dict:
        """Get pose estimation statistics.
        
        Returns:
            dict: Pose estimation statistics
        """
        avg_inference_time = (
            self.total_inference_time / self.pose_count 
            if self.pose_count > 0 else 0.0
        )
        
        hands_per_person = (
            self.hands_detected / self.pose_count
            if self.pose_count > 0 else 0.0
        )
        
        return {
            'total_poses_processed': self.pose_count,
            'total_hands_detected': self.hands_detected,
            'total_inference_time': self.total_inference_time,
            'average_inference_time': avg_inference_time,
            'average_fps': 1.0 / avg_inference_time if avg_inference_time > 0 else 0.0,
            'hands_per_person': hands_per_person,
            'confidence_threshold': self.confidence_threshold
        }
    
    def reset_stats(self):
        """Reset pose estimation statistics."""
        self.pose_count = 0
        self.hands_detected = 0
        self.total_inference_time = 0.0
        logger.info("Pose estimator statistics reset")
    
    def process_detections(self, detections: List[PersonDetection], frame: Frame) -> List[PersonDetection]:
        """Process multiple person detections to add hand regions.
        
        Args:
            detections: List of person detections
            frame: Input frame object
            
        Returns:
            List[PersonDetection]: Detections with hand regions added
        """
        
        if not detections:
            return []
        
        updated_detections = []
        
        for detection in detections:
            try:
                # Get hand regions for this person
                hand_regions = self.estimate_hands(detection, frame)
                
                # Set person_detection_id for each hand region
                for hand_region in hand_regions:
                    hand_region.person_detection_id = detection.detection_id
                
                # Store hand regions as an attribute
                # Note: This should be properly integrated into the data model
                setattr(detection, 'hand_regions', hand_regions)
                
                updated_detections.append(detection)
                
            except Exception as e:
                logger.error(f"Failed to process detection {detection.detection_id}: {e}")
                # Add detection without hand regions
                setattr(detection, 'hand_regions', [])
                updated_detections.append(detection)
        
        return updated_detections
    
    def close(self):
        """Clean up MediaPipe resources."""
        if hasattr(self, 'pose') and self.pose:
            self.pose.close()
        logger.info("PoseEstimator closed")
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        if hasattr(self, 'pose'):
            self.close()


def create_pose_estimator(confidence: float = 0.5) -> PoseEstimator:
    """Create a pose estimator with default settings.
    
    Args:
        confidence: Pose confidence threshold
        
    Returns:
        PoseEstimator: Configured pose estimator
    """
    return PoseEstimator(
        confidence_threshold=confidence,
        hand_region_expansion=1.5,
        enable_segmentation=False
    )


def benchmark_pose_estimator(estimator: PoseEstimator, 
                           test_data: List[Tuple[PersonDetection, Frame]], 
                           num_runs: int = 10) -> dict:
    """Benchmark pose estimator performance.
    
    Args:
        estimator: PoseEstimator instance
        test_data: List of (person, frame) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    if not test_data:
        return {"error": "No test data provided"}
    
    logger.info(f"Benchmarking pose estimator with {len(test_data)} samples, {num_runs} runs each")
    
    # Warm up
    for person, frame in test_data[:2]:
        estimator.estimate_hands(person, frame)
    
    # Reset stats before benchmark
    estimator.reset_stats()
    
    # Run benchmark
    start_time = time.time()
    total_hands = 0
    
    for run in range(num_runs):
        for person, frame in test_data:
            hand_regions = estimator.estimate_hands(person, frame)
            total_hands += len(hand_regions)
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = estimator.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'total_hands': total_hands,
        'avg_hands_per_person': total_hands / total_samples,
        'estimator_stats': stats
    }
