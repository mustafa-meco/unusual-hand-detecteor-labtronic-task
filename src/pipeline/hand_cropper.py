"""Hand cropper module for extracting hand regions from frames.

Extracts hand regions based on wrist keypoints or heuristic regions,
applies expansion factors, and resizes to standard 128x128 format.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple
import time

from ..models.entities import Frame, PersonDetection, HandRegion, BoundingBox
from ..utils.logging import setup_logging
# from ..utils.metrics import get_metrics_tracker  # Optional for now

logger = setup_logging().logger


class HandCropper:
    """Extracts and processes hand regions from video frames."""
    
    def __init__(self, 
                 expansion_factor: float = 1.5,
                 target_size: Tuple[int, int] = (128, 128),
                 heuristic_width_ratio: float = 0.2):
        """Initialize hand cropper.
        
        Args:
            expansion_factor: Factor to expand hand regions beyond keypoints
            target_size: Target size for cropped hand regions (width, height)
            heuristic_width_ratio: Width ratio for heuristic hand regions
        """
        
        self.expansion_factor = expansion_factor
        self.target_size = target_size
        self.heuristic_width_ratio = heuristic_width_ratio
        
        # Statistics
        self.total_crops = 0
        self.total_crop_time = 0.0
        self.failed_crops = 0
        
        # Metrics tracking (optional)
        self.metrics = None  # get_metrics_tracker()  # Optional for now
        
        logger.info(f"HandCropper initialized:")
        logger.info(f"  - Expansion factor: {expansion_factor}")
        logger.info(f"  - Target size: {target_size}")
        logger.info(f"  - Heuristic width ratio: {heuristic_width_ratio}")
    
    def crop_hand_regions(self, 
                         detections: List[PersonDetection], 
                         frame: np.ndarray) -> List[PersonDetection]:
        """Crop hand regions for all person detections.
        
        Args:
            detections: List of person detections with hand regions
            frame: Input frame (HxWxC BGR format)
            
        Returns:
            List[PersonDetection]: Detections with hand crop data added
        """
        
        if not detections:
            return []
        
        start_time = time.time()
        
        updated_detections = []
        total_hand_regions = 0
        successful_crops = 0
        
        for detection in detections:
            # Get hand regions (added by PoseEstimator)
            hand_regions = getattr(detection, 'hand_regions', [])
            total_hand_regions += len(hand_regions)
            
            # Process each hand region
            processed_hand_regions = []
            
            for hand_region in hand_regions:
                try:
                    # Extract hand crop
                    hand_crop = self.extract_hand_crop(
                        frame, 
                        hand_region, 
                        detection.bbox
                    )
                    
                    if hand_crop is not None:
                        # Store crop data in hand region
                        setattr(hand_region, 'crop_image', hand_crop)
                        setattr(hand_region, 'crop_success', True)
                        successful_crops += 1
                    else:
                        setattr(hand_region, 'crop_image', None)
                        setattr(hand_region, 'crop_success', False)
                        self.failed_crops += 1
                    
                    processed_hand_regions.append(hand_region)
                    
                except Exception as e:
                    logger.error(f"Failed to crop hand region {hand_region.hand_type}: {e}")
                    setattr(hand_region, 'crop_image', None)
                    setattr(hand_region, 'crop_success', False)
                    processed_hand_regions.append(hand_region)
                    self.failed_crops += 1
            
            # Update detection with processed hand regions
            setattr(detection, 'hand_regions', processed_hand_regions)
            updated_detections.append(detection)
        
        # Update statistics
        crop_time = time.time() - start_time
        self.total_crops += total_hand_regions
        self.total_crop_time += crop_time
        
        # Log performance metrics
        if total_hand_regions > 0:
            avg_crop_time = (crop_time / total_hand_regions) * 1000  # Convert to ms
            success_rate = successful_crops / total_hand_regions
            
            logger.debug(f"Cropped {successful_crops}/{total_hand_regions} hand regions "
                       f"in {crop_time*1000:.1f}ms (avg: {avg_crop_time:.2f}ms/crop, "
                       f"success: {success_rate:.1%})")
            
            # Track metrics (optional)
            if self.metrics:
                self.metrics.record_latency('hand_cropper', crop_time)
        
        return updated_detections
    
    def extract_hand_crop(self, 
                         frame: np.ndarray, 
                         hand_region: HandRegion, 
                         person_bbox: BoundingBox) -> Optional[np.ndarray]:
        """Extract a single hand crop from the frame.
        
        Args:
            frame: Input frame
            hand_region: Hand region to extract
            person_bbox: Person bounding box for clipping
            
        Returns:
            Optional[np.ndarray]: Cropped hand image (128x128x3) or None if failed
        """
        
        if frame is None or frame.size == 0:
            logger.warning("Empty frame provided to hand cropper")
            return None
        
        frame_height, frame_width = frame.shape[:2]
        
        # Get hand bounding box
        hand_bbox = hand_region.bbox
        
        # Apply expansion factor
        expanded_bbox = self.apply_expansion(hand_bbox, self.expansion_factor)
        
        # Clip to person boundaries first
        clipped_bbox = self.clip_to_person(expanded_bbox, person_bbox)
        
        # Further clip to frame boundaries  
        final_bbox = self.clip_to_frame(clipped_bbox, frame_width, frame_height)
        
        # Validate final bounding box
        if final_bbox.width <= 0 or final_bbox.height <= 0:
            logger.warning(f"Invalid final bbox for {hand_region.hand_type} hand: {final_bbox}")
            return None
        
        # Extract crop
        try:
            crop = frame[
                final_bbox.y:final_bbox.y + final_bbox.height,
                final_bbox.x:final_bbox.x + final_bbox.width
            ]
            
            if crop.size == 0:
                logger.warning(f"Empty crop extracted for {hand_region.hand_type} hand")
                return None
            
            # Resize to target size
            resized_crop = cv2.resize(
                crop, 
                self.target_size, 
                interpolation=cv2.INTER_CUBIC
            )
            
            return resized_crop
            
        except Exception as e:
            logger.error(f"Error extracting hand crop: {e}")
            return None
    
    def apply_expansion(self, bbox: BoundingBox, factor: float) -> BoundingBox:
        """Apply expansion factor to bounding box.
        
        Args:
            bbox: Original bounding box
            factor: Expansion factor (e.g., 1.5 = 50% larger)
            
        Returns:
            BoundingBox: Expanded bounding box
        """
        
        # Calculate expansion amounts
        width_expansion = int((bbox.width * factor - bbox.width) / 2)
        height_expansion = int((bbox.height * factor - bbox.height) / 2)
        
        # Apply expansion
        expanded = BoundingBox(
            x=bbox.x - width_expansion,
            y=bbox.y - height_expansion,
            width=bbox.width + 2 * width_expansion,
            height=bbox.height + 2 * height_expansion
        )
        
        return expanded
    
    def clip_to_person(self, bbox: BoundingBox, person_bbox: BoundingBox) -> BoundingBox:
        """Clip hand bounding box to person boundaries.
        
        Args:
            bbox: Hand bounding box
            person_bbox: Person bounding box
            
        Returns:
            BoundingBox: Clipped bounding box
        """
        
        # Calculate intersection
        x1 = max(bbox.x, person_bbox.x)
        y1 = max(bbox.y, person_bbox.y)
        x2 = min(bbox.x + bbox.width, person_bbox.x + person_bbox.width)
        y2 = min(bbox.y + bbox.height, person_bbox.y + person_bbox.height)
        
        # Ensure valid bounds
        if x2 <= x1 or y2 <= y1:
            # No intersection, return minimal valid bbox within person
            return BoundingBox(
                x=person_bbox.x,
                y=person_bbox.y,
                width=min(32, person_bbox.width),  # Minimum size
                height=min(32, person_bbox.height)
            )
        
        return BoundingBox(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1
        )
    
    def clip_to_frame(self, bbox: BoundingBox, frame_width: int, frame_height: int) -> BoundingBox:
        """Clip bounding box to frame boundaries.
        
        Args:
            bbox: Bounding box to clip
            frame_width: Frame width
            frame_height: Frame height
            
        Returns:
            BoundingBox: Clipped bounding box
        """
        
        x1 = max(0, bbox.x)
        y1 = max(0, bbox.y)
        x2 = min(frame_width, bbox.x + bbox.width)
        y2 = min(frame_height, bbox.y + bbox.height)
        
        return BoundingBox(
            x=x1,
            y=y1,
            width=max(0, x2 - x1),
            height=max(0, y2 - y1)
        )
    
    def create_heuristic_crop_regions(self, person_bbox: BoundingBox) -> List[BoundingBox]:
        """Create heuristic hand crop regions when pose estimation fails.
        
        Args:
            person_bbox: Person bounding box
            
        Returns:
            List[BoundingBox]: Heuristic hand crop regions
        """
        
        person_width = person_bbox.width
        person_height = person_bbox.height
        
        # Hand region size (based on person width)
        hand_size = int(person_width * self.heuristic_width_ratio)
        hand_size = max(32, min(hand_size, 128))  # Clamp between 32-128 pixels
        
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
        
        return [left_hand_bbox, right_hand_bbox]
    
    def get_stats(self) -> dict:
        """Get hand cropping statistics.
        
        Returns:
            dict: Hand cropping statistics
        """
        
        avg_crop_time = (
            self.total_crop_time / self.total_crops 
            if self.total_crops > 0 else 0.0
        )
        
        success_rate = (
            (self.total_crops - self.failed_crops) / self.total_crops
            if self.total_crops > 0 else 0.0
        )
        
        return {
            'total_crops': self.total_crops,
            'failed_crops': self.failed_crops,
            'success_rate': success_rate,
            'total_crop_time': self.total_crop_time,
            'avg_crop_time': avg_crop_time,
            'target_size': self.target_size,
            'expansion_factor': self.expansion_factor
        }
    
    def reset_stats(self):
        """Reset cropping statistics."""
        self.total_crops = 0
        self.total_crop_time = 0.0
        self.failed_crops = 0
        logger.info("Hand cropper statistics reset")


def benchmark_hand_cropper(cropper: HandCropper, 
                          test_data: List[Tuple[List[PersonDetection], np.ndarray]], 
                          num_runs: int = 10) -> dict:
    """Benchmark hand cropper performance.
    
    Args:
        cropper: HandCropper instance to benchmark
        test_data: List of (detections, frame) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Starting hand cropper benchmark with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    total_hands = 0
    
    for run in range(num_runs):
        for detections, frame in test_data:
            result = cropper.crop_hand_regions(detections, frame)
            for detection in result:
                hand_regions = getattr(detection, 'hand_regions', [])
                total_hands += len(hand_regions)
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = cropper.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'total_hands': total_hands,
        'avg_hands_per_sample': total_hands / total_samples,
        'cropper_stats': stats
    }
