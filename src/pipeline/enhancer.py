"""Image enhancement module for hand crop processing.

Applies temporal median filtering and bicubic upscaling to improve
hand region quality for object detection and classification.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple, Dict
from collections import deque
import time

from ..models.entities import PersonDetection, HandRegion
from ..utils.logging import setup_logging

logger = setup_logging().logger


class Enhancer:
    """Image enhancer for hand crop processing."""
    
    def __init__(self, 
                 buffer_size: int = 5,
                 upscale_factor: int = 2,
                 target_size: Tuple[int, int] = (256, 256),
                 enable_temporal_filter: bool = True,
                 latency_budget_ms: float = 2.0):
        """Initialize image enhancer.
        
        Args:
            buffer_size: Number of frames to buffer for temporal filtering
            upscale_factor: Upscaling factor (2x = 128→256)
            target_size: Target size after enhancement
            enable_temporal_filter: Whether to apply temporal median filtering
            latency_budget_ms: Maximum processing time per hand crop in milliseconds
        """
        
        self.buffer_size = buffer_size
        self.upscale_factor = upscale_factor
        self.target_size = target_size
        self.enable_temporal_filter = enable_temporal_filter
        self.latency_budget_ms = latency_budget_ms
        
        # Frame buffers for temporal filtering (per hand region)
        self.hand_buffers: Dict[str, deque] = {}
        
        # Statistics
        self.total_enhancements = 0
        self.total_enhancement_time = 0.0
        self.timeout_count = 0
        self.temporal_filter_hits = 0
        
        logger.info(f"Enhancer initialized:")
        logger.info(f"  - Buffer size: {buffer_size} frames")
        logger.info(f"  - Upscale factor: {upscale_factor}x")
        logger.info(f"  - Target size: {target_size}")
        logger.info(f"  - Temporal filter: {enable_temporal_filter}")
        logger.info(f"  - Latency budget: {latency_budget_ms}ms")
    
    def enhance_hand_regions(self, 
                           detections: List[PersonDetection], 
                           frame_number: int) -> List[PersonDetection]:
        """Enhance hand regions for all person detections.
        
        Args:
            detections: List of person detections with hand crops
            frame_number: Current frame number for temporal tracking
            
        Returns:
            List[PersonDetection]: Detections with enhanced hand crops
        """
        
        if not detections:
            return []
        
        enhanced_detections = []
        
        for detection in detections:
            hand_regions = getattr(detection, 'hand_regions', [])
            
            enhanced_hand_regions = []
            
            for hand_region in hand_regions:
                try:
                    # Get original crop
                    crop_image = getattr(hand_region, 'crop_image', None)
                    crop_success = getattr(hand_region, 'crop_success', False)
                    
                    if crop_success and crop_image is not None:
                        # Enhance the crop
                        enhanced_crop = self.enhance_single_crop(
                            crop_image,
                            detection.detection_id,
                            hand_region.hand_type,
                            frame_number
                        )
                        
                        # Store enhanced crop
                        setattr(hand_region, 'enhanced_crop', enhanced_crop)
                        setattr(hand_region, 'enhanced_success', enhanced_crop is not None)
                    else:
                        setattr(hand_region, 'enhanced_crop', None)
                        setattr(hand_region, 'enhanced_success', False)
                    
                    enhanced_hand_regions.append(hand_region)
                    
                except Exception as e:
                    logger.error(f"Failed to enhance hand region {hand_region.hand_type}: {e}")
                    setattr(hand_region, 'enhanced_crop', None)
                    setattr(hand_region, 'enhanced_success', False)
                    enhanced_hand_regions.append(hand_region)
            
            # Update detection with enhanced hand regions
            setattr(detection, 'hand_regions', enhanced_hand_regions)
            enhanced_detections.append(detection)
        
        return enhanced_detections
    
    def enhance_single_crop(self, 
                          crop_image: np.ndarray,
                          person_id: str,
                          hand_type: str,
                          frame_number: int) -> Optional[np.ndarray]:
        """Enhance a single hand crop image.
        
        Args:
            crop_image: Input crop image (128x128x3)
            person_id: Person detection ID
            hand_type: Hand type ("left" or "right")
            frame_number: Current frame number
            
        Returns:
            Optional[np.ndarray]: Enhanced crop (256x256x3) or None if failed
        """
        
        start_time = time.time()
        
        try:
            # Create buffer key
            buffer_key = f"{person_id}_{hand_type}"
            
            # Initialize buffer if needed
            if buffer_key not in self.hand_buffers:
                self.hand_buffers[buffer_key] = deque(maxlen=self.buffer_size)
            
            buffer = self.hand_buffers[buffer_key]
            
            # Add current crop to buffer
            buffer.append({
                'image': crop_image.copy(),
                'frame_number': frame_number
            })
            
            # Apply temporal filtering if enabled and buffer is full
            filtered_crop = crop_image
            
            if self.enable_temporal_filter and len(buffer) >= self.buffer_size:
                filtered_crop = self.apply_temporal_filter(buffer)
                if filtered_crop is not None:
                    self.temporal_filter_hits += 1
                else:
                    filtered_crop = crop_image  # Fallback to original
            
            # Check latency budget
            elapsed_ms = (time.time() - start_time) * 1000
            if elapsed_ms > self.latency_budget_ms:
                self.timeout_count += 1
                logger.warning(f"Enhancement exceeded latency budget: {elapsed_ms:.2f}ms > {self.latency_budget_ms}ms")
                return self.simple_upscale(crop_image)
            
            # Apply bicubic upscaling
            enhanced_crop = self.apply_upscaling(filtered_crop)
            
            # Update statistics
            enhancement_time = time.time() - start_time
            self.total_enhancements += 1
            self.total_enhancement_time += enhancement_time
            
            # Final latency check
            total_elapsed_ms = enhancement_time * 1000
            if total_elapsed_ms > self.latency_budget_ms:
                self.timeout_count += 1
                logger.debug(f"Total enhancement time: {total_elapsed_ms:.2f}ms")
            
            return enhanced_crop
            
        except Exception as e:
            logger.error(f"Error in crop enhancement: {e}")
            # Fallback to simple upscaling
            return self.simple_upscale(crop_image)
    
    def apply_temporal_filter(self, buffer: deque) -> Optional[np.ndarray]:
        """Apply temporal median filter to reduce noise.
        
        Args:
            buffer: Buffer of recent crop images
            
        Returns:
            Optional[np.ndarray]: Filtered image or None if failed
        """
        
        try:
            # Stack images for median filtering
            images = [item['image'] for item in buffer]
            image_stack = np.stack(images, axis=0)
            
            # Apply median filter across temporal dimension
            filtered_image = np.median(image_stack, axis=0).astype(np.uint8)
            
            return filtered_image
            
        except Exception as e:
            logger.error(f"Temporal filtering failed: {e}")
            return None
    
    def apply_upscaling(self, crop_image: np.ndarray) -> np.ndarray:
        """Apply bicubic upscaling to crop image.
        
        Args:
            crop_image: Input crop image
            
        Returns:
            np.ndarray: Upscaled image
        """
        
        try:
            # Apply bicubic interpolation
            upscaled = cv2.resize(
                crop_image,
                self.target_size,
                interpolation=cv2.INTER_CUBIC
            )
            
            return upscaled
            
        except Exception as e:
            logger.error(f"Upscaling failed: {e}")
            # Fallback to linear interpolation
            return cv2.resize(
                crop_image,
                self.target_size,
                interpolation=cv2.INTER_LINEAR
            )
    
    def simple_upscale(self, crop_image: np.ndarray) -> np.ndarray:
        """Simple upscaling without temporal filtering (fast fallback).
        
        Args:
            crop_image: Input crop image
            
        Returns:
            np.ndarray: Upscaled image
        """
        
        return cv2.resize(
            crop_image,
            self.target_size,
            interpolation=cv2.INTER_LINEAR  # Faster than cubic
        )
    
    def cleanup_old_buffers(self, active_person_ids: List[str], max_age_frames: int = 100):
        """Clean up buffers for persons not seen recently.
        
        Args:
            active_person_ids: List of currently active person IDs
            max_age_frames: Maximum age in frames before cleanup
        """
        
        # Create active buffer keys
        active_keys = set()
        for person_id in active_person_ids:
            active_keys.add(f"{person_id}_left")
            active_keys.add(f"{person_id}_right")
        
        # Remove inactive buffers
        keys_to_remove = []
        for buffer_key in self.hand_buffers.keys():
            if buffer_key not in active_keys:
                keys_to_remove.append(buffer_key)
        
        for key in keys_to_remove:
            del self.hand_buffers[key]
        
        if keys_to_remove:
            logger.debug(f"Cleaned up {len(keys_to_remove)} inactive hand buffers")
    
    def get_stats(self) -> dict:
        """Get enhancement statistics.
        
        Returns:
            dict: Enhancement statistics
        """
        
        avg_enhancement_time = (
            self.total_enhancement_time / self.total_enhancements
            if self.total_enhancements > 0 else 0.0
        )
        
        temporal_filter_rate = (
            self.temporal_filter_hits / self.total_enhancements
            if self.total_enhancements > 0 else 0.0
        )
        
        timeout_rate = (
            self.timeout_count / self.total_enhancements
            if self.total_enhancements > 0 else 0.0
        )
        
        return {
            'total_enhancements': self.total_enhancements,
            'avg_enhancement_time_ms': avg_enhancement_time * 1000,
            'temporal_filter_hits': self.temporal_filter_hits,
            'temporal_filter_rate': temporal_filter_rate,
            'timeout_count': self.timeout_count,
            'timeout_rate': timeout_rate,
            'active_buffers': len(self.hand_buffers),
            'latency_budget_ms': self.latency_budget_ms
        }
    
    def reset_stats(self):
        """Reset enhancement statistics."""
        self.total_enhancements = 0
        self.total_enhancement_time = 0.0
        self.timeout_count = 0
        self.temporal_filter_hits = 0
        logger.info("Enhancement statistics reset")
    
    def clear_buffers(self):
        """Clear all temporal buffers."""
        self.hand_buffers.clear()
        logger.info("All temporal buffers cleared")


def benchmark_enhancer(enhancer: Enhancer,
                      test_data: List[Tuple[List[PersonDetection], int]],
                      num_runs: int = 10) -> dict:
    """Benchmark enhancer performance.
    
    Args:
        enhancer: Enhancer instance to benchmark
        test_data: List of (detections, frame_number) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Starting enhancer benchmark with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    total_enhancements = 0
    
    for run in range(num_runs):
        for detections, frame_number in test_data:
            result = enhancer.enhance_hand_regions(detections, frame_number)
            for detection in result:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    if getattr(hand_region, 'enhanced_success', False):
                        total_enhancements += 1
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = enhancer.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'total_enhancements': total_enhancements,
        'avg_enhancements_per_sample': total_enhancements / total_samples,
        'enhancer_stats': stats
    }
