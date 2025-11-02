"""
Hand Analyzer - Classical Computer Vision Object Detection

This module implements hand region analysis to determine if a hand is holding an object
using classical computer vision techniques (histograms, contours, image moments).

Feature 002: Hand Region Object Detection
Constitution: Principle VIII - Hand Region Object Analysis (Classical Vision Priority)
"""

import os
import yaml
import numpy as np
import cv2
from typing import Tuple, Dict, Optional, Any
from pathlib import Path

from .hand_analysis_result import HandAnalysisResult, validate_result


class HandAnalysisConfig:
    """Configuration loader and validator for hand analysis module."""
    
    def __init__(self, config_path: str = 'configs/hand_analysis.yaml'):
        """
        Load and validate configuration from YAML file.
        
        Args:
            config_path: Path to configuration YAML file
            
        Raises:
            FileNotFoundError: If config file not found
            ValueError: If configuration invalid
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self._validate()
    
    def _validate(self):
        """Validate configuration constraints."""
        hand_config = self.config.get('hand_analysis', {})
        
        # Validate decision weights sum to 1.0
        decision = hand_config.get('decision', {})
        weights_sum = (decision.get('hist_weight', 0) + 
                      decision.get('contour_weight', 0) + 
                      decision.get('moment_weight', 0))
        if abs(weights_sum - 1.0) > 0.001:
            raise ValueError(f"Decision weights must sum to 1.0, got {weights_sum}")
        
        # Validate YCrCb bounds
        skin_seg = hand_config.get('skin_segmentation', {})
        lower = skin_seg.get('ycrcb_lower', [])
        upper = skin_seg.get('ycrcb_upper', [])
        
        if len(lower) != 3 or len(upper) != 3:
            raise ValueError("YCrCb thresholds must have 3 values (Y, Cr, Cb)")
        
        for i in range(3):
            if not (0 <= lower[i] <= 255 and 0 <= upper[i] <= 255):
                raise ValueError(f"YCrCb values must be in [0, 255], got lower={lower}, upper={upper}")
            if lower[i] >= upper[i]:
                raise ValueError(f"Lower bound must be < upper bound at index {i}: {lower[i]} >= {upper[i]}")
        
        # Validate positive thresholds
        if decision.get('combined_score_threshold', 0) <= 0:
            raise ValueError("Combined score threshold must be positive")
        
        preproc = hand_config.get('preprocessing', {})
        if preproc.get('blur_threshold', 0) <= 0:
            raise ValueError("Blur threshold must be positive")
        if preproc.get('min_resolution', 0) <= 0:
            raise ValueError("Min resolution must be positive")
    
    def get_skin_thresholds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get YCrCb skin segmentation thresholds."""
        skin_seg = self.config['hand_analysis']['skin_segmentation']
        lower = np.array(skin_seg['ycrcb_lower'], dtype=np.uint8)
        upper = np.array(skin_seg['ycrcb_upper'], dtype=np.uint8)
        return lower, upper
    
    def get_decision_weights(self) -> Dict[str, float]:
        """Get metric fusion weights and threshold."""
        decision = self.config['hand_analysis']['decision']
        return {
            'hist_weight': decision['hist_weight'],
            'contour_weight': decision['contour_weight'],
            'moment_weight': decision['moment_weight'],
            'threshold': decision['combined_score_threshold']
        }
    
    def get_preprocessing_params(self) -> Dict[str, Any]:
        """Get preprocessing parameters."""
        return self.config['hand_analysis']['preprocessing']
    
    def get_baselines(self) -> Dict[str, Any]:
        """Get empty hand baseline statistics."""
        return self.config['hand_analysis']['baselines']
    
    def get_debug_config(self) -> Dict[str, Any]:
        """Get debug visualization configuration."""
        return self.config['hand_analysis']['debug']
    
    def get_contour_detection_params(self) -> Dict[str, Any]:
        """Get contour detection parameters."""
        return self.config['hand_analysis']['contour_detection']


class SkinToneBaseline:
    """Skin tone histogram baseline for comparison."""
    
    def __init__(self, histogram_path: Optional[str] = None, 
                 fallback_config: Optional[Dict] = None):
        """
        Load skin tone baseline histogram.
        
        Args:
            histogram_path: Path to .npy file with reference histogram
            fallback_config: Config dict to use if histogram file missing
        """
        self.histogram = None
        
        if histogram_path and os.path.exists(histogram_path):
            # Load from file
            self.histogram = np.load(histogram_path)
            
            # Validate normalization
            hist_sum = np.sum(self.histogram)
            if not np.isclose(hist_sum, 1.0, atol=0.01):
                print(f"Warning: Histogram not normalized (sum={hist_sum:.4f}), normalizing...")
                self.histogram = self.histogram / hist_sum
        else:
            # Use fallback (will be computed on-the-fly during analysis)
            if histogram_path:
                print(f"Warning: Histogram file not found: {histogram_path}")
                print("Using default skin tone model from configuration")
            self.histogram = None
    
    def get_histogram(self) -> Optional[np.ndarray]:
        """Get reference histogram if available."""
        return self.histogram


class EmptyHandBaseline:
    """Empty hand shape statistics baseline."""
    
    def __init__(self, stats_path: Optional[str] = None, 
                 fallback_config: Optional[Dict] = None):
        """
        Load empty hand baseline statistics.
        
        Args:
            stats_path: Path to JSON file with baseline stats
            fallback_config: Config dict to use if stats file missing
        """
        if stats_path and os.path.exists(stats_path):
            # Load from file
            import json
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            
            # Handle nested structure from baseline generator
            self.contour_complexity_mean = stats['contour_complexity']['mean']
            self.contour_complexity_std = stats['contour_complexity']['std']
            self.hu_moments_mean = np.array(stats['hu_moments']['mean'])
            self.hu_moments_std = np.array(stats['hu_moments']['std'])
        elif fallback_config:
            # Use config defaults
            if stats_path:
                print(f"Warning: Stats file not found: {stats_path}")
                print("Using default baselines from configuration")
            
            self.contour_complexity_mean = fallback_config['contour_complexity_mean']
            self.contour_complexity_std = fallback_config['contour_complexity_std']
            self.hu_moments_mean = np.array(fallback_config['hu_moments_mean'])
            self.hu_moments_std = np.array(fallback_config['hu_moments_std'])
        else:
            raise ValueError("Must provide either stats_path or fallback_config")
    
    def get_contour_stats(self) -> Tuple[float, float]:
        """Get contour complexity mean and std."""
        return self.contour_complexity_mean, self.contour_complexity_std
    
    def get_moment_stats(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get Hu moments mean and std vectors."""
        return self.hu_moments_mean, self.hu_moments_std


class HandAnalyzer:
    """
    Hand region object detection analyzer using classical computer vision.
    
    This class implements a three-metric fusion system:
    1. Histogram difference (color deviation from skin tone)
    2. Contour complexity (shape irregularity)
    3. Hu moment deviation (shape difference from empty hand)
    
    Performance: Target <100ms per hand region (typical: 5-15ms)
    Accuracy: ≥80% TPR, ≤10% FPR on validation dataset
    """
    
    def __init__(self, config_path: str = 'configs/hand_analysis.yaml', 
                 debug: bool = False):
        """
        Initialize hand analyzer.
        
        Args:
            config_path: Path to configuration YAML file
            debug: Enable debug visualization mode
            
        Raises:
            FileNotFoundError: If config file not found
            ValueError: If configuration invalid
        """
        # Load configuration
        self.config = HandAnalysisConfig(config_path)
        self.debug = debug
        
        # Load baselines
        project_root = Path(__file__).parent.parent.parent
        hist_path = project_root / 'data' / 'baselines' / 'skin_tone_histogram.npy'
        stats_path = project_root / 'data' / 'baselines' / 'empty_hand_stats.json'
        
        baseline_config = self.config.get_baselines()
        self.skin_baseline = SkinToneBaseline(
            histogram_path=str(hist_path) if hist_path.exists() else None,
            fallback_config=baseline_config
        )
        self.empty_hand_baseline = EmptyHandBaseline(
            stats_path=str(stats_path) if stats_path.exists() else None,
            fallback_config=baseline_config
        )
        
        # Get configuration parameters
        self.skin_lower, self.skin_upper = self.config.get_skin_thresholds()
        self.decision_weights = self.config.get_decision_weights()
        self.preproc_params = self.config.get_preprocessing_params()
        self.contour_params = self.config.get_contour_detection_params()
        self.debug_config = self.config.get_debug_config()
        
        # Override debug from constructor
        if debug:
            self.debug_config['enabled'] = True
    
    def analyze(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> HandAnalysisResult:
        """
        Analyze hand region to determine if holding an object.
        
        Args:
            frame: Full video frame in BGR color space (H, W, 3)
            bbox: Hand bounding box (x, y, width, height) in pixels
            
        Returns:
            HandAnalysisResult with detection decision, confidence, metrics, debug image
            
        Raises:
            ValueError: If inputs are invalid
        """
        from ..utils.preprocessing import (
            crop_hand_region,
            resize_if_needed,
            detect_blur,
            apply_clahe,
            detect_extreme_lighting
        )
        
        # Input validation
        self._validate_inputs(frame, bbox)
        
        # Extract hand crop
        hand_crop = crop_hand_region(frame, bbox)
        x, y, w, h = bbox
        original_resolution = min(w, h)
        
        # Detect blur
        blur_score = detect_blur(hand_crop)
        
        # Detect lighting conditions and apply CLAHE if needed
        lighting = detect_extreme_lighting(hand_crop)
        if lighting in ["dark", "bright"]:
            hand_crop = apply_clahe(
                hand_crop, 
                clip_limit=self.preproc_params['clahe_clip_limit']
            )
        
        # Resize if needed
        hand_crop, was_resized = resize_if_needed(
            hand_crop,
            upscale_threshold=self.preproc_params['upscale_threshold']
        )
        
        # Segment skin
        skin_mask = self._segment_skin(hand_crop)
        
        # Compute metrics (pass original_resolution for adaptive processing)
        hist_diff = self._compute_hist_diff(hand_crop, skin_mask, original_resolution)
        contour_complexity, contours = self._compute_contour_complexity(skin_mask, hand_crop.shape)
        moment_deviation = self._compute_moment_deviation(hand_crop)
        
        # Fuse metrics and make decision
        confidence, is_holding_object = self._fuse_metrics(
            hist_diff, 
            contour_complexity, 
            moment_deviation
        )
        
        # Apply resolution penalty if low-res (US2: Low-Resolution Handling)
        if original_resolution < self.preproc_params['upscale_threshold']:
            confidence *= 0.5
            
            # Log warning for extremely low resolution
            if original_resolution < self.preproc_params['min_resolution']:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(
                    f"Hand region below minimum effective size: {original_resolution}px "
                    f"(minimum: {self.preproc_params['min_resolution']}px). "
                    f"Results may be unreliable."
                )
        
        # Build metrics dict
        metrics = {
            'histogram_diff': hist_diff,
            'contour_complexity': contour_complexity,
            'moment_deviation': moment_deviation,
            'resolution': original_resolution,
            'blur_score': blur_score,
            'lighting': lighting,
            'was_resized': was_resized
        }
        
        # Generate debug visualization if enabled
        debug_image = None
        if self.debug_config['enabled']:
            from ..utils.visualization import create_debug_visualization
            
            # Create temporary result for visualization
            temp_result = HandAnalysisResult(
                is_holding_object=is_holding_object,
                confidence=confidence,
                metrics=metrics,
                debug_image=None
            )
            
            debug_image = create_debug_visualization(
                hand_crop=hand_crop,
                skin_mask=skin_mask,
                contours=contours,
                result=temp_result,
                quadrant_size=128
            )
            
            # Optionally save to disk
            if self.debug_config.get('save_frames', False):
                import time
                output_dir = self.debug_config.get('output_dir', 'debug_output/hand_analysis')
                os.makedirs(output_dir, exist_ok=True)
                timestamp = int(time.time() * 1000)
                output_path = os.path.join(output_dir, f'hand_{timestamp}.jpg')
                from ..utils.visualization import save_debug_visualization
                save_debug_visualization(debug_image, output_path)
        
        # Create result
        result = HandAnalysisResult(
            is_holding_object=is_holding_object,
            confidence=confidence,
            metrics=metrics,
            debug_image=debug_image
        )
        
        # Validate result before returning
        validate_result(result)
        
        return result
    
    def _segment_skin(self, hand_crop: np.ndarray) -> np.ndarray:
        """
        Segment skin region in hand crop (T011).
        
        Args:
            hand_crop: BGR hand region
            
        Returns:
            Binary skin mask (uint8)
        """
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2YCrCb)
        
        # Apply thresholding
        skin_mask = cv2.inRange(ycrcb, self.skin_lower, self.skin_upper)
        
        # Apply morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        return skin_mask
    
    def _compute_hist_diff(self, hand_crop: np.ndarray, skin_mask: np.ndarray, 
                          resolution: int = 100) -> float:
        """
        Compute histogram difference from baseline (T012, enhanced in T020).
        
        For low-resolution inputs (<30px), uses coarser histogram bins and
        Gaussian smoothing to improve robustness to noise and artifacts.
        
        Args:
            hand_crop: BGR hand region
            skin_mask: Binary skin mask (optional, can be None)
            resolution: Original resolution (min dimension) for adaptive processing
            
        Returns:
            Histogram difference in [0.0, 1.0]
        """
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2YCrCb)
        
        # Adaptive bin count for low-resolution inputs (US2)
        # Use coarser bins (16 instead of 32) for <30px to reduce noise sensitivity
        bins_per_channel = 16 if resolution < 30 else 32
        
        # Compute histogram
        hist = cv2.calcHist(
            [ycrcb],
            [0, 1, 2],  # Y, Cr, Cb channels
            skin_mask if skin_mask is not None else None,
            [bins_per_channel, bins_per_channel, bins_per_channel],
            [0, 256, 0, 256, 0, 256]
        )
        
        # Normalize histogram
        hist = hist / (hist.sum() + 1e-7)
        
        # Apply Gaussian smoothing for low-resolution inputs (US2)
        # This reduces sensitivity to binning artifacts and noise
        if resolution < 30:
            from scipy.ndimage import gaussian_filter
            hist = gaussian_filter(hist, sigma=0.5)
            # Re-normalize after smoothing
            hist = hist / (hist.sum() + 1e-7)
        
        # Get baseline histogram
        baseline_hist = self.skin_baseline.get_histogram()
        
        if baseline_hist is None:
            # No baseline available, return neutral value
            return 0.5
        
        # If baseline and current hist have different shapes, resize baseline
        if baseline_hist.shape != hist.shape:
            # Resize baseline to match current histogram resolution
            from scipy.ndimage import zoom
            zoom_factors = tuple(h / b for h, b in zip(hist.shape, baseline_hist.shape))
            baseline_hist = zoom(baseline_hist, zoom_factors, order=1)
            baseline_hist = baseline_hist / (baseline_hist.sum() + 1e-7)
        
        # Compare using Bhattacharyya distance
        hist_diff = cv2.compareHist(hist, baseline_hist, cv2.HISTCMP_BHATTACHARYYA)
        
        # Bhattacharyya distance is already in [0, 1] where 0=identical, 1=completely different
        return float(np.clip(hist_diff, 0.0, 1.0))
    
    def _compute_contour_complexity(self, skin_mask: np.ndarray, crop_shape: Tuple) -> Tuple[float, list]:
        """
        Compute contour complexity metric (T013).
        
        Args:
            skin_mask: Binary skin mask
            crop_shape: Shape of hand crop (H, W, C)
            
        Returns:
            Tuple of (normalized contour complexity in [0.0, 1.0], list of contours)
        """
        # Invert mask to get non-skin regions (potential objects)
        inverted_mask = cv2.bitwise_not(skin_mask)
        
        # Find contours
        contours, _ = cv2.findContours(
            inverted_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return 0.0, []
        
        # Filter by minimum area
        crop_area = crop_shape[0] * crop_shape[1]
        min_area = crop_area * self.contour_params['min_area_ratio']
        
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        
        if len(valid_contours) == 0:
            return 0.0, contours  # Return all contours for visualization even if not valid
        
        # Use largest contour
        largest_contour = max(valid_contours, key=cv2.contourArea)
        
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, closed=True)
        
        if area == 0:
            return 0.0, valid_contours
        
        # Compute complexity (isoperimetric quotient variant)
        complexity = (perimeter ** 2) / area
        
        # Normalize using empty hand baseline
        baseline_mean, baseline_std = self.empty_hand_baseline.get_contour_stats()
        
        if baseline_std == 0:
            normalized = 0.0
        else:
            normalized = (complexity - baseline_mean) / baseline_std
        
        # Clip to [0, 1]
        return float(np.clip(normalized, 0.0, 1.0)), valid_contours
    
    def _compute_moment_deviation(self, hand_crop: np.ndarray) -> float:
        """
        Compute Hu moment deviation from baseline (T014).
        
        Args:
            hand_crop: BGR hand region
            
        Returns:
            Normalized moment deviation in [0.0, 1.0]
        """
        # Convert to grayscale
        gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
        
        # Compute moments
        moments = cv2.moments(gray)
        
        # Compute Hu moments
        hu = cv2.HuMoments(moments).flatten()
        
        # Get baseline
        baseline_mean, baseline_std = self.empty_hand_baseline.get_moment_stats()
        
        # Compute Euclidean distance from baseline
        distance = np.linalg.norm(hu - baseline_mean)
        
        # Normalize by baseline std
        std_norm = np.linalg.norm(baseline_std)
        if std_norm == 0:
            normalized = 0.0
        else:
            normalized = distance / std_norm
        
        # Clip to [0, 1]
        return float(np.clip(normalized, 0.0, 1.0))
    
    def _fuse_metrics(
        self,
        hist_diff: float,
        contour_complexity: float,
        moment_deviation: float
    ) -> Tuple[float, bool]:
        """
        Fuse metrics into final decision (T015).
        
        Args:
            hist_diff: Histogram difference metric [0, 1]
            contour_complexity: Contour complexity metric [0, 1]
            moment_deviation: Moment deviation metric [0, 1]
            
        Returns:
            Tuple of (confidence, is_holding_object)
        """
        # Get weights from config
        weights = self.decision_weights
        
        # Compute weighted average
        confidence = (
            weights['hist_weight'] * hist_diff +
            weights['contour_weight'] * contour_complexity +
            weights['moment_weight'] * moment_deviation
        )
        
        # Ensure confidence in [0, 1]
        confidence = float(np.clip(confidence, 0.0, 1.0))
        
        # Make binary decision
        threshold = weights['threshold']
        is_holding_object = confidence >= threshold
        
        return confidence, is_holding_object
    
    def _validate_inputs(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        """
        Validate input parameters.
        
        Args:
            frame: Video frame to validate
            bbox: Bounding box to validate
            
        Raises:
            ValueError: If inputs are invalid with descriptive message
        """
        # Validate frame
        if frame is None:
            raise ValueError("Frame cannot be None")
        
        if not isinstance(frame, np.ndarray):
            raise ValueError(f"Frame must be numpy array, got {type(frame)}")
        
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Frame must be BGR (H, W, 3), got shape {frame.shape}")
        
        # Validate bbox
        if len(bbox) != 4:
            raise ValueError(f"Bounding box must have 4 values (x, y, w, h), got {len(bbox)}")
        
        x, y, w, h = bbox
        
        # Check all values are non-negative
        if x < 0 or y < 0 or w < 0 or h < 0:
            raise ValueError(f"Bounding box values must be non-negative, got ({x}, {y}, {w}, {h})")
        
        # Check minimum size
        min_res = self.preproc_params['min_resolution']
        if w < min_res or h < min_res:
            raise ValueError(f"Hand region too small: {w}×{h}px (minimum {min_res}×{min_res}px)")
        
        # Check bbox within frame bounds
        frame_h, frame_w = frame.shape[:2]
        if x + w > frame_w:
            raise ValueError(f"Bounding box exceeds frame width: x+w={x+w} > {frame_w}")
        if y + h > frame_h:
            raise ValueError(f"Bounding box exceeds frame height: y+h={y+h} > {frame_h}")
