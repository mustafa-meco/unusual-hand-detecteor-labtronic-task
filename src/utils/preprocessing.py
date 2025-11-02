"""
Preprocessing utilities for hand analysis.

This module provides preprocessing functions for hand region analysis:
- Hand region cropping from frames
- Adaptive resizing for low-resolution inputs
- Blur detection using Laplacian variance
- CLAHE for extreme lighting normalization
"""

from typing import Tuple, Optional

import cv2
import numpy as np


def crop_hand_region(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int]
) -> np.ndarray:
    """
    Extract hand region from frame using bounding box.
    
    Args:
        frame: BGR image (H x W x 3)
        bbox: Bounding box (x, y, width, height)
        
    Returns:
        Cropped hand region (BGR)
        
    Raises:
        ValueError: If bbox is out of bounds or frame is invalid
    """
    if frame is None or not isinstance(frame, np.ndarray):
        raise ValueError("Frame must be a valid numpy array")
    
    if len(frame.shape) != 3 or frame.shape[2] != 3:
        raise ValueError("Frame must be BGR (H x W x 3)")
    
    x, y, w, h = bbox
    frame_h, frame_w = frame.shape[:2]
    
    # Validate bounds
    if x < 0 or y < 0 or x + w > frame_w or y + h > frame_h:
        raise ValueError(
            f"Bounding box ({x}, {y}, {w}, {h}) is out of frame bounds ({frame_w}, {frame_h})"
        )
    
    if w <= 0 or h <= 0:
        raise ValueError(f"Bounding box must have positive dimensions, got ({w}, {h})")
    
    # Crop region
    hand_crop = frame[y:y+h, x:x+w].copy()
    
    return hand_crop


def resize_if_needed(
    hand_crop: np.ndarray,
    min_size: int = 30,
    upscale_threshold: int = 30
) -> Tuple[np.ndarray, bool]:
    """
    Resize hand crop if below minimum effective size.
    
    Uses bicubic interpolation for upscaling to preserve details.
    For low-resolution inputs (<30px), this function upscales to improve
    metric computation quality while maintaining acceptable performance.
    
    Args:
        hand_crop: BGR hand region
        min_size: Minimum acceptable dimension (default: 30px)
        upscale_threshold: Threshold below which to upscale (default: 30px)
        
    Returns:
        Tuple of (resized_crop, was_resized)
        
    Note:
        Bicubic interpolation (INTER_CUBIC) provides better quality than
        bilinear for upscaling, preserving edges and details better.
    """
    h, w = hand_crop.shape[:2]
    min_dim = min(h, w)
    
    if min_dim >= upscale_threshold:
        return hand_crop, False
    
    # Calculate scaling factor to reach min_size
    scale_factor = min_size / min_dim
    
    new_w = int(w * scale_factor)
    new_h = int(h * scale_factor)
    
    # Use bicubic interpolation for upscaling (better quality)
    resized = cv2.resize(
        hand_crop,
        (new_w, new_h),
        interpolation=cv2.INTER_CUBIC
    )
    
    return resized, True


def detect_blur(hand_crop: np.ndarray) -> float:
    """
    Detect blur in hand crop using Laplacian variance.
    
    Args:
        hand_crop: BGR or grayscale hand region
        
    Returns:
        Blur score in [0.0, 1.0] where:
        - 0.0 = extremely blurred
        - 1.0 = sharp/clear
        
    Note:
        Threshold values:
        - < 100: Very blurred
        - 100-500: Slightly blurred
        - > 500: Sharp
    """
    # Convert to grayscale if needed
    if len(hand_crop.shape) == 3:
        gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = hand_crop
    
    # Compute Laplacian variance
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    
    # Normalize to [0, 1] range
    # Using threshold of 500 for "sharp" images
    blur_score = min(1.0, variance / 500.0)
    
    return blur_score


def apply_clahe(
    hand_crop: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    
    Used for extreme lighting normalization (dark or bright conditions).
    
    Args:
        hand_crop: BGR hand region
        clip_limit: CLAHE clip limit (default: 2.0)
        tile_grid_size: Size of grid for histogram equalization (default: 8x8)
        
    Returns:
        CLAHE-processed hand crop (BGR)
    """
    # Convert to LAB color space (better for lighting adjustment)
    lab = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2LAB)
    
    # Split channels
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_channel_clahe = clahe.apply(l_channel)
    
    # Merge channels
    lab_clahe = cv2.merge([l_channel_clahe, a_channel, b_channel])
    
    # Convert back to BGR
    bgr_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    return bgr_clahe


def detect_extreme_lighting(hand_crop: np.ndarray) -> str:
    """
    Detect extreme lighting conditions in hand crop.
    
    Args:
        hand_crop: BGR hand region
        
    Returns:
        Lighting condition: "dark", "bright", or "normal"
    """
    # Convert to YCrCb and extract Y channel (brightness)
    ycrcb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb[:, :, 0]
    
    # Compute mean brightness
    mean_brightness = y_channel.mean()
    
    # Classify lighting
    if mean_brightness < 50:
        return "dark"
    elif mean_brightness > 200:
        return "bright"
    else:
        return "normal"


def apply_gaussian_blur(
    hand_crop: np.ndarray,
    kernel_size: int = 3
) -> np.ndarray:
    """
    Apply Gaussian blur for noise reduction.
    
    Args:
        hand_crop: BGR hand region
        kernel_size: Kernel size (must be odd, default: 3)
        
    Returns:
        Blurred hand crop
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # Ensure odd kernel size
    
    return cv2.GaussianBlur(hand_crop, (kernel_size, kernel_size), 0)


def apply_adaptive_smoothing(
    hand_crop: np.ndarray,
    blur_threshold: float = 0.5,
    kernel_size: int = 3
) -> Tuple[np.ndarray, bool]:
    """
    Apply adaptive smoothing for noisy low-resolution images.
    
    This function checks if the input is already blurred and only applies
    additional Gaussian smoothing for sharp but noisy images. This prevents
    over-smoothing of already blurred inputs (e.g., motion blur).
    
    Args:
        hand_crop: BGR hand region
        blur_threshold: Blur score below which smoothing is skipped (default: 0.5)
        kernel_size: Kernel size for Gaussian blur (default: 3)
        
    Returns:
        Tuple of (processed_crop, was_smoothed)
        
    Note:
        - If blur_score < blur_threshold (already blurred): Skip smoothing
        - If blur_score >= blur_threshold (sharp/noisy): Apply smoothing
        This prevents degrading motion-blurred or defocused inputs.
    """
    blur_score = detect_blur(hand_crop)
    
    # Skip smoothing if input is already blurred
    if blur_score < blur_threshold:
        return hand_crop, False
    
    # Apply smoothing for sharp but potentially noisy images
    smoothed = apply_gaussian_blur(hand_crop, kernel_size)
    return smoothed, True

