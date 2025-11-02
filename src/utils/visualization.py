"""
Visualization utilities for hand object detection analysis.

This module provides debug visualization tools to understand the hand analyzer's
decision-making process through 4-quadrant displays showing:
- Original hand crop
- Skin mask
- Detected contours
- Decision overlay with metrics

Author: Hand Analysis Module
Date: 2025-10-21
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Any


def create_debug_visualization(
    hand_crop: np.ndarray,
    skin_mask: Optional[np.ndarray] = None,
    contours: Optional[List[np.ndarray]] = None,
    result: Optional[Any] = None,
    quadrant_size: int = 128
) -> np.ndarray:
    """
    Create a 4-quadrant debug visualization for hand object detection.
    
    Layout:
    ┌─────────────┬─────────────┐
    │  Original   │  Skin Mask  │
    │  Hand Crop  │             │
    ├─────────────┼─────────────┤
    │  Contours   │  Decision   │
    │  Overlay    │  Metrics    │
    └─────────────┴─────────────┘
    
    Args:
        hand_crop: Original hand crop image (BGR)
        skin_mask: Binary skin segmentation mask (optional)
        contours: List of contours detected (optional)
        result: HandAnalysisResult with metrics and decision (optional)
        quadrant_size: Size of each quadrant in pixels
        
    Returns:
        BGR image of size (quadrant_size*2, quadrant_size*2, 3)
    """
    
    # Initialize output canvas
    canvas_height = quadrant_size * 2
    canvas_width = quadrant_size * 2
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    
    # ==================== Quadrant 1: Original Hand Crop ====================
    q1 = _prepare_quadrant_image(hand_crop, quadrant_size)
    canvas[0:quadrant_size, 0:quadrant_size] = q1
    
    # ==================== Quadrant 2: Skin Mask ====================
    if skin_mask is not None:
        # Convert binary mask to 3-channel for visualization
        skin_vis = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR)
        q2 = _prepare_quadrant_image(skin_vis, quadrant_size)
    else:
        # Placeholder with text
        q2 = np.zeros((quadrant_size, quadrant_size, 3), dtype=np.uint8)
        cv2.putText(q2, "No Skin Mask", (10, quadrant_size // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    canvas[0:quadrant_size, quadrant_size:canvas_width] = q2
    
    # ==================== Quadrant 3: Contours Overlay ====================
    if contours is not None and len(contours) > 0:
        # Convert to grayscale for contour visualization
        gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        
        # Draw contours (green for objects, red for hand boundary)
        contour_vis = gray_bgr.copy()
        cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)
        
        q3 = _prepare_quadrant_image(contour_vis, quadrant_size)
    else:
        # Grayscale version of original
        gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        q3 = _prepare_quadrant_image(gray_bgr, quadrant_size)
        cv2.putText(q3, "No Contours", (10, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    canvas[quadrant_size:canvas_height, 0:quadrant_size] = q3
    
    # ==================== Quadrant 4: Decision Overlay ====================
    q4 = np.zeros((quadrant_size, quadrant_size, 3), dtype=np.uint8)
    
    if result is not None:
        # Background color based on decision
        if result.is_holding_object:
            bg_color = (0, 0, 80)  # Dark red background for object detected
        else:
            bg_color = (0, 80, 0)  # Dark green background for empty hand
        q4[:] = bg_color
        
        # Add decision text
        decision_text = "OBJECT" if result.is_holding_object else "EMPTY"
        text_color = (0, 0, 255) if result.is_holding_object else (0, 255, 0)
        
        cv2.putText(q4, decision_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        
        # Add confidence score
        conf_text = f"Conf: {result.confidence:.3f}"
        cv2.putText(q4, conf_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add metrics
        y_offset = 85
        metrics = result.metrics
        
        # Histogram difference
        hist_diff = metrics.get('histogram_diff', 0.0)
        cv2.putText(q4, f"Hist: {hist_diff:.3f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        
        # Contour complexity
        contour_comp = metrics.get('contour_complexity', 0.0)
        cv2.putText(q4, f"Cont: {contour_comp:.3f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        
        # Moment deviation
        moment_dev = metrics.get('moment_deviation', 0.0)
        cv2.putText(q4, f"Momnt: {moment_dev:.3f}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        
        # Resolution
        resolution = metrics.get('resolution', 0)
        cv2.putText(q4, f"Res: {resolution}px", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    else:
        cv2.putText(q4, "No Analysis", (10, quadrant_size // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
    
    canvas[quadrant_size:canvas_height, quadrant_size:canvas_width] = q4
    
    # Add quadrant labels
    _add_quadrant_labels(canvas, quadrant_size)
    
    return canvas


def _prepare_quadrant_image(image: np.ndarray, target_size: int) -> np.ndarray:
    """
    Resize image to fit quadrant while maintaining aspect ratio.
    
    Args:
        image: Input image (BGR or grayscale)
        target_size: Target size for the quadrant
        
    Returns:
        Resized image with padding to fit quadrant
    """
    h, w = image.shape[:2]
    
    # Calculate scale to fit within quadrant
    scale = min(target_size / h, target_size / w)
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create padded canvas
    if len(image.shape) == 3:
        canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    else:
        canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    
    # Center image in canvas
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas


def _add_quadrant_labels(canvas: np.ndarray, quadrant_size: int):
    """
    Add text labels to each quadrant corner.
    
    Args:
        canvas: Output canvas
        quadrant_size: Size of each quadrant
    """
    label_color = (255, 255, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.35
    thickness = 1
    
    # Q1: Original
    cv2.putText(canvas, "Original", (5, 15), font, font_scale, label_color, thickness)
    
    # Q2: Skin Mask
    cv2.putText(canvas, "Skin Mask", (quadrant_size + 5, 15), font, font_scale, label_color, thickness)
    
    # Q3: Contours
    cv2.putText(canvas, "Contours", (5, quadrant_size + 15), font, font_scale, label_color, thickness)
    
    # Q4: Decision
    cv2.putText(canvas, "Decision", (quadrant_size + 5, quadrant_size + 15), font, font_scale, label_color, thickness)


def create_hand_crop_visualization(
    hand_crop: np.ndarray,
    is_holding_object: bool,
    confidence: float,
    metrics: Dict[str, float],
    size: Tuple[int, int] = (200, 200)
) -> np.ndarray:
    """
    Create a simple hand crop visualization with detection overlay.
    
    This creates a single-panel view showing:
    - The hand crop
    - Green/red border indicating object detection
    - Confidence score overlay
    
    Args:
        hand_crop: Original hand crop (BGR)
        is_holding_object: Detection result
        confidence: Detection confidence [0-1]
        metrics: Analysis metrics dict
        size: Output size (width, height)
        
    Returns:
        BGR image with overlay
    """
    # Resize hand crop
    vis = cv2.resize(hand_crop, size, interpolation=cv2.INTER_LINEAR)
    
    # Add colored border (thick border for emphasis)
    border_color = (0, 0, 255) if is_holding_object else (0, 255, 0)  # Red for object, green for empty
    border_thickness = 5
    cv2.rectangle(vis, (0, 0), (size[0]-1, size[1]-1), border_color, border_thickness)
    
    # Add semi-transparent overlay at top
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (size[0], 40), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, vis, 0.4, 0, vis)
    
    # Add text labels
    decision_text = "OBJECT" if is_holding_object else "EMPTY"
    text_color = (0, 0, 255) if is_holding_object else (0, 255, 0)
    
    cv2.putText(vis, decision_text, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
    
    cv2.putText(vis, f"{confidence:.2f}", (size[0] - 70, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return vis


def create_hand_grid_visualization(
    hand_crops_with_results: List[Tuple[np.ndarray, bool, float, Dict]],
    grid_cols: int = 4,
    cell_size: int = 150
) -> np.ndarray:
    """
    Create a grid visualization of multiple hand crops with detection results.
    
    Args:
        hand_crops_with_results: List of (hand_crop, is_holding_object, confidence, metrics)
        grid_cols: Number of columns in grid
        cell_size: Size of each cell in pixels
        
    Returns:
        BGR image with grid layout
    """
    num_hands = len(hand_crops_with_results)
    if num_hands == 0:
        # Return empty canvas
        return np.zeros((cell_size, cell_size * grid_cols, 3), dtype=np.uint8)
    
    # Calculate grid dimensions
    grid_rows = (num_hands + grid_cols - 1) // grid_cols
    
    # Create canvas
    canvas_height = grid_rows * cell_size
    canvas_width = grid_cols * cell_size
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=np.uint8)
    
    # Fill grid
    for idx, (hand_crop, is_holding, confidence, metrics) in enumerate(hand_crops_with_results):
        row = idx // grid_cols
        col = idx % grid_cols
        
        # Create cell visualization
        cell = create_hand_crop_visualization(
            hand_crop, is_holding, confidence, metrics,
            size=(cell_size, cell_size)
        )
        
        # Place in canvas
        y_start = row * cell_size
        x_start = col * cell_size
        canvas[y_start:y_start+cell_size, x_start:x_start+cell_size] = cell
    
    return canvas


def save_debug_visualization(
    image: np.ndarray,
    output_path: str,
    compression: int = 95
) -> bool:
    """
    Save debug visualization to disk.
    
    Args:
        image: BGR image to save
        output_path: Output file path (should end in .jpg or .png)
        compression: JPEG compression quality (1-100)
        
    Returns:
        True if save successful, False otherwise
    """
    try:
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            cv2.imwrite(output_path, image, [cv2.IMWRITE_JPEG_QUALITY, compression])
        else:
            cv2.imwrite(output_path, image)
        return True
    except Exception as e:
        print(f"Failed to save debug visualization to {output_path}: {e}")
        return False
