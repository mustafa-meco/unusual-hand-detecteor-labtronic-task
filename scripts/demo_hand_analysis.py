#!/usr/bin/env python3
"""
Demo script for Hand Object Detection using HandAnalyzer.

This script demonstrates the HandAnalyzer implementation by:
1. Loading a video file
2. Detecting hands using existing hand detection pipeline
3. Analyzing each hand region for object holding
4. Displaying live overlay with confidence scores
5. Logging predictions and metrics
6. Saving annotated output video

Usage:
    python scripts/demo_hand_analysis.py --input uid_vid_00015.mp4 --output demo_hand_analysis.mp4
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import the HandAnalyzer
from src.models import HandAnalyzer, HandAnalysisResult

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HandDetectionStub:
    """
    Stub for hand detection - simulates hand bounding boxes.
    
    In production, this would use the existing hand detection pipeline
    (MediaPipe, YOLO, or custom detector).
    """
    
    def detect_hands(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect hands in frame and return bounding boxes.
        
        For demo purposes, we'll use a simple skin color detection
        to generate approximate hand regions.
        
        Args:
            frame: BGR image
            
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        # Convert to YCrCb for skin detection
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Skin color range (approximate)
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        
        # Create skin mask
        skin_mask = cv2.inRange(ycrcb, lower, upper)
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and get bounding boxes
        min_area = 2000  # Minimum hand area in pixels
        bboxes = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Filter by aspect ratio (hands are roughly square-ish)
                aspect_ratio = w / h if h > 0 else 0
                if 0.3 < aspect_ratio < 3.0:
                    bboxes.append((x, y, w, h))
        
        return bboxes


def draw_hand_analysis_overlay(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    result: HandAnalysisResult,
    hand_idx: int
) -> np.ndarray:
    """
    Draw analysis results overlay on frame.
    
    Args:
        frame: BGR image
        bbox: Hand bounding box (x, y, w, h)
        result: HandAnalysisResult from analyzer
        hand_idx: Hand index for labeling
        
    Returns:
        Frame with overlay drawn
    """
    x, y, w, h = bbox
    
    # Choose color based on detection
    if result.is_holding_object:
        color = (0, 0, 255)  # Red for object detected
        label = f"OBJECT"
    else:
        color = (0, 255, 0)  # Green for empty hand
        label = f"EMPTY"
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    
    # Draw label background
    label_text = f"Hand {hand_idx}: {label}"
    confidence_text = f"Conf: {result.confidence:.2f}"
    
    # Calculate text size for background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    (label_w, label_h), _ = cv2.getTextSize(label_text, font, font_scale, thickness)
    (conf_w, conf_h), _ = cv2.getTextSize(confidence_text, font, font_scale, thickness)
    
    max_w = max(label_w, conf_w)
    
    # Draw background rectangle
    cv2.rectangle(frame, (x, y - 50), (x + max_w + 10, y), (0, 0, 0), -1)
    
    # Draw text
    cv2.putText(frame, label_text, (x + 5, y - 30), font, font_scale, color, thickness)
    cv2.putText(frame, confidence_text, (x + 5, y - 10), font, font_scale, (255, 255, 255), thickness)
    
    # Draw metrics (small text)
    metrics_text = f"H:{result.metrics['hist_diff']:.2f} C:{result.metrics['contour_complexity']:.2f} M:{result.metrics['moment_deviation']:.2f}"
    cv2.putText(frame, metrics_text, (x, y + h + 20), font, 0.4, (255, 255, 255), 1)
    
    return frame


def process_video(
    input_path: str,
    output_path: str,
    log_path: str,
    display: bool = True,
    max_frames: int = None
):
    """
    Process video with hand analysis.
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        log_path: Path to log JSON file
        display: Whether to display live preview
        max_frames: Maximum frames to process (None for all)
    """
    logger.info(f"Loading video: {input_path}")
    
    # Open video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize hand detector and analyzer
    hand_detector = HandDetectionStub()
    hand_analyzer = HandAnalyzer(debug=False)
    
    # Logging data
    log_data = {
        'video': input_path,
        'total_frames': total_frames,
        'processed_frames': 0,
        'detections': []
    }
    
    frame_idx = 0
    total_hands = 0
    total_objects = 0
    processing_times = []
    
    logger.info("Starting video processing...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and frame_idx >= max_frames:
                logger.info(f"Reached max frames limit: {max_frames}")
                break
            
            frame_start_time = time.time()
            
            # Detect hands
            hand_bboxes = hand_detector.detect_hands(frame)
            
            # Analyze each hand
            frame_detections = []
            for hand_idx, bbox in enumerate(hand_bboxes):
                try:
                    # Analyze hand region
                    result = hand_analyzer.analyze(frame, bbox)
                    
                    # Draw overlay
                    frame = draw_hand_analysis_overlay(frame, bbox, result, hand_idx)
                    
                    # Log detection
                    detection = {
                        'frame': frame_idx,
                        'hand_idx': hand_idx,
                        'bbox': bbox,
                        'is_holding_object': result.is_holding_object,
                        'confidence': result.confidence,
                        'metrics': result.metrics
                    }
                    frame_detections.append(detection)
                    
                    total_hands += 1
                    if result.is_holding_object:
                        total_objects += 1
                
                except ValueError as e:
                    logger.warning(f"Frame {frame_idx}, Hand {hand_idx}: {e}")
                    continue
            
            # Add frame info to log
            if frame_detections:
                log_data['detections'].extend(frame_detections)
            
            # Calculate processing time
            frame_time = time.time() - frame_start_time
            processing_times.append(frame_time)
            
            # Draw frame info
            info_text = f"Frame: {frame_idx}/{total_frames} | Hands: {len(hand_bboxes)} | Objects: {sum(1 for d in frame_detections if d['is_holding_object'])}"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            fps_text = f"Processing: {1.0/frame_time:.1f} FPS" if frame_time > 0 else "Processing: N/A FPS"
            cv2.putText(frame, fps_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write frame
            out.write(frame)
            
            # Display frame
            if display:
                cv2.imshow('Hand Object Detection Demo', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("User requested quit")
                    break
            
            frame_idx += 1
            
            if frame_idx % 30 == 0:
                avg_time = np.mean(processing_times[-30:])
                logger.info(f"Processed {frame_idx} frames, avg time: {avg_time*1000:.1f}ms/frame")
    
    finally:
        # Cleanup
        cap.release()
        out.release()
        if display:
            cv2.destroyAllWindows()
    
    # Calculate statistics
    log_data['processed_frames'] = frame_idx
    log_data['statistics'] = {
        'total_hands_detected': total_hands,
        'total_objects_detected': total_objects,
        'object_detection_rate': total_objects / total_hands if total_hands > 0 else 0,
        'avg_processing_time_ms': np.mean(processing_times) * 1000 if processing_times else 0,
        'fps': 1.0 / np.mean(processing_times) if processing_times and np.mean(processing_times) > 0 else 0
    }
    
    # Save log
    with open(log_path, 'w') as f:
        json.dump(log_data, f, indent=2)
    
    logger.info(f"Processing complete!")
    logger.info(f"Processed {frame_idx} frames")
    logger.info(f"Detected {total_hands} hands, {total_objects} holding objects ({total_objects/total_hands*100 if total_hands > 0 else 0:.1f}%)")
    logger.info(f"Average processing time: {np.mean(processing_times)*1000:.1f}ms/frame")
    logger.info(f"Output saved to: {output_path}")
    logger.info(f"Log saved to: {log_path}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Demo script for hand object detection')
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input video file path'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='demo_hand_analysis_output.mp4',
        help='Output video file path'
    )
    parser.add_argument(
        '--log',
        type=str,
        default='demo_hand_analysis_log.json',
        help='Log file path (JSON)'
    )
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable live display window'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Maximum number of frames to process (for testing)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input).exists():
        logger.error(f"Input file not found: {args.input}")
        return 1
    
    try:
        process_video(
            input_path=args.input,
            output_path=args.output,
            log_path=args.log,
            display=not args.no_display,
            max_frames=args.max_frames
        )
        return 0
    
    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    exit(main())
