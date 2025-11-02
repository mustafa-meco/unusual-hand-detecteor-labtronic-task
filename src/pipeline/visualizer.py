"""Visualization module for detection results and pipeline output.

Renders bounding boxes, labels, and performance metrics on video frames
for real-time feedback and debugging.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple, Dict
import time

from ..models.entities import PersonDetection, HandRegion, HeldObject, Frame
from ..utils.logging import setup_logging

logger = setup_logging().logger


class Visualizer:
    """Detection result visualizer for video frames."""
    
    # Color constants (BGR format for OpenCV)
    PERSON_COLOR = (0, 255, 0)      # Green for person bounding boxes
    HAND_COLOR = (255, 0, 0)        # Blue for hand regions  
    OBJECT_COLOR = (0, 255, 255)    # Yellow for held objects
    TEXT_COLOR = (255, 255, 255)    # White for text
    FPS_COLOR = (0, 255, 0)         # Green for FPS counter
    
    def __init__(self, 
                 show_person_boxes: bool = True,
                 show_hand_regions: bool = True,
                 show_held_objects: bool = True,
                 show_confidence: bool = True,
                 show_track_ids: bool = True,
                 show_fps: bool = True,
                 font_scale: float = 0.6,
                 line_thickness: int = 2):
        """Initialize visualizer.
        
        Args:
            show_person_boxes: Whether to draw person bounding boxes
            show_hand_regions: Whether to draw hand regions
            show_held_objects: Whether to draw held object boxes
            show_confidence: Whether to show confidence scores
            show_track_ids: Whether to show track IDs
            show_fps: Whether to show FPS counter
            font_scale: Font scale for text
            line_thickness: Line thickness for boxes
        """
        
        self.show_person_boxes = show_person_boxes
        self.show_hand_regions = show_hand_regions
        self.show_held_objects = show_held_objects
        self.show_confidence = show_confidence
        self.show_track_ids = show_track_ids
        self.show_fps = show_fps
        self.font_scale = font_scale
        self.line_thickness = line_thickness
        
        # FPS calculation
        self.fps_history = []
        self.fps_history_size = 30  # Average over last 30 frames
        self.last_frame_time = time.time()
        
        # Statistics
        self.total_frames_rendered = 0
        self.total_render_time = 0.0
        
        logger.info(f"Visualizer initialized:")
        logger.info(f"  - Show person boxes: {show_person_boxes}")
        logger.info(f"  - Show hand regions: {show_hand_regions}")
        logger.info(f"  - Show held objects: {show_held_objects}")
        logger.info(f"  - Show FPS: {show_fps}")
    
    def render_detections(self, 
                         frame: np.ndarray, 
                         detections: List[PersonDetection],
                         additional_info: Optional[Dict] = None) -> np.ndarray:
        """Render detection results on frame.
        
        Args:
            frame: Input frame to render on
            detections: List of person detections to visualize
            additional_info: Additional info to display (e.g., metrics)
            
        Returns:
            np.ndarray: Frame with rendered detections
        """
        
        if frame is None or frame.size == 0:
            logger.warning("Empty frame provided to visualizer")
            return frame
        
        start_time = time.time()
        
        # Create a copy to avoid modifying original
        output_frame = frame.copy()
        
        # Render person detections
        for detection in detections:
            self.render_person_detection(output_frame, detection)
        
        # Render FPS counter
        if self.show_fps:
            self.render_fps_counter(output_frame)
        
        # Render additional info
        if additional_info:
            self.render_additional_info(output_frame, additional_info)
        
        # Update statistics
        render_time = time.time() - start_time
        self.total_frames_rendered += 1
        self.total_render_time += render_time
        
        # Update FPS calculation
        self.update_fps_history()
        
        return output_frame
    
    def render_person_detection(self, frame: np.ndarray, detection: PersonDetection):
        """Render a single person detection.
        
        Args:
            frame: Frame to render on
            detection: Person detection to render
        """
        
        # Draw person bounding box
        if self.show_person_boxes:
            self.draw_person_box(frame, detection)
        
        # Draw hand regions
        if self.show_hand_regions:
            hand_regions = getattr(detection, 'hand_regions', [])
            for hand_region in hand_regions:
                self.draw_hand_region(frame, hand_region, detection)
    
    def draw_person_box(self, frame: np.ndarray, detection: PersonDetection):
        """Draw person bounding box and labels.
        
        Args:
            frame: Frame to draw on
            detection: Person detection
        """
        
        bbox = detection.bbox
        
        # Draw bounding box
        cv2.rectangle(
            frame,
            (bbox.x, bbox.y),
            (bbox.x + bbox.width, bbox.y + bbox.height),
            self.PERSON_COLOR,
            self.line_thickness
        )
        
        # Prepare label text
        label_parts = []
        
        if self.show_track_ids and detection.track_id is not None:
            label_parts.append(f"ID:{detection.track_id}")
        
        if self.show_confidence:
            label_parts.append(f"{detection.confidence:.2f}")
        
        if label_parts:
            label_text = " ".join(label_parts)
            
            # Calculate text size for background
            (text_width, text_height), _ = cv2.getTextSize(
                label_text, 
                cv2.FONT_HERSHEY_SIMPLEX, 
                self.font_scale, 
                1
            )
            
            # Draw text background
            cv2.rectangle(
                frame,
                (bbox.x, bbox.y - text_height - 10),
                (bbox.x + text_width + 10, bbox.y),
                self.PERSON_COLOR,
                -1
            )
            
            # Draw text
            cv2.putText(
                frame,
                label_text,
                (bbox.x + 5, bbox.y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                self.TEXT_COLOR,
                1
            )
    
    def draw_hand_region(self, 
                        frame: np.ndarray, 
                        hand_region: HandRegion, 
                        detection: PersonDetection):
        """Draw hand region and held objects.
        
        Args:
            frame: Frame to draw on
            hand_region: Hand region to draw
            detection: Parent person detection
        """
        
        # Convert hand region bbox to frame coordinates
        person_bbox = detection.bbox
        hand_bbox = hand_region.bbox
        
        # Draw hand region box
        cv2.rectangle(
            frame,
            (hand_bbox.x, hand_bbox.y),
            (hand_bbox.x + hand_bbox.width, hand_bbox.y + hand_bbox.height),
            self.HAND_COLOR,
            self.line_thickness
        )
        
        # Draw hand label
        hand_label = f"{hand_region.hand_type[0].upper()}"  # L or R
        cv2.putText(
            frame,
            hand_label,
            (hand_bbox.x, hand_bbox.y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.HAND_COLOR,
            1
        )
        
        # Draw held object if present
        if self.show_held_objects:
            held_object = getattr(hand_region, 'held_object', None)
            if held_object and held_object.objectness_score > 0.5:
                self.draw_held_object(frame, held_object, hand_bbox)
    
    def draw_held_object(self, 
                        frame: np.ndarray, 
                        held_object: HeldObject, 
                        hand_bbox):
        """Draw held object visualization with classification labels and unusual alerts.
        
        Args:
            frame: Frame to draw on
            held_object: Held object to draw
            hand_bbox: Hand bounding box for positioning
        """
        
        # Get classification info
        classification_label = getattr(held_object, 'classification_label', None)
        classification_confidence = getattr(held_object, 'classification_confidence', None)
        objectness_score = getattr(held_object, 'objectness_score', 0.0)
        weirdness_score = getattr(held_object, 'weirdness_score', None)
        
        # Check if unusual (weirdness > 0.7)
        is_unusual = weirdness_score is not None and weirdness_score > 0.7
        
        # Choose color based on classification or weirdness
        if is_unusual:
            # RED for unusual objects
            color = (0, 0, 255)  # Red
        elif classification_label:
            # Color-code by classification (phone=blue, bag=green, cup=orange, umbrella=purple)
            color_map = {
                'cell phone': (255, 0, 0),    # Blue
                'handbag': (0, 255, 0),       # Green
                'cup': (0, 165, 255),         # Orange
                'umbrella': (128, 0, 128),    # Purple
                'unusual': (0, 255, 255)      # Yellow for low-confidence unusual
            }
            color = color_map.get(classification_label, self.OBJECT_COLOR)
        else:
            color = self.OBJECT_COLOR
        
        # Build text to display
        text_lines = []
        
        if is_unusual:
            # Show alert symbol and weirdness score
            text_lines.append("⚠ UNUSUAL")
            text_lines.append(f"weird: {weirdness_score:.2f}")
        
        if classification_label and classification_confidence is not None:
            # Show classification with confidence (2 decimal places)
            text_lines.append(f"{classification_label}")
            text_lines.append(f"conf: {classification_confidence:.2f}")
        elif not is_unusual:
            # Show only objectness score if no classification
            text_lines.append(f"obj: {objectness_score:.2f}")
        
        # Position text near hand region
        text_x = hand_bbox.x + hand_bbox.width // 2 - 30
        text_y = hand_bbox.y + hand_bbox.height // 2
        
        # Draw each line of text
        line_height = 18
        for i, text in enumerate(text_lines):
            current_y = text_y + (i * line_height)
            
            # Draw background for better visibility
            (text_width, text_height), _ = cv2.getTextSize(
                text, 
                cv2.FONT_HERSHEY_SIMPLEX, 
                self.font_scale * 0.8, 
                1
            )
            
            # Use red background for unusual objects
            bg_color = (0, 0, 100) if is_unusual else (0, 0, 0)
            
            cv2.rectangle(
                frame,
                (text_x - 2, current_y - text_height - 2),
                (text_x + text_width + 2, current_y + 2),
                bg_color,
                -1
            )
            
            # Draw text
            cv2.putText(
                frame,
                text,
                (text_x, current_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale * 0.8,
                color,
                2 if is_unusual else 1  # Thicker text for unusual
            )
        
        # Draw small dot to indicate object presence with classification color
        # Make it larger and with outline for unusual objects
        center_x = hand_bbox.x + hand_bbox.width // 2
        center_y = hand_bbox.y + hand_bbox.height // 2
        
        if is_unusual:
            # Larger pulsing dot for unusual objects
            cv2.circle(frame, (center_x, center_y), 8, color, -1)
            cv2.circle(frame, (center_x, center_y), 10, (255, 255, 255), 2)  # Thick white outline
        else:
            # Normal dot
            cv2.circle(frame, (center_x, center_y), 4, color, -1)
            cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), 1)  # White outline

    
    def render_fps_counter(self, frame: np.ndarray):
        """Render FPS counter in top-left corner.
        
        Args:
            frame: Frame to render on
        """
        
        current_fps = self.get_current_fps()
        fps_text = f"FPS: {current_fps:.1f}"
        
        # Draw FPS counter background
        (text_width, text_height), _ = cv2.getTextSize(
            fps_text, 
            cv2.FONT_HERSHEY_SIMPLEX, 
            self.font_scale, 
            1
        )
        
        cv2.rectangle(
            frame,
            (10, 10),
            (20 + text_width, 20 + text_height),
            (0, 0, 0),  # Black background
            -1
        )
        
        # Draw FPS text
        cv2.putText(
            frame,
            fps_text,
            (15, 15 + text_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.FPS_COLOR,
            1
        )
    
    def render_additional_info(self, frame: np.ndarray, info: Dict):
        """Render additional information on frame.
        
        Args:
            frame: Frame to render on
            info: Dictionary of additional info to display
        """
        
        y_offset = 60  # Start below FPS counter
        
        for key, value in info.items():
            info_text = f"{key}: {value}"
            
            cv2.putText(
                frame,
                info_text,
                (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale * 0.8,  # Slightly smaller font
                self.TEXT_COLOR,
                1
            )
            
            y_offset += 25
    
    def update_fps_history(self):
        """Update FPS calculation history."""
        current_time = time.time()
        frame_time = current_time - self.last_frame_time
        
        if frame_time > 0:
            fps = 1.0 / frame_time
            self.fps_history.append(fps)
            
            # Keep history size limited
            if len(self.fps_history) > self.fps_history_size:
                self.fps_history.pop(0)
        
        self.last_frame_time = current_time
    
    def get_current_fps(self) -> float:
        """Get current averaged FPS.
        
        Returns:
            float: Current FPS
        """
        if not self.fps_history:
            return 0.0
        
        return sum(self.fps_history) / len(self.fps_history)
    
    def create_detection_summary_frame(self, 
                                     detections: List[PersonDetection],
                                     frame_size: Tuple[int, int] = (640, 480)) -> np.ndarray:
        """Create a summary frame showing detection statistics.
        
        Args:
            detections: List of detections to summarize
            frame_size: Size of summary frame (width, height)
            
        Returns:
            np.ndarray: Summary frame
        """
        
        width, height = frame_size
        summary_frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Title
        cv2.putText(
            summary_frame,
            "Detection Summary",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            self.TEXT_COLOR,
            2
        )
        
        y_pos = 80
        
        # Overall statistics
        total_persons = len(detections)
        total_hands = sum(len(getattr(d, 'hand_regions', [])) for d in detections)
        total_objects = sum(
            sum(1 for hr in getattr(d, 'hand_regions', [])
                if getattr(hr, 'held_object', None) and 
                   getattr(hr, 'held_object').objectness_score > 0.5)
            for d in detections
        )
        
        stats = [
            f"Persons detected: {total_persons}",
            f"Hand regions: {total_hands}",
            f"Objects detected: {total_objects}",
            f"Current FPS: {self.get_current_fps():.1f}"
        ]
        
        for stat in stats:
            cv2.putText(
                summary_frame,
                stat,
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                self.TEXT_COLOR,
                1
            )
            y_pos += 30
            
        return summary_frame
    
    def get_stats(self) -> dict:
        """Get visualization statistics.
        
        Returns:
            dict: Visualization statistics
        """
        
        avg_render_time = (
            self.total_render_time / self.total_frames_rendered
            if self.total_frames_rendered > 0 else 0.0
        )
        
        return {
            'total_frames_rendered': self.total_frames_rendered,
            'avg_render_time_ms': avg_render_time * 1000,
            'current_fps': self.get_current_fps(),
            'fps_history_size': len(self.fps_history),
            'show_person_boxes': self.show_person_boxes,
            'show_hand_regions': self.show_hand_regions,
            'show_held_objects': self.show_held_objects
        }
    
    def reset_stats(self):
        """Reset visualization statistics."""
        self.total_frames_rendered = 0
        self.total_render_time = 0.0
        self.fps_history.clear()
        logger.info("Visualizer statistics reset")


def create_test_visualizer(show_all: bool = True) -> Visualizer:
    """Create a test visualizer with common settings.
    
    Args:
        show_all: Whether to show all visualization elements
        
    Returns:
        Visualizer: Configured visualizer
    """
    
    return Visualizer(
        show_person_boxes=show_all,
        show_hand_regions=show_all,
        show_held_objects=show_all,
        show_confidence=show_all,
        show_track_ids=show_all,
        show_fps=show_all
    )


def benchmark_visualizer(visualizer: Visualizer,
                        test_data: List[Tuple[np.ndarray, List[PersonDetection]]],
                        num_runs: int = 10) -> dict:
    """Benchmark visualizer performance.
    
    Args:
        visualizer: Visualizer instance to benchmark
        test_data: List of (frame, detections) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Starting visualizer benchmark with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    
    for run in range(num_runs):
        for frame, detections in test_data:
            _ = visualizer.render_detections(frame, detections)
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = visualizer.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'visualizer_stats': stats
    }
