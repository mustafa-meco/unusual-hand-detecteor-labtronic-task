"""Person detection module using YOLOv8n ONNX model.

Detects people in frames and filters by confidence and size constraints.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple
import time

from ..models.entities import Frame, PersonDetection, BoundingBox
from ..models.model_loader import get_model_manager
from ..utils.logging import setup_logging

logger = setup_logging().logger


class PersonDetector:
    """YOLOv8n-based person detector with ONNX Runtime."""
    
    # COCO class ID for person
    PERSON_CLASS_ID = 0
    
    def __init__(self, 
                 model_path: str = "models/yolov8n-person.onnx",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4,
                 min_height: int = 50,
                 max_height: int = 150,
                 device: str = "auto"):
        """Initialize person detector.
        
        Args:
            model_path: Path to YOLOv8n ONNX model
            confidence_threshold: Minimum confidence for detections
            nms_threshold: Non-maximum suppression threshold
            min_height: Minimum person height in pixels
            max_height: Maximum person height in pixels
            device: Device preference ("auto", "cuda", "cpu")
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.min_height = min_height
        self.max_height = max_height
        self.device = device
        
        # Model and preprocessing params
        self.model = None
        self.input_size = (640, 640)  # YOLOv8n input size
        self.input_name = None
        self.output_names = None
        
        # Statistics
        self.detection_count = 0
        self.total_inference_time = 0.0
        
        logger.info(f"PersonDetector initialized:")
        logger.info(f"  - Model: {model_path}")
        logger.info(f"  - Confidence: {confidence_threshold}")
        logger.info(f"  - Height range: {min_height}-{max_height}px")
        logger.info(f"  - Device: {device}")
    
    def load_model(self) -> bool:
        """Load the YOLOv8n ONNX model.
        
        Returns:
            bool: True if model loaded successfully
        """
        try:
            # Get model manager and load person detector
            model_manager = get_model_manager(device=self.device)
            self.model = model_manager.load_person_detector(self.model_path)
            
            if self.model is None:
                logger.error("Failed to load person detection model")
                return False
            
            # Get input/output names
            self.input_name = self.model.get_inputs()[0].name
            self.output_names = [output.name for output in self.model.get_outputs()]
            
            logger.info("Person detection model loaded successfully")
            logger.info(f"  - Input: {self.input_name}")
            logger.info(f"  - Outputs: {self.output_names}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading person detection model: {e}")
            return False
    
    def preprocess_frame(self, frame: Frame) -> Tuple[np.ndarray, float, float]:
        """Preprocess frame for YOLOv8n inference.
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple: (preprocessed_image, scale_x, scale_y)
        """
        image = frame.image
        original_height, original_width = image.shape[:2]
        
        # Calculate scaling factors
        scale_x = self.input_size[0] / original_width
        scale_y = self.input_size[1] / original_height
        
        # Resize image
        resized = cv2.resize(image, self.input_size)
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and convert to float32
        normalized = rgb_image.astype(np.float32) / 255.0
        
        # Add batch dimension and transpose to NCHW format
        preprocessed = np.transpose(normalized, (2, 0, 1))  # HWC -> CHW
        preprocessed = np.expand_dims(preprocessed, axis=0)  # Add batch dimension
        
        return preprocessed, scale_x, scale_y
    
    def postprocess_detections(self, 
                             outputs: List[np.ndarray], 
                             scale_x: float, 
                             scale_y: float,
                             original_width: int,
                             original_height: int) -> List[Tuple[BoundingBox, float]]:
        """Post-process YOLOv8n outputs to extract person detections.
        
        Args:
            outputs: Model outputs
            scale_x: X-axis scaling factor
            scale_y: Y-axis scaling factor  
            original_width: Original frame width
            original_height: Original frame height
            
        Returns:
            List: (BoundingBox, confidence) tuples for person detections
        """
        
        # YOLOv8n output format: [batch, num_classes + 4, num_detections]
        # where first 4 are [x_center, y_center, width, height] and rest are class probabilities
        
        if not outputs or len(outputs) == 0:
            return []
        
        predictions = outputs[0]  # Shape: [1, 84, 8400] for YOLOv8n
        
        if len(predictions.shape) != 3:
            logger.error(f"Unexpected output shape: {predictions.shape}")
            return []
        
        predictions = predictions[0]  # Remove batch dimension: [84, 8400]
        predictions = predictions.T    # Transpose to [8400, 84]
        
        boxes = []
        confidences = []
        
        for detection in predictions:
            # Extract box coordinates (first 4 values)
            x_center, y_center, width, height = detection[:4]
            
            # Extract class scores (remaining values)
            class_scores = detection[4:]
            
            # Get person class confidence (class 0)
            if len(class_scores) > self.PERSON_CLASS_ID:
                person_confidence = class_scores[self.PERSON_CLASS_ID]
            else:
                continue
            
            # Filter by confidence threshold
            if person_confidence < self.confidence_threshold:
                continue
            
            # Convert from center format to corner format
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            
            # Scale back to original coordinates
            x1 = int(x1 / scale_x)
            y1 = int(y1 / scale_y)
            x2 = int(x2 / scale_x)
            y2 = int(y2 / scale_y)
            
            # Calculate width and height
            bbox_width = x2 - x1
            bbox_height = y2 - y1
            
            # Filter by height constraints
            if not (self.min_height <= bbox_height <= self.max_height):
                continue
            
            # Create bounding box
            bbox = BoundingBox(x=x1, y=y1, width=bbox_width, height=bbox_height)
            
            # Clip to frame boundaries
            bbox = bbox.clip(original_width, original_height)
            
            boxes.append([x1, y1, bbox_width, bbox_height])
            confidences.append(float(person_confidence))
        
        # Apply Non-Maximum Suppression
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(
                boxes, 
                confidences, 
                self.confidence_threshold, 
                self.nms_threshold
            )
            
            if len(indices) > 0:
                # Convert indices to list if needed
                if isinstance(indices, np.ndarray):
                    indices = indices.flatten()
                
                filtered_detections = []
                for i in indices:
                    x, y, w, h = boxes[i]
                    confidence = confidences[i]
                    bbox = BoundingBox(x=x, y=y, width=w, height=h)
                    filtered_detections.append((bbox, confidence))
                
                return filtered_detections
        
        return []
    
    def detect_persons(self, frame: Frame) -> List[PersonDetection]:
        """Detect people in a video frame.
        
        Args:
            frame: Input frame
            
        Returns:
            List[PersonDetection]: Detected people
        """
        if self.model is None:
            if not self.load_model():
                return []
        
        try:
            # Preprocess frame
            start_time = time.time()
            preprocessed_image, scale_x, scale_y = self.preprocess_frame(frame)
            
            # Run inference
            outputs = self.model.run(self.output_names, {self.input_name: preprocessed_image})
            
            # Post-process detections
            detections = self.postprocess_detections(
                outputs, scale_x, scale_y, 
                frame.resolution[0], frame.resolution[1]
            )
            
            # Convert to PersonDetection objects
            person_detections = []
            for i, (bbox, confidence) in enumerate(detections):
                person_detection = PersonDetection(
                    detection_id=f"person_{frame.frame_number}_{i}",
                    bbox=bbox,
                    confidence=confidence,
                    frame_number=frame.frame_number,
                    timestamp=frame.timestamp,
                    track_id=None  # Will be assigned by tracker
                )
                person_detections.append(person_detection)
            
            # Update statistics
            inference_time = time.time() - start_time
            self.total_inference_time += inference_time
            self.detection_count += 1
            
            logger.debug(f"Detected {len(person_detections)} persons in {inference_time*1000:.1f}ms")
            
            return person_detections
            
        except Exception as e:
            logger.error(f"Error during person detection: {e}")
            return []
    
    def get_stats(self) -> dict:
        """Get detection statistics.
        
        Returns:
            dict: Detection statistics
        """
        avg_inference_time = (
            self.total_inference_time / self.detection_count 
            if self.detection_count > 0 else 0.0
        )
        
        return {
            'total_detections': self.detection_count,
            'total_inference_time': self.total_inference_time,
            'average_inference_time': avg_inference_time,
            'average_fps': 1.0 / avg_inference_time if avg_inference_time > 0 else 0.0,
            'model_path': self.model_path,
            'confidence_threshold': self.confidence_threshold,
            'height_range': (self.min_height, self.max_height)
        }
    
    def reset_stats(self):
        """Reset detection statistics."""
        self.detection_count = 0
        self.total_inference_time = 0.0
        logger.info("Person detector statistics reset")
    
    def set_confidence_threshold(self, threshold: float):
        """Update confidence threshold.
        
        Args:
            threshold: New confidence threshold (0.0 to 1.0)
        """
        if 0.0 <= threshold <= 1.0:
            self.confidence_threshold = threshold
            logger.info(f"Confidence threshold updated to {threshold}")
        else:
            logger.error(f"Invalid confidence threshold: {threshold}")
    
    def set_height_range(self, min_height: int, max_height: int):
        """Update height filtering range.
        
        Args:
            min_height: Minimum person height in pixels
            max_height: Maximum person height in pixels
        """
        if min_height > 0 and max_height > min_height:
            self.min_height = min_height
            self.max_height = max_height
            logger.info(f"Height range updated to {min_height}-{max_height}px")
        else:
            logger.error(f"Invalid height range: {min_height}-{max_height}")


def create_test_detector(confidence: float = 0.5) -> PersonDetector:
    """Create a test person detector with default settings.
    
    Args:
        confidence: Confidence threshold
        
    Returns:
        PersonDetector: Configured detector
    """
    return PersonDetector(
        confidence_threshold=confidence,
        min_height=50,
        max_height=150,
        device="auto"
    )


def benchmark_detector(detector: PersonDetector, 
                      test_frames: List[Frame], 
                      num_runs: int = 10) -> dict:
    """Benchmark person detector performance.
    
    Args:
        detector: PersonDetector instance
        test_frames: List of test frames
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    if not test_frames:
        return {"error": "No test frames provided"}
    
    logger.info(f"Benchmarking detector with {len(test_frames)} frames, {num_runs} runs each")
    
    # Warm up
    for frame in test_frames[:2]:
        detector.detect_persons(frame)
    
    # Reset stats before benchmark
    detector.reset_stats()
    
    # Run benchmark
    start_time = time.time()
    total_detections = 0
    
    for run in range(num_runs):
        for frame in test_frames:
            detections = detector.detect_persons(frame)
            total_detections += len(detections)
    
    total_time = time.time() - start_time
    total_frames = len(test_frames) * num_runs
    
    stats = detector.get_stats()
    
    return {
        'total_frames': total_frames,
        'total_time': total_time,
        'fps': total_frames / total_time,
        'total_detections': total_detections,
        'avg_detections_per_frame': total_detections / total_frames,
        'detector_stats': stats
    }
