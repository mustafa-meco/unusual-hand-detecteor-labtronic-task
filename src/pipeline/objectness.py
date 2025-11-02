"""Objectness classification module for hand-held object detection.

Provides objectness scoring to determine if hands contain objects using MobileNetV3.
Falls back to stub implementation if model is not available.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple
import time

from ..models.entities import PersonDetection, HandRegion, HeldObject, BoundingBox
from ..models.model_loader import get_model_manager
from ..utils.logging import setup_logging

logger = setup_logging().logger


class ObjectnessClassifier:
    """Binary objectness classifier (empty hand vs object present)."""
    
    def __init__(self, 
                 objectness_threshold: float = 0.7,
                 use_stub: bool = False,
                 device: str = "auto"):
        """Initialize objectness classifier.
        
        Args:
            objectness_threshold: Minimum score to consider object present (0-1)
            use_stub: Force use of stub classifier for testing
            device: Device for inference ("auto", "cuda", "cpu")
        """
        
        self.objectness_threshold = objectness_threshold
        self.use_stub = use_stub
        self.device = device
        
        # Load ONNX model
        self.model_session = None
        if not use_stub:
            try:
                model_manager = get_model_manager(device=device)
                self.model_session = model_manager.load_objectness_classifier()
                
                if self.model_session is None:
                    logger.warning("Objectness model not available, using stub classifier")
                    self.use_stub = True
                else:
                    logger.info("Objectness classifier loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load objectness model: {e}")
                logger.warning("Using stub classifier")
                self.use_stub = True
        
        # ImageNet normalization parameters (model was trained with these)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        
        # Statistics
        self.total_classifications = 0
        self.total_classification_time = 0.0
        self.empty_hand_count = 0
        self.object_hand_count = 0
        
        if self.use_stub:
            logger.info("ObjectnessClassifier (stub) initialized:")
            logger.info(f"  - Default objectness score: 0.8")
            logger.warning("Using stub - train model with: python scripts/train_objectness.py")
        else:
            logger.info(f"ObjectnessClassifier initialized:")
            logger.info(f"  - Threshold: {objectness_threshold}")
            logger.info(f"  - Device: {device}")
            logger.info(f"  - Model: MobileNetV3-Small ONNX")
    
    def classify_objectness(self, 
                          detections: List[PersonDetection], 
                          frame: np.ndarray) -> List[PersonDetection]:
        """Classify objectness for all hand regions in detections.
        
        Args:
            detections: List of person detections with enhanced hand crops
            frame: Input frame (for context, not used in stub)
            
        Returns:
            List[PersonDetection]: Detections with HeldObject instances added
        """
        
        if not detections:
            return []
        
        start_time = time.time()
        
        updated_detections = []
        total_hand_regions = 0
        
        for detection in detections:
            hand_regions = getattr(detection, 'hand_regions', [])
            total_hand_regions += len(hand_regions)
            
            updated_hand_regions = []
            
            for hand_region in hand_regions:
                try:
                    # Check if we have enhanced crops
                    enhanced_success = getattr(hand_region, 'enhanced_success', False)
                    enhanced_crop = getattr(hand_region, 'enhanced_crop', None)
                    
                    if enhanced_success and enhanced_crop is not None:
                        # Classify objectness using enhanced crop
                        held_object = self.classify_single_hand(
                            hand_region, 
                            enhanced_crop,
                            detection.detection_id
                        )
                    else:
                        # Fallback to original crop if available
                        crop_success = getattr(hand_region, 'crop_success', False)
                        crop_image = getattr(hand_region, 'crop_image', None)
                        
                        if crop_success and crop_image is not None:
                            held_object = self.classify_single_hand(
                                hand_region,
                                crop_image,
                                detection.detection_id
                            )
                        else:
                            # No crop available, create empty hand object
                            held_object = self.create_empty_hand_object(
                                hand_region,
                                detection.detection_id
                            )
                    
                    # Store held object
                    setattr(hand_region, 'held_object', held_object)
                    updated_hand_regions.append(hand_region)
                    
                except Exception as e:
                    logger.error(f"Failed to classify objectness for {hand_region.hand_type} hand: {e}")
                    # Create empty hand object as fallback
                    empty_object = self.create_empty_hand_object(hand_region, detection.detection_id)
                    setattr(hand_region, 'held_object', empty_object)
                    updated_hand_regions.append(hand_region)
            
            # Update detection with classified hand regions
            setattr(detection, 'hand_regions', updated_hand_regions)
            updated_detections.append(detection)
        
        # Update statistics
        classification_time = time.time() - start_time
        self.total_classifications += total_hand_regions
        self.total_classification_time += classification_time
        
        if total_hand_regions > 0:
            avg_time_ms = (classification_time / total_hand_regions) * 1000
            logger.debug(f"Classified {total_hand_regions} hand regions in {classification_time*1000:.1f}ms "
                       f"(avg: {avg_time_ms:.2f}ms/hand)")
        
        return updated_detections
    
    def classify_single_hand(self, 
                           hand_region: HandRegion, 
                           crop_image: np.ndarray,
                           person_id: str) -> HeldObject:
        """Classify objectness for a single hand region.
        
        Args:
            hand_region: Hand region to classify
            crop_image: Hand crop image
            person_id: Person detection ID
            
        Returns:
            HeldObject: Held object with objectness score (or None if empty hand)
        """
        
        # Classify objectness using model or stub
        if self.use_stub:
            objectness_score = self.generate_objectness_score_stub(crop_image)
        else:
            objectness_score = self.infer_objectness(crop_image)
        
        # Return None for empty hands (below threshold)
        if objectness_score < self.objectness_threshold:
            self.empty_hand_count += 1
            return None
        
        self.object_hand_count += 1
        
        # Create bounding box for the entire hand region
        # In real implementation, this could be refined with object detection
        object_bbox = BoundingBox(
            x=0,
            y=0,
            width=crop_image.shape[1],
            height=crop_image.shape[0]
        )
        
        # Create held object
        held_object = HeldObject(
            hand_region_id=f"{person_id}_{hand_region.hand_type}",
            bbox=object_bbox,
            objectness_score=objectness_score,
            classification_label=None,  # Will be set by object classifier
            classification_confidence=None,
            weirdness_score=None,  # Will be set by novelty detector
            embedding=None  # Will be set by feature extractor
        )
        
        return held_object
    
    def infer_objectness(self, crop_image: np.ndarray) -> float:
        """Run ONNX inference for objectness classification.
        
        Args:
            crop_image: Hand crop image (any size)
            
        Returns:
            Objectness score (0-1), where >threshold indicates object present
        """
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(crop_image)
            
            # Run inference
            input_name = self.model_session.get_inputs()[0].name
            output_name = self.model_session.get_outputs()[0].name
            
            outputs = self.model_session.run(
                [output_name],
                {input_name: input_tensor}
            )
            
            logits = outputs[0][0]  # Shape: [2] (empty, object)
            
            # Softmax to get probabilities
            exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
            probs = exp_logits / exp_logits.sum()
            
            # Return probability of class 1 (object present)
            objectness_score = float(probs[1])
            
            return objectness_score
            
        except Exception as e:
            logger.error(f"Objectness inference failed: {e}")
            # Fallback to stub
            return self.generate_objectness_score_stub(crop_image)
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model inference.
        
        Args:
            image: Input image (H, W, 3) in BGR format
            
        Returns:
            Preprocessed tensor (1, 3, 128, 128) in RGB format
        """
        # Resize to 128x128
        resized = cv2.resize(image, (128, 128), interpolation=cv2.INTER_LINEAR)
        
        # BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Apply ImageNet normalization
        normalized = (normalized - self.mean) / self.std
        
        # HWC to CHW
        chw = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension
        batch = np.expand_dims(chw, axis=0)
        
        return batch.astype(np.float32)
    
    def create_empty_hand_object(self, 
                               hand_region: HandRegion, 
                               person_id: str) -> HeldObject:
        """Create an empty hand object (no object detected).
        
        Args:
            hand_region: Hand region
            person_id: Person detection ID
            
        Returns:
            HeldObject: Empty hand object with objectness_score=0.0
        """
        
        # Create minimal bounding box
        empty_bbox = BoundingBox(x=0, y=0, width=1, height=1)
        
        held_object = HeldObject(
            hand_region_id=f"{person_id}_{hand_region.hand_type}",
            bbox=empty_bbox,
            objectness_score=0.0,  # Empty hands have 0 objectness
            classification_label=None,
            classification_confidence=None,
            weirdness_score=None,
            embedding=None
        )
        
        return held_object
    
    def generate_objectness_score_stub(self, crop_image: np.ndarray) -> float:
        """Generate objectness score using stub logic (for testing/fallback).
        
        Args:
            crop_image: Hand crop image
            
        Returns:
            float: Objectness score (0.0-1.0)
        """
        
        base_score = 0.8
        
        # Add some basic image-based variation (stub heuristics)
        if crop_image is not None and crop_image.size > 0:
            # Use image statistics for slight variation
            mean_intensity = np.mean(crop_image)
            std_intensity = np.std(crop_image)
            
            # Higher contrast images get slightly higher scores
            contrast_factor = std_intensity / 255.0
            score = base_score + (contrast_factor * 0.1)
            
            # Very dark or very bright images get lower scores
            if mean_intensity < 50 or mean_intensity > 200:
                score -= 0.1
            
            # Clamp final score
            score = max(0.0, min(1.0, score))
        else:
            score = base_score
        
        return score
    
    def get_stats(self) -> dict:
        """Get objectness classification statistics.
        
        Returns:
            dict: Classification statistics
        """
        avg_time_ms = 0.0
        if self.total_classifications > 0:
            avg_time_ms = (self.total_classification_time / self.total_classifications) * 1000
        
        return {
            'total_classifications': self.total_classifications,
            'total_time': self.total_classification_time,
            'avg_time_ms': avg_time_ms,
            'empty_hands': self.empty_hand_count,
            'object_hands': self.object_hand_count,
            'object_ratio': self.object_hand_count / max(1, self.total_classifications),
            'use_stub': self.use_stub,
            'threshold': self.objectness_threshold
        }
    
    def reset_stats(self):
        """Reset classification statistics."""
        self.total_classifications = 0
        self.total_classification_time = 0.0
        self.empty_hand_count = 0
        self.object_hand_count = 0
        logger.info("Objectness classifier statistics reset")


def benchmark_objectness_classifier(classifier: ObjectnessClassifier,
                                   test_data: List[Tuple[List[PersonDetection], np.ndarray]],
                                   num_runs: int = 10) -> dict:
    """Benchmark objectness classifier performance.
    
    Args:
        classifier: ObjectnessClassifier instance to benchmark
        test_data: List of (detections, frame) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Starting objectness classifier benchmark with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    total_classifications = 0
    
    for run in range(num_runs):
        for detections, frame in test_data:
            result = classifier.classify_objectness(detections, frame)
            for detection in result:
                hand_regions = getattr(detection, 'hand_regions', [])
                total_classifications += len(hand_regions)
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = classifier.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'total_classifications': total_classifications,
        'avg_classifications_per_sample': total_classifications / total_samples,
        'classifier_stats': stats
    }
