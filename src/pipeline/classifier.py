"""Object classification module for identifying held objects.

Classifies hand-held objects into 4 categories: cell phone, handbag, cup, umbrella.
Falls back to stub implementation if model is not available.
"""

import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple
import time

from ..models.entities import PersonDetection, HandRegion, HeldObject
from ..models.model_loader import get_model_manager
from ..utils.logging import setup_logging

logger = setup_logging().logger


class ObjectClassifier:
    """4-class object classifier for held objects."""
    
    # Class labels
    CLASS_NAMES = ['cell phone', 'handbag', 'cup', 'umbrella']
    
    def __init__(self, 
                 confidence_threshold: float = 0.7,
                 use_stub: bool = False,
                 device: str = "auto"):
        """Initialize object classifier.
        
        Args:
            confidence_threshold: Minimum confidence for classification (0-1)
            use_stub: Force use of stub classifier for testing
            device: Device for inference ("auto", "cuda", "cpu")
        """
        
        self.confidence_threshold = confidence_threshold
        self.use_stub = use_stub
        self.device = device
        
        # Load ONNX model
        self.model_session = None
        if not use_stub:
            try:
                model_manager = get_model_manager(device=device)
                self.model_session = model_manager.load_object_classifier()
                
                if self.model_session is None:
                    logger.warning("Object classifier model not available, using stub")
                    self.use_stub = True
                else:
                    logger.info("Object classifier loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load classifier model: {e}")
                logger.warning("Using stub classifier")
                self.use_stub = True
        
        # ImageNet normalization parameters
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        
        # Statistics
        self.total_classifications = 0
        self.total_classification_time = 0.0
        self.class_counts = {name: 0 for name in self.CLASS_NAMES}
        self.unusual_count = 0
        
        if self.use_stub:
            logger.info("ObjectClassifier (stub) initialized")
            logger.warning("Using stub - train model with: python scripts/train_classifier.py")
        else:
            logger.info(f"ObjectClassifier initialized:")
            logger.info(f"  - Classes: {', '.join(self.CLASS_NAMES)}")
            logger.info(f"  - Threshold: {confidence_threshold}")
            logger.info(f"  - Device: {device}")
            logger.info(f"  - Model: MobileNetV3-Small ONNX")
    
    def classify_objects(self, 
                        detections: List[PersonDetection], 
                        frame: np.ndarray) -> List[PersonDetection]:
        """Classify objects for all held objects in detections.
        
        Args:
            detections: List of person detections with held objects
            frame: Input frame (for context)
            
        Returns:
            List[PersonDetection]: Detections with classified objects
        """
        
        if not detections:
            return []
        
        start_time = time.time()
        
        updated_detections = []
        total_objects = 0
        
        for detection in detections:
            hand_regions = getattr(detection, 'hand_regions', [])
            
            updated_hand_regions = []
            
            for hand_region in hand_regions:
                held_object = getattr(hand_region, 'held_object', None)
                
                if held_object is not None:
                    # Only classify objects that passed objectness filter
                    objectness_score = getattr(held_object, 'objectness_score', 0.0)
                    
                    if objectness_score > 0:  # Has object
                        total_objects += 1
                        
                        # Get hand crop for classification
                        enhanced_success = getattr(hand_region, 'enhanced_success', False)
                        enhanced_crop = getattr(hand_region, 'enhanced_crop', None)
                        
                        if enhanced_success and enhanced_crop is not None:
                            crop = enhanced_crop
                        else:
                            crop_success = getattr(hand_region, 'crop_success', False)
                            crop_image = getattr(hand_region, 'crop_image', None)
                            if crop_success and crop_image is not None:
                                crop = crop_image
                            else:
                                crop = None
                        
                        if crop is not None:
                            # Classify the object
                            label, confidence, embedding = self.classify_single_object(crop)
                            
                            # Update held object with classification
                            held_object.classification_label = label
                            held_object.classification_confidence = confidence
                            held_object.embedding = embedding
                
                updated_hand_regions.append(hand_region)
            
            # Update detection with classified hand regions
            setattr(detection, 'hand_regions', updated_hand_regions)
            updated_detections.append(detection)
        
        # Update statistics
        classification_time = time.time() - start_time
        self.total_classifications += total_objects
        self.total_classification_time += classification_time
        
        if total_objects > 0:
            avg_time_ms = (classification_time / total_objects) * 1000
            logger.debug(f"Classified {total_objects} objects in {classification_time*1000:.1f}ms "
                        f"(avg: {avg_time_ms:.2f}ms/object)")
        
        return updated_detections
    
    def classify_single_object(self, 
                              crop_image: np.ndarray) -> Tuple[str, float, Optional[np.ndarray]]:
        """Classify a single hand crop image.
        
        Args:
            crop_image: Hand crop image
            
        Returns:
            Tuple of (label, confidence, embedding)
            - label: Class name or "unusual" if confidence < threshold
            - confidence: Classification confidence (0-1)
            - embedding: 960-dim feature vector (None for stub)
        """
        
        if self.use_stub:
            return self.classify_stub(crop_image)
        else:
            return self.infer_classification(crop_image)
    
    def infer_classification(self, 
                           crop_image: np.ndarray) -> Tuple[str, float, Optional[np.ndarray]]:
        """Run ONNX inference for object classification.
        
        Args:
            crop_image: Hand crop image (any size)
            
        Returns:
            Tuple of (label, confidence, embedding)
        """
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(crop_image)
            
            # Run inference
            input_name = self.model_session.get_inputs()[0].name
            outputs_info = self.model_session.get_outputs()
            output_names = [out.name for out in outputs_info]
            
            outputs = self.model_session.run(output_names, {input_name: input_tensor})
            
            # Get logits (final layer output)
            logits = outputs[0][0]  # Shape: [4] (phone, bag, cup, umbrella)
            
            # Softmax to get probabilities
            exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
            probs = exp_logits / exp_logits.sum()
            
            # Get prediction
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            
            # Check confidence threshold
            if confidence >= self.confidence_threshold:
                label = self.CLASS_NAMES[pred_idx]
                self.class_counts[label] += 1
            else:
                label = "unusual"
                self.unusual_count += 1
            
            # Get embedding if available (penultimate layer)
            embedding = None
            if len(outputs) > 1:
                embedding = outputs[1][0]  # Feature vector
            
            return label, confidence, embedding
            
        except Exception as e:
            logger.error(f"Classification inference failed: {e}")
            # Fallback to stub
            return self.classify_stub(crop_image)
    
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
    
    def _extract_embedding(self, crop_image: np.ndarray) -> Optional[np.ndarray]:
        """Extract 960-dim embedding from classifier (for novelty detection).
        
        Args:
            crop_image: Hand crop image (any size)
            
        Returns:
            960-dim feature vector or None if extraction fails
        """
        if self.use_stub:
            logger.warning("Cannot extract embeddings from stub classifier")
            return None
        
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(crop_image)
            
            # Run inference
            input_name = self.model_session.get_inputs()[0].name
            outputs_info = self.model_session.get_outputs()
            output_names = [out.name for out in outputs_info]
            
            outputs = self.model_session.run(output_names, {input_name: input_tensor})
            
            # Get embedding if available (penultimate layer)
            if len(outputs) > 1:
                embedding = outputs[1][0]  # Feature vector
                return embedding
            else:
                logger.warning("Classifier model does not output embeddings")
                return None
            
        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}")
            return None
    
    def classify_stub(self, crop_image: np.ndarray) -> Tuple[str, float, None]:
        """Stub classification using simple heuristics.
        
        Args:
            crop_image: Hand crop image
            
        Returns:
            Tuple of (label, confidence, None)
        """
        # Simple heuristic: use image properties to assign labels
        if crop_image is None or crop_image.size == 0:
            return "unusual", 0.5, None
        
        # Use image statistics for pseudo-random classification
        mean_intensity = np.mean(crop_image)
        std_intensity = np.std(crop_image)
        
        # Hash-like selection based on image properties
        selector = int((mean_intensity + std_intensity) % 4)
        
        # Assign labels with varying confidence
        label = self.CLASS_NAMES[selector]
        confidence = 0.75 + (std_intensity / 255.0) * 0.2  # 0.75-0.95
        confidence = min(0.95, confidence)
        
        self.class_counts[label] += 1
        
        return label, confidence, None
    
    def get_stats(self) -> dict:
        """Get classification statistics.
        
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
            'class_counts': self.class_counts.copy(),
            'unusual_count': self.unusual_count,
            'use_stub': self.use_stub,
            'threshold': self.confidence_threshold,
            'class_names': self.CLASS_NAMES.copy()
        }
    
    def reset_stats(self):
        """Reset classification statistics."""
        self.total_classifications = 0
        self.total_classification_time = 0.0
        self.class_counts = {name: 0 for name in self.CLASS_NAMES}
        self.unusual_count = 0
        logger.info("Object classifier statistics reset")


def benchmark_object_classifier(classifier: ObjectClassifier,
                                test_data: List[Tuple[List[PersonDetection], np.ndarray]],
                                num_runs: int = 10) -> dict:
    """Benchmark object classifier performance.
    
    Args:
        classifier: ObjectClassifier instance to benchmark
        test_data: List of (detections, frame) tuples
        num_runs: Number of benchmark runs
        
    Returns:
        dict: Benchmark results
    """
    
    logger.info(f"Starting object classifier benchmark with {len(test_data)} samples, {num_runs} runs")
    
    start_time = time.time()
    total_classifications = 0
    
    for run in range(num_runs):
        for detections, frame in test_data:
            result = classifier.classify_objects(detections, frame)
            for detection in result:
                hand_regions = getattr(detection, 'hand_regions', [])
                for hand_region in hand_regions:
                    held_object = getattr(hand_region, 'held_object', None)
                    if held_object is not None:
                        total_classifications += 1
    
    total_time = time.time() - start_time
    total_samples = len(test_data) * num_runs
    
    stats = classifier.get_stats()
    
    return {
        'total_samples': total_samples,
        'total_time': total_time,
        'fps': total_samples / total_time,
        'total_classifications': total_classifications,
        'avg_classifications_per_sample': total_classifications / total_samples if total_samples > 0 else 0,
        'classifier_stats': stats
    }
