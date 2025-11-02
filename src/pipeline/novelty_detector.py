"""Novelty detection module for identifying unusual objects.

Uses One-Class SVM on embedding space to compute weirdness scores.
Falls back to Mahalanobis distance if SVM unavailable.
"""

import logging
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..models.entities import HeldObject
from ..utils.logging import setup_logging

logger = setup_logging().logger


class NoveltyDetector:
    """Detect unusual objects using novelty detection on embeddings."""
    
    def __init__(self, 
                 model_path: str = "models/novelty-detector.pkl",
                 weirdness_threshold: float = 0.7,
                 use_stub: bool = False):
        """Initialize novelty detector.
        
        Args:
            model_path: Path to pickled novelty detector
            weirdness_threshold: Threshold for unusual detection (0-1)
            use_stub: Force use of stub detector for testing
        """
        self.model_path = Path(model_path)
        self.weirdness_threshold = weirdness_threshold
        self.use_stub = use_stub
        
        # Model components
        self.scaler = None
        self.svm = None
        self.mean = None
        self.cov_inv = None
        self.mahalanobis_threshold = None
        
        # Statistics
        self.total_evaluations = 0
        self.total_evaluation_time = 0.0
        self.unusual_count = 0
        self.normal_count = 0
        
        # Load model
        if not use_stub:
            self._load_model()
        
        if self.use_stub:
            logger.info("NoveltyDetector (stub) initialized")
            logger.warning("Using stub - train model with: python scripts/train_novelty.py")
        else:
            logger.info(f"NoveltyDetector initialized:")
            logger.info(f"  - Model: {model_path}")
            logger.info(f"  - Weirdness threshold: {weirdness_threshold}")
            logger.info(f"  - Method: One-Class SVM with Mahalanobis fallback")
    
    def _load_model(self):
        """Load novelty detector from pickle file."""
        if not self.model_path.exists():
            logger.warning(f"Novelty detector model not found at {self.model_path}")
            logger.warning("Using stub novelty detector")
            self.use_stub = True
            return
        
        try:
            with open(self.model_path, 'rb') as f:
                detector_data = pickle.load(f)
            
            self.scaler = detector_data.get('scaler')
            self.svm = detector_data.get('svm')
            self.mean = detector_data.get('mean')
            self.cov_inv = detector_data.get('cov_inv')
            self.mahalanobis_threshold = detector_data.get('mahalanobis_threshold')
            
            if self.svm is None:
                raise ValueError("SVM model not found in detector data")
            
            logger.info("Novelty detector loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load novelty detector: {e}")
            logger.warning("Using stub novelty detector")
            self.use_stub = True
    
    def compute_weirdness(self, held_object: HeldObject) -> float:
        """Compute weirdness score for a held object.
        
        Args:
            held_object: HeldObject with embedding
            
        Returns:
            Weirdness score (0-1), higher = more unusual
            Returns 0.5 if embedding unavailable
        """
        start_time = time.time()
        
        # Get embedding
        embedding = getattr(held_object, 'embedding', None)
        
        if embedding is None:
            logger.debug("No embedding available for weirdness computation")
            return 0.5  # Neutral score
        
        # Compute weirdness
        if self.use_stub:
            score = self._compute_weirdness_stub(embedding)
        else:
            score = self._compute_weirdness_svm(embedding)
        
        # Update statistics
        self.total_evaluations += 1
        self.total_evaluation_time += time.time() - start_time
        
        if score > self.weirdness_threshold:
            self.unusual_count += 1
        else:
            self.normal_count += 1
        
        # Store weirdness score in held_object
        held_object.weirdness_score = score
        
        return score
    
    def _compute_weirdness_svm(self, embedding: np.ndarray) -> float:
        """Compute weirdness using One-Class SVM.
        
        Args:
            embedding: 960-dim feature vector
            
        Returns:
            Weirdness score (0-1)
        """
        try:
            # Normalize embedding
            embedding_2d = embedding.reshape(1, -1)
            embedding_scaled = self.scaler.transform(embedding_2d)
            
            # Get SVM decision value
            decision_value = self.svm.decision_function(embedding_scaled)[0]
            
            # Convert to weirdness score using sigmoid
            # Negative decision = unusual, positive = normal
            # weirdness_score = 1 / (1 + exp(decision_value))
            weirdness_score = 1 / (1 + np.exp(decision_value))
            
            return float(weirdness_score)
            
        except Exception as e:
            logger.warning(f"SVM weirdness computation failed: {e}, using Mahalanobis fallback")
            return self._compute_weirdness_mahalanobis(embedding)
    
    def _compute_weirdness_mahalanobis(self, embedding: np.ndarray) -> float:
        """Compute weirdness using Mahalanobis distance (fallback).
        
        Args:
            embedding: 960-dim feature vector
            
        Returns:
            Weirdness score (0-1)
        """
        try:
            if self.mean is None or self.cov_inv is None:
                logger.warning("Mahalanobis statistics not available")
                return 0.5
            
            # Compute Mahalanobis distance
            centered = embedding - self.mean
            distance = np.sqrt(centered @ self.cov_inv @ centered)
            
            # Normalize by threshold
            # distance > threshold => unusual
            weirdness_score = np.clip(distance / self.mahalanobis_threshold, 0, 1)
            
            return float(weirdness_score)
            
        except Exception as e:
            logger.error(f"Mahalanobis weirdness computation failed: {e}")
            return 0.5
    
    def _compute_weirdness_stub(self, embedding: np.ndarray) -> float:
        """Stub weirdness computation using embedding statistics.
        
        Args:
            embedding: Feature vector
            
        Returns:
            Pseudo-random weirdness score
        """
        # Use embedding statistics for pseudo-random score
        mean_val = np.mean(embedding)
        std_val = np.std(embedding)
        
        # Hash-like score based on statistics
        score = (abs(mean_val) + std_val) % 1.0
        
        # Bias towards normal (most objects are normal)
        score = score * 0.6  # Scale to [0, 0.6] range
        
        return float(score)
    
    def is_unusual(self, held_object: HeldObject) -> bool:
        """Check if held object is unusual.
        
        Args:
            held_object: HeldObject with weirdness score
            
        Returns:
            True if weirdness score > threshold
        """
        weirdness_score = getattr(held_object, 'weirdness_score', None)
        
        if weirdness_score is None:
            # Compute if not already done
            weirdness_score = self.compute_weirdness(held_object)
        
        return weirdness_score > self.weirdness_threshold
    
    def get_stats(self) -> dict:
        """Get novelty detection statistics.
        
        Returns:
            dict: Statistics
        """
        avg_time_ms = 0.0
        if self.total_evaluations > 0:
            avg_time_ms = (self.total_evaluation_time / self.total_evaluations) * 1000
        
        unusual_rate = 0.0
        if self.total_evaluations > 0:
            unusual_rate = self.unusual_count / self.total_evaluations
        
        return {
            'total_evaluations': self.total_evaluations,
            'total_time': self.total_evaluation_time,
            'avg_time_ms': avg_time_ms,
            'unusual_count': self.unusual_count,
            'normal_count': self.normal_count,
            'unusual_rate': unusual_rate,
            'threshold': self.weirdness_threshold,
            'use_stub': self.use_stub
        }
    
    def reset_stats(self):
        """Reset novelty detection statistics."""
        self.total_evaluations = 0
        self.total_evaluation_time = 0.0
        self.unusual_count = 0
        self.normal_count = 0
        logger.info("Novelty detector statistics reset")


def benchmark_novelty_detector(detector: NoveltyDetector,
                               test_embeddings: np.ndarray,
                               num_runs: int = 1000) -> dict:
    """Benchmark novelty detector performance.
    
    Args:
        detector: NoveltyDetector instance
        test_embeddings: (N, 960) array of test embeddings
        num_runs: Number of benchmark iterations
        
    Returns:
        dict: Benchmark results
    """
    logger.info(f"Benchmarking novelty detector with {len(test_embeddings)} samples, {num_runs} runs")
    
    # Create mock HeldObject instances
    from ..models.entities import HeldObject, BoundingBox
    
    held_objects = []
    for embedding in test_embeddings:
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        held_obj = HeldObject(bbox=bbox, objectness_score=0.8)
        held_obj.embedding = embedding
        held_objects.append(held_obj)
    
    start_time = time.time()
    
    weirdness_scores = []
    for _ in range(num_runs):
        for held_obj in held_objects:
            score = detector.compute_weirdness(held_obj)
            weirdness_scores.append(score)
    
    total_time = time.time() - start_time
    total_evaluations = num_runs * len(test_embeddings)
    
    stats = detector.get_stats()
    
    return {
        'total_evaluations': total_evaluations,
        'total_time': total_time,
        'avg_time_ms': (total_time / total_evaluations) * 1000,
        'evaluations_per_second': total_evaluations / total_time,
        'weirdness_scores': {
            'mean': np.mean(weirdness_scores),
            'std': np.std(weirdness_scores),
            'min': np.min(weirdness_scores),
            'max': np.max(weirdness_scores)
        },
        'detector_stats': stats
    }
