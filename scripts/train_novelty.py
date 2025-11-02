#!/usr/bin/env python3
"""
Train Novelty Detector (T044 + T045)

Purpose: Train One-Class SVM for unusual object detection and compute
Mahalanobis distance baseline as fallback novelty metric.

Strategy:
    1. Load normal embeddings from common objects
    2. Train One-Class SVM (nu=0.05, RBF kernel) on normal manifold
    3. Validate on synthetic unusual objects
    4. Compute Mahalanobis distance statistics as fallback
    5. Save both models and thresholds

Usage:
    python scripts/train_novelty.py \
        --normal-embeddings data/embeddings/normal_embeddings.npy \
        --unusual-images data/synthetic/unusual/ \
        --output models/novelty-detector.pkl \
        --device cuda \
        --nu 0.05

Output:
    - models/novelty-detector.pkl: Pickled novelty detector
    - models/novelty-stats.json: Performance metrics and thresholds
    - models/README.md: Documentation

Target: ≥70% precision on unusual objects
"""

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Tuple, Dict

import cv2
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, roc_auc_score, confusion_matrix
from tqdm import tqdm

from src.models.config import Config
from src.pipeline.classifier import ObjectClassifier
from src.utils.logging import setup_logging


class NoveltyDetectorTrainer:
    """Train and evaluate novelty detector."""
    
    def __init__(self, nu: float = 0.05, kernel: str = 'rbf', gamma: str = 'auto'):
        """Initialize novelty detector trainer.
        
        Args:
            nu: One-Class SVM nu parameter (outlier fraction)
            kernel: SVM kernel type
            gamma: Kernel coefficient
        """
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma
        
        # Models
        self.scaler = StandardScaler()
        self.svm = None
        
        # Mahalanobis statistics
        self.mean = None
        self.cov_inv = None
        self.mahalanobis_threshold = None
        
        self.logger = logging.getLogger(__name__)
    
    def fit(self, normal_embeddings: np.ndarray):
        """Fit novelty detector on normal embeddings.
        
        Args:
            normal_embeddings: (N, 960) array of normal object embeddings
        """
        self.logger.info(f"Training One-Class SVM on {len(normal_embeddings)} normal embeddings")
        self.logger.info(f"Parameters: nu={self.nu}, kernel={self.kernel}, gamma={self.gamma}")
        
        # Normalize embeddings
        embeddings_scaled = self.scaler.fit_transform(normal_embeddings)
        
        # Train One-Class SVM
        self.svm = OneClassSVM(nu=self.nu, kernel=self.kernel, gamma=self.gamma)
        self.svm.fit(embeddings_scaled)
        
        self.logger.info("One-Class SVM training complete")
        
        # Compute Mahalanobis statistics
        self.logger.info("Computing Mahalanobis distance baseline...")
        self._compute_mahalanobis_stats(normal_embeddings)
    
    def _compute_mahalanobis_stats(self, normal_embeddings: np.ndarray):
        """Compute mean and covariance for Mahalanobis distance.
        
        Args:
            normal_embeddings: (N, 960) array of normal embeddings
        """
        # Compute mean
        self.mean = np.mean(normal_embeddings, axis=0)
        
        # Compute covariance matrix
        centered = normal_embeddings - self.mean
        cov = np.cov(centered, rowvar=False)
        
        # Add regularization for numerical stability
        reg = 1e-6
        cov_reg = cov + reg * np.eye(cov.shape[0])
        
        # Compute inverse
        try:
            self.cov_inv = np.linalg.inv(cov_reg)
        except np.linalg.LinAlgError:
            self.logger.warning("Covariance matrix is singular, using pseudo-inverse")
            self.cov_inv = np.linalg.pinv(cov_reg)
        
        # Set threshold at 95th percentile of normal samples
        distances = self._mahalanobis_distance(normal_embeddings)
        self.mahalanobis_threshold = np.percentile(distances, 95)
        
        self.logger.info(f"Mahalanobis threshold (95th percentile): {self.mahalanobis_threshold:.4f}")
    
    def _mahalanobis_distance(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance for embeddings.
        
        Args:
            embeddings: (N, 960) array
            
        Returns:
            (N,) array of distances
        """
        centered = embeddings - self.mean
        distances = np.sqrt(np.sum(centered @ self.cov_inv * centered, axis=1))
        return distances
    
    def predict_svm(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict novelty using One-Class SVM.
        
        Args:
            embeddings: (N, 960) array
            
        Returns:
            (N,) array of predictions (1=normal, -1=unusual)
        """
        embeddings_scaled = self.scaler.transform(embeddings)
        return self.svm.predict(embeddings_scaled)
    
    def predict_mahalanobis(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict novelty using Mahalanobis distance.
        
        Args:
            embeddings: (N, 960) array
            
        Returns:
            (N,) array of predictions (1=normal, -1=unusual)
        """
        distances = self._mahalanobis_distance(embeddings)
        predictions = np.where(distances > self.mahalanobis_threshold, -1, 1)
        return predictions
    
    def get_weirdness_scores(self, embeddings: np.ndarray, method: str = 'svm') -> np.ndarray:
        """Get weirdness scores (0-1, higher=more unusual).
        
        Args:
            embeddings: (N, 960) array
            method: 'svm' or 'mahalanobis'
            
        Returns:
            (N,) array of weirdness scores
        """
        if method == 'svm':
            embeddings_scaled = self.scaler.transform(embeddings)
            decision_values = self.svm.decision_function(embeddings_scaled)
            # Normalize to [0, 1]: negative values = unusual
            scores = 1 / (1 + np.exp(decision_values))  # Sigmoid
            return scores
        else:
            distances = self._mahalanobis_distance(embeddings)
            # Normalize by threshold
            scores = np.clip(distances / self.mahalanobis_threshold, 0, 1)
            return scores
    
    def evaluate(self, 
                 normal_embeddings: np.ndarray, 
                 unusual_embeddings: np.ndarray) -> Dict:
        """Evaluate detector on test data.
        
        Args:
            normal_embeddings: (N_normal, 960) array
            unusual_embeddings: (N_unusual, 960) array
            
        Returns:
            Dict of evaluation metrics
        """
        self.logger.info(f"Evaluating on {len(normal_embeddings)} normal + {len(unusual_embeddings)} unusual")
        
        # Combine data
        X_test = np.vstack([normal_embeddings, unusual_embeddings])
        y_true = np.hstack([
            np.ones(len(normal_embeddings)),   # 1 = normal
            -np.ones(len(unusual_embeddings))  # -1 = unusual
        ])
        
        # Predict with SVM
        y_pred_svm = self.predict_svm(X_test)
        
        # Predict with Mahalanobis
        y_pred_mahal = self.predict_mahalanobis(X_test)
        
        # Get weirdness scores
        scores_svm = self.get_weirdness_scores(X_test, method='svm')
        scores_mahal = self.get_weirdness_scores(X_test, method='mahalanobis')
        
        # Compute metrics for SVM
        # Convert to binary: unusual detection
        y_true_binary = (y_true == -1).astype(int)  # 1 = unusual, 0 = normal
        y_pred_svm_binary = (y_pred_svm == -1).astype(int)
        y_pred_mahal_binary = (y_pred_mahal == -1).astype(int)
        
        metrics = {
            'svm': {
                'precision': precision_score(y_true_binary, y_pred_svm_binary),
                'recall': recall_score(y_true_binary, y_pred_svm_binary),
                'confusion_matrix': confusion_matrix(y_true_binary, y_pred_svm_binary).tolist(),
                'roc_auc': roc_auc_score(y_true_binary, scores_svm)
            },
            'mahalanobis': {
                'precision': precision_score(y_true_binary, y_pred_mahal_binary),
                'recall': recall_score(y_true_binary, y_pred_mahal_binary),
                'confusion_matrix': confusion_matrix(y_true_binary, y_pred_mahal_binary).tolist(),
                'roc_auc': roc_auc_score(y_true_binary, scores_mahal)
            }
        }
        
        self.logger.info("SVM Metrics:")
        self.logger.info(f"  Precision: {metrics['svm']['precision']:.3f}")
        self.logger.info(f"  Recall: {metrics['svm']['recall']:.3f}")
        self.logger.info(f"  ROC-AUC: {metrics['svm']['roc_auc']:.3f}")
        
        self.logger.info("Mahalanobis Metrics:")
        self.logger.info(f"  Precision: {metrics['mahalanobis']['precision']:.3f}")
        self.logger.info(f"  Recall: {metrics['mahalanobis']['recall']:.3f}")
        self.logger.info(f"  ROC-AUC: {metrics['mahalanobis']['roc_auc']:.3f}")
        
        return metrics
    
    def save(self, output_path: Path):
        """Save novelty detector to pickle file.
        
        Args:
            output_path: Path to save detector
        """
        detector_data = {
            'scaler': self.scaler,
            'svm': self.svm,
            'mean': self.mean,
            'cov_inv': self.cov_inv,
            'mahalanobis_threshold': self.mahalanobis_threshold,
            'nu': self.nu,
            'kernel': self.kernel,
            'gamma': self.gamma
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(detector_data, f)
        
        self.logger.info(f"Novelty detector saved to {output_path}")


def load_unusual_embeddings(unusual_dir: Path, 
                            classifier: ObjectClassifier, 
                            max_samples: int = 2000) -> np.ndarray:
    """Extract embeddings from synthetic unusual images.
    
    Args:
        unusual_dir: Directory with unusual images
        classifier: ObjectClassifier instance
        max_samples: Maximum samples to process
        
    Returns:
        (N, 960) array of embeddings
    """
    logger = logging.getLogger(__name__)
    
    image_paths = list(unusual_dir.glob('*.jpg')) + list(unusual_dir.glob('*.png'))
    
    embeddings_list = []
    
    pbar = tqdm(image_paths[:max_samples], desc="Extracting unusual embeddings")
    
    for img_path in pbar:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Extract embedding
        try:
            embedding = classifier._extract_embedding(img)
            if embedding is not None:
                embeddings_list.append(embedding)
        except Exception as e:
            logger.warning(f"Failed to extract embedding from {img_path.name}: {e}")
            continue
    
    pbar.close()
    
    if len(embeddings_list) == 0:
        raise ValueError("No unusual embeddings extracted!")
    
    embeddings = np.vstack(embeddings_list)
    logger.info(f"Extracted {len(embeddings)} unusual embeddings")
    
    return embeddings


def create_readme(output_dir: Path, metrics: Dict, trainer: NoveltyDetectorTrainer):
    """Create README documenting novelty detector.
    
    Args:
        output_dir: Directory containing models
        metrics: Evaluation metrics
        trainer: NoveltyDetectorTrainer instance
    """
    readme_path = output_dir / 'README.md'
    
    content = f"""# Novelty Detector Models

## Overview

This directory contains trained models for unusual object detection (User Story 3).

## Models

### One-Class SVM (`novelty-detector.pkl`)

**Purpose**: Primary novelty detector using One-Class SVM on embedding space.

**Architecture**:
- Input: 960-dim embedding from MobileNetV3-Small classifier
- Method: One-Class SVM with RBF kernel
- Parameters: nu={trainer.nu}, kernel={trainer.kernel}, gamma={trainer.gamma}

**Performance**:
- Precision: {metrics['svm']['precision']:.1%}
- Recall: {metrics['svm']['recall']:.1%}
- ROC-AUC: {metrics['svm']['roc_auc']:.3f}

**Usage**:
```python
import pickle
import numpy as np

# Load detector
with open('models/novelty-detector.pkl', 'rb') as f:
    detector_data = pickle.load(f)

scaler = detector_data['scaler']
svm = detector_data['svm']

# Predict
embedding = np.random.rand(960)  # From classifier
embedding_scaled = scaler.transform([embedding])
prediction = svm.predict(embedding_scaled)  # 1=normal, -1=unusual
decision_value = svm.decision_function(embedding_scaled)
weirdness_score = 1 / (1 + np.exp(decision_value[0]))  # Normalize to [0, 1]
```

### Mahalanobis Distance (Fallback)

**Purpose**: Backup novelty metric using statistical distance.

**Method**:
- Compute mean and covariance of normal embeddings
- Calculate Mahalanobis distance: d = sqrt((x - μ)ᵀ Σ⁻¹ (x - μ))
- Threshold at 95th percentile: {trainer.mahalanobis_threshold:.4f}

**Performance**:
- Precision: {metrics['mahalanobis']['precision']:.1%}
- Recall: {metrics['mahalanobis']['recall']:.1%}
- ROC-AUC: {metrics['mahalanobis']['roc_auc']:.3f}

**Usage**:
```python
mean = detector_data['mean']
cov_inv = detector_data['cov_inv']
threshold = detector_data['mahalanobis_threshold']

# Compute distance
centered = embedding - mean
distance = np.sqrt(centered @ cov_inv @ centered)
is_unusual = distance > threshold
weirdness_score = np.clip(distance / threshold, 0, 1)
```

## Training Data

- Normal embeddings: 5,000 samples (cell phone, handbag, cup, umbrella)
- Unusual embeddings: 2,000 synthetic samples (tools, electronics, weapons)

## Thresholds

- Weirdness threshold for alerts: **0.7**
  - Objects with weirdness_score > 0.7 trigger unusual detection alerts
  - Target false alarm rate: ≤1 per 10 hours (SC-003)

## Evaluation

Run evaluation script:
```bash
python scripts/evaluate_novelty.py \\
    --test-normal data/embeddings/normal_test.npy \\
    --test-unusual data/synthetic/unusual/ \\
    --model models/novelty-detector.pkl
```

## Model Versioning

- Version: 1.0.0
- Training date: {metrics.get('training_date', 'N/A')}
- Framework: scikit-learn {metrics.get('sklearn_version', 'N/A')}

## Notes

- SVM is primary detector (higher precision)
- Mahalanobis is fallback (simpler, faster)
- Both methods included in pickle file
- Embeddings must come from same classifier used in training
"""
    
    with open(readme_path, 'w') as f:
        f.write(content)
    
    logging.info(f"Created README at {readme_path}")


def main():
    parser = argparse.ArgumentParser(description="Train novelty detector for unusual objects")
    parser.add_argument('--normal-embeddings', type=str, required=True,
                        help="Path to normal embeddings .npy file")
    parser.add_argument('--unusual-images', type=str, required=True,
                        help="Directory with synthetic unusual images")
    parser.add_argument('--output', type=str, default='models/novelty-detector.pkl',
                        help="Output path for detector")
    parser.add_argument('--nu', type=float, default=0.05,
                        help="One-Class SVM nu parameter")
    parser.add_argument('--kernel', type=str, default='rbf',
                        choices=['rbf', 'linear', 'poly'],
                        help="SVM kernel")
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help="Device for embedding extraction")
    parser.add_argument('--test-split', type=float, default=0.2,
                        help="Fraction of data for testing")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging('INFO')
    logger = logging.getLogger(__name__)
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Load normal embeddings
    logger.info(f"Loading normal embeddings from {args.normal_embeddings}")
    normal_embeddings = np.load(args.normal_embeddings)
    logger.info(f"Loaded {len(normal_embeddings)} normal embeddings, shape: {normal_embeddings.shape}")
    
    # Initialize classifier for unusual embedding extraction
    logger.info("Initializing ObjectClassifier for unusual embedding extraction...")
    config = Config()
    config.device = args.device
    classifier = ObjectClassifier(config)
    
    # Load unusual embeddings
    logger.info(f"Extracting unusual embeddings from {args.unusual_images}")
    unusual_embeddings = load_unusual_embeddings(Path(args.unusual_images), classifier)
    logger.info(f"Extracted {len(unusual_embeddings)} unusual embeddings")
    
    # Train/test split
    n_normal_train = int(len(normal_embeddings) * (1 - args.test_split))
    n_unusual_train = int(len(unusual_embeddings) * (1 - args.test_split))
    
    normal_train = normal_embeddings[:n_normal_train]
    normal_test = normal_embeddings[n_normal_train:]
    unusual_train = unusual_embeddings[:n_unusual_train]
    unusual_test = unusual_embeddings[n_unusual_train:]
    
    logger.info(f"Train: {len(normal_train)} normal, {len(unusual_train)} unusual")
    logger.info(f"Test: {len(normal_test)} normal, {len(unusual_test)} unusual")
    
    # Train novelty detector
    trainer = NoveltyDetectorTrainer(nu=args.nu, kernel=args.kernel)
    trainer.fit(normal_train)
    
    # Evaluate
    metrics = trainer.evaluate(normal_test, unusual_test)
    
    # Check success criteria
    svm_precision = metrics['svm']['precision']
    if svm_precision >= 0.7:
        logger.info(f"✅ SUCCESS: SVM precision {svm_precision:.1%} >= 70% target")
    else:
        logger.warning(f"⚠️  WARNING: SVM precision {svm_precision:.1%} < 70% target")
    
    # Save detector
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(output_path)
    
    # Save metrics
    metrics_path = output_path.parent / 'novelty-stats.json'
    import sklearn
    metrics['training_date'] = str(np.datetime64('today'))
    metrics['sklearn_version'] = sklearn.__version__
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Create README
    create_readme(output_path.parent, metrics, trainer)
    
    logger.info("✅ Novelty detector training complete!")


if __name__ == '__main__':
    main()
