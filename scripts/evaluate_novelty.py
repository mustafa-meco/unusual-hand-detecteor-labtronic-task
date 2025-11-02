#!/usr/bin/env python3
"""
Evaluate Novelty Detector (T051)

Purpose: Evaluate novelty detector performance on test dataset with unusual objects.
Computes precision, recall, ROC-AUC, and false alarm rate.

Usage:
    python scripts/evaluate_novelty.py \
        --test-normal data/embeddings/normal_test.npy \
        --test-unusual data/synthetic/unusual/ \
        --model models/novelty-detector.pkl \
        --output benchmarks/novelty_eval_{timestamp}.json \
        --device cuda

Success Criteria:
    - Precision ≥70% on unusual objects
    - False alarm rate ≤1 per 10 hours (video at 30 FPS = 1,080,000 frames)

Output:
    - JSON report with metrics
    - ROC curve data
    - Confusion matrix
    - Per-threshold statistics
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, List

import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve
)
from tqdm import tqdm

from src.models.config import Config
from src.pipeline.classifier import ObjectClassifier
from src.pipeline.novelty_detector import NoveltyDetector
from src.utils.logging import setup_logging


def load_test_embeddings(normal_path: Path, unusual_dir: Path, classifier: ObjectClassifier) -> Tuple[np.ndarray, np.ndarray]:
    """Load test embeddings for normal and unusual objects.
    
    Args:
        normal_path: Path to normal test embeddings .npy
        unusual_dir: Directory with unusual test images
        classifier: ObjectClassifier for extracting embeddings
        
    Returns:
        (normal_embeddings, unusual_embeddings)
    """
    logger = logging.getLogger(__name__)
    
    # Load normal embeddings
    logger.info(f"Loading normal test embeddings from {normal_path}")
    normal_embeddings = np.load(normal_path)
    logger.info(f"Loaded {len(normal_embeddings)} normal embeddings")
    
    # Load unusual embeddings
    logger.info(f"Extracting unusual embeddings from {unusual_dir}")
    unusual_embeddings = []
    
    image_paths = list(unusual_dir.glob('*.jpg')) + list(unusual_dir.glob('*.png'))
    
    for img_path in tqdm(image_paths, desc="Extracting unusual embeddings"):
        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        try:
            embedding = classifier._extract_embedding(img)
            if embedding is not None:
                unusual_embeddings.append(embedding)
        except Exception as e:
            logger.warning(f"Failed to extract embedding from {img_path.name}: {e}")
            continue
    
    unusual_embeddings = np.vstack(unusual_embeddings)
    logger.info(f"Extracted {len(unusual_embeddings)} unusual embeddings")
    
    return normal_embeddings, unusual_embeddings


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> Dict:
    """Compute comprehensive evaluation metrics.
    
    Args:
        y_true: True labels (1=unusual, 0=normal)
        y_pred: Predicted labels
        y_scores: Weirdness scores (0-1)
        
    Returns:
        Dict of metrics
    """
    # Basic metrics
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    # ROC metrics
    roc_auc = roc_auc_score(y_true, y_scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    
    # Precision-Recall curve
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true, y_scores)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # False alarm rate (false positives per frame)
    # Target: ≤1 false alarm per 10 hours @ 30 FPS = 1,080,000 frames
    # So FPR should be ≤ 1/1,080,000 ≈ 9.26e-7
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # Calculate false alarms per 10 hours
    frames_per_10h = 30 * 60 * 60 * 10  # 1,080,000
    false_alarms_per_10h = false_alarm_rate * frames_per_10h
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'true_positives': int(tp),
        'false_positives': int(fp),
        'true_negatives': int(tn),
        'false_negatives': int(fn),
        'false_alarm_rate': float(false_alarm_rate),
        'false_alarms_per_10h': float(false_alarms_per_10h),
        'roc_curve': {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist()
        },
        'pr_curve': {
            'precision': pr_precision.tolist(),
            'recall': pr_recall.tolist(),
            'thresholds': pr_thresholds.tolist()
        }
    }


def evaluate_at_multiple_thresholds(normal_embeddings: np.ndarray,
                                    unusual_embeddings: np.ndarray,
                                    detector: NoveltyDetector,
                                    thresholds: List[float]) -> List[Dict]:
    """Evaluate detector at multiple weirdness thresholds.
    
    Args:
        normal_embeddings: Normal test embeddings
        unusual_embeddings: Unusual test embeddings
        detector: NoveltyDetector instance
        thresholds: List of weirdness thresholds to evaluate
        
    Returns:
        List of metric dicts, one per threshold
    """
    logger = logging.getLogger(__name__)
    
    # Create mock HeldObjects for evaluation
    from src.models.entities import HeldObject, BoundingBox
    
    all_embeddings = np.vstack([normal_embeddings, unusual_embeddings])
    y_true = np.hstack([
        np.zeros(len(normal_embeddings)),  # 0 = normal
        np.ones(len(unusual_embeddings))   # 1 = unusual
    ])
    
    # Compute weirdness scores for all samples
    logger.info("Computing weirdness scores...")
    weirdness_scores = []
    
    for embedding in tqdm(all_embeddings, desc="Computing scores"):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        held_obj = HeldObject(bbox=bbox, objectness_score=0.8)
        held_obj.embedding = embedding
        
        score = detector.compute_weirdness(held_obj)
        weirdness_scores.append(score)
    
    weirdness_scores = np.array(weirdness_scores)
    
    # Evaluate at each threshold
    results = []
    
    for threshold in thresholds:
        y_pred = (weirdness_scores > threshold).astype(int)
        
        metrics = compute_metrics(y_true, y_pred, weirdness_scores)
        metrics['threshold'] = threshold
        
        results.append(metrics)
        
        logger.info(f"Threshold {threshold:.2f}: Precision={metrics['precision']:.3f}, "
                   f"Recall={metrics['recall']:.3f}, F1={metrics['f1_score']:.3f}, "
                   f"False alarms/10h={metrics['false_alarms_per_10h']:.2f}")
    
    return results


def check_success_criteria(metrics: Dict, threshold: float) -> Dict[str, bool]:
    """Check if success criteria are met.
    
    Args:
        metrics: Evaluation metrics at target threshold
        threshold: Target threshold (0.7)
        
    Returns:
        Dict of criteria checks
    """
    checks = {
        'precision_70_percent': metrics['precision'] >= 0.70,
        'false_alarms_1_per_10h': metrics['false_alarms_per_10h'] <= 1.0,
        'threshold_correct': abs(threshold - 0.7) < 0.01
    }
    
    checks['all_passed'] = all(checks.values())
    
    return checks


def main():
    parser = argparse.ArgumentParser(description="Evaluate novelty detector performance")
    parser.add_argument('--test-normal', type=str, required=True,
                        help="Path to normal test embeddings .npy file")
    parser.add_argument('--test-unusual', type=str, required=True,
                        help="Directory with unusual test images")
    parser.add_argument('--model', type=str, default='models/novelty-detector.pkl',
                        help="Path to novelty detector model")
    parser.add_argument('--output', type=str, default=None,
                        help="Output path for evaluation report (auto-generated if not provided)")
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                        help="Device for embedding extraction")
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=[0.5, 0.6, 0.7, 0.8, 0.9],
                        help="Weirdness thresholds to evaluate")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging('INFO')
    logger = logging.getLogger(__name__)
    
    logger.info("Starting novelty detector evaluation...")
    
    # Initialize classifier for embedding extraction
    logger.info("Initializing ObjectClassifier...")
    config = Config()
    config.device = args.device
    classifier = ObjectClassifier(config)
    
    # Load test embeddings
    normal_embeddings, unusual_embeddings = load_test_embeddings(
        Path(args.test_normal),
        Path(args.test_unusual),
        classifier
    )
    
    # Initialize novelty detector
    logger.info(f"Loading novelty detector from {args.model}")
    detector = NoveltyDetector(model_path=args.model)
    
    if detector.use_stub:
        logger.error("Cannot evaluate stub novelty detector!")
        logger.error("Please train model first: python scripts/train_novelty.py")
        return
    
    # Evaluate at multiple thresholds
    logger.info(f"Evaluating at thresholds: {args.thresholds}")
    results = evaluate_at_multiple_thresholds(
        normal_embeddings,
        unusual_embeddings,
        detector,
        args.thresholds
    )
    
    # Find metrics at target threshold (0.7)
    target_metrics = None
    for result in results:
        if abs(result['threshold'] - 0.7) < 0.01:
            target_metrics = result
            break
    
    if target_metrics is None:
        logger.warning("Target threshold 0.7 not evaluated, using closest")
        target_metrics = min(results, key=lambda x: abs(x['threshold'] - 0.7))
    
    # Check success criteria
    success_checks = check_success_criteria(target_metrics, target_metrics['threshold'])
    
    # Build report
    report = {
        'evaluation_date': datetime.now().isoformat(),
        'model_path': args.model,
        'test_data': {
            'normal_samples': len(normal_embeddings),
            'unusual_samples': len(unusual_embeddings),
            'total_samples': len(normal_embeddings) + len(unusual_embeddings)
        },
        'target_threshold': 0.7,
        'target_metrics': target_metrics,
        'all_thresholds': results,
        'success_criteria': success_checks
    }
    
    # Save report
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = Path(f"benchmarks/novelty_eval_{timestamp}.json")
    else:
        output_path = Path(args.output)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Evaluation report saved to {output_path}")
    
    # Print summary
    logger.info("\n" + "="*70)
    logger.info("NOVELTY DETECTOR EVALUATION SUMMARY")
    logger.info("="*70)
    logger.info(f"Target Threshold: {target_metrics['threshold']:.2f}")
    logger.info(f"Precision: {target_metrics['precision']:.1%} (target: ≥70%)")
    logger.info(f"Recall: {target_metrics['recall']:.1%}")
    logger.info(f"F1 Score: {target_metrics['f1_score']:.3f}")
    logger.info(f"ROC-AUC: {target_metrics['roc_auc']:.3f}")
    logger.info(f"False Alarms per 10h: {target_metrics['false_alarms_per_10h']:.2f} (target: ≤1.0)")
    logger.info("-"*70)
    logger.info(f"Confusion Matrix:")
    logger.info(f"  TP: {target_metrics['true_positives']}, FP: {target_metrics['false_positives']}")
    logger.info(f"  FN: {target_metrics['false_negatives']}, TN: {target_metrics['true_negatives']}")
    logger.info("="*70)
    
    # Check success
    if success_checks['all_passed']:
        logger.info("✅ SUCCESS: All criteria met!")
    else:
        logger.warning("⚠️  WARNING: Some criteria not met:")
        if not success_checks['precision_70_percent']:
            logger.warning(f"  - Precision {target_metrics['precision']:.1%} < 70%")
        if not success_checks['false_alarms_1_per_10h']:
            logger.warning(f"  - False alarms {target_metrics['false_alarms_per_10h']:.2f} > 1.0 per 10h")
    
    logger.info("✅ Novelty detector evaluation complete!")


if __name__ == '__main__':
    main()
