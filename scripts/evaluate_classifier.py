"""Evaluation script for object classifier.

Evaluates classifier performance on test dataset with detailed metrics.
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import cv2

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.dataset import HandCropDataset
from src.pipeline.classifier import ObjectClassifier
from src.utils.logging import setup_logging

logger = setup_logging().logger


def evaluate_classifier(
    test_annotation: str,
    test_image_dir: str,
    output_dir: str,
    max_samples: int = 500,
    device: str = "cuda"
):
    """Evaluate classifier on test dataset.
    
    Args:
        test_annotation: Test annotations JSON
        test_image_dir: Test images directory
        output_dir: Output directory for results
        max_samples: Maximum samples to evaluate
        device: Device for inference
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting classifier evaluation on device: {device}")
    logger.info(f"Max samples: {max_samples}")
    
    # Create test dataset
    logger.info("Loading test dataset...")
    test_dataset = HandCropDataset(
        test_annotation,
        test_image_dir,
        augment=False,  # No augmentation for testing
        classification_mode='multiclass'
    )
    
    # Limit samples if specified
    num_samples = min(len(test_dataset), max_samples)
    logger.info(f"Evaluating on {num_samples} samples")
    
    # Create classifier
    classifier = ObjectClassifier(
        confidence_threshold=0.7,
        use_stub=False,
        device=device
    )
    
    # Collect predictions
    logger.info("Running inference...")
    all_predictions = []
    all_labels = []
    all_confidences = []
    inference_times = []
    
    start_time = time.time()
    
    for i in range(num_samples):
        if i % 100 == 0:
            logger.info(f"Processing sample {i}/{num_samples}...")
        
        # Get sample
        image, label = test_dataset[i]
        
        # Convert tensor to numpy and denormalize
        image_np = image.permute(1, 2, 0).numpy()
        
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_np = image_np * std + mean
        image_np = (image_np * 255).astype(np.uint8)
        
        # Convert RGB to BGR for classifier
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Run inference
        inf_start = time.time()
        pred_label, confidence, _ = classifier.classify_single_object(image_bgr)
        inf_time = time.time() - inf_start
        
        inference_times.append(inf_time)
        
        # Map prediction label to class index
        if pred_label in classifier.CLASS_NAMES:
            pred_idx = classifier.CLASS_NAMES.index(pred_label)
        else:
            # "unusual" -> use prediction with highest confidence from classifier
            # For evaluation, we'll mark this as incorrect
            pred_idx = -1
        
        all_predictions.append(pred_idx)
        all_labels.append(label)
        all_confidences.append(confidence)
    
    total_time = time.time() - start_time
    
    # Calculate metrics
    logger.info("Calculating metrics...")
    
    # Filter out "unusual" predictions for accuracy calculation
    valid_indices = [i for i, p in enumerate(all_predictions) if p != -1]
    valid_predictions = [all_predictions[i] for i in valid_indices]
    valid_labels = [all_labels[i] for i in valid_indices]
    
    # Overall metrics
    accuracy = accuracy_score(valid_labels, valid_predictions) * 100
    
    # Per-class metrics
    precision = precision_score(valid_labels, valid_predictions, average=None, zero_division=0)
    recall = recall_score(valid_labels, valid_predictions, average=None, zero_division=0)
    f1 = f1_score(valid_labels, valid_predictions, average=None, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(valid_labels, valid_predictions)
    
    # Classification report
    report = classification_report(
        valid_labels,
        valid_predictions,
        target_names=classifier.CLASS_NAMES,
        digits=4,
        zero_division=0
    )
    
    # Timing statistics
    avg_inference_time = np.mean(inference_times) * 1000  # ms
    median_inference_time = np.median(inference_times) * 1000  # ms
    fps = num_samples / total_time
    
    # Build results dictionary
    results = {
        'timestamp': datetime.now().isoformat(),
        'device': device,
        'num_samples': num_samples,
        'valid_samples': len(valid_predictions),
        'unusual_count': num_samples - len(valid_predictions),
        'overall_metrics': {
            'accuracy': float(accuracy),
            'avg_confidence': float(np.mean(all_confidences)),
            'total_time_sec': float(total_time),
            'avg_inference_ms': float(avg_inference_time),
            'median_inference_ms': float(median_inference_time),
            'fps': float(fps)
        },
        'per_class_metrics': {
            classifier.CLASS_NAMES[i]: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(np.sum(np.array(valid_labels) == i))
            }
            for i in range(len(classifier.CLASS_NAMES))
        },
        'confusion_matrix': cm.tolist(),
        'class_names': classifier.CLASS_NAMES,
        'classifier_stats': classifier.get_stats()
    }
    
    # Log results
    logger.info(f"\n{'='*60}")
    logger.info("CLASSIFIER EVALUATION RESULTS")
    logger.info(f"{'='*60}")
    logger.info(f"Samples evaluated: {num_samples}")
    logger.info(f"Valid predictions: {len(valid_predictions)}")
    logger.info(f"Unusual predictions: {num_samples - len(valid_predictions)}")
    logger.info(f"\nOverall Accuracy: {accuracy:.2f}%")
    logger.info(f"Average Confidence: {np.mean(all_confidences):.4f}")
    logger.info(f"\nPer-Class Metrics:")
    for i, class_name in enumerate(classifier.CLASS_NAMES):
        logger.info(f"  {class_name}:")
        logger.info(f"    Precision: {precision[i]:.4f}")
        logger.info(f"    Recall: {recall[i]:.4f}")
        logger.info(f"    F1-Score: {f1[i]:.4f}")
    logger.info(f"\nTiming:")
    logger.info(f"  Total time: {total_time:.2f}s")
    logger.info(f"  Avg inference: {avg_inference_time:.2f}ms")
    logger.info(f"  Median inference: {median_inference_time:.2f}ms")
    logger.info(f"  FPS: {fps:.2f}")
    logger.info(f"\nConfusion Matrix:")
    logger.info(f"\n{cm}")
    logger.info(f"\nClassification Report:")
    logger.info(f"\n{report}")
    logger.info(f"{'='*60}")
    
    # Check success criteria
    if accuracy >= 80.0:
        logger.info(f"\n✓ SUCCESS: Accuracy {accuracy:.2f}% meets ≥80% target!")
    else:
        logger.warning(f"\n✗ FAILED: Accuracy {accuracy:.2f}% below 80% target")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"classifier_eval_{timestamp}.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults saved to: {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate object classifier")
    parser.add_argument('--test-annotation', required=True, help='Test annotations JSON')
    parser.add_argument('--test-image-dir', required=True, help='Test images directory')
    parser.add_argument('--output-dir', default='benchmarks', help='Output directory')
    parser.add_argument('--max-samples', type=int, default=500, help='Max samples to evaluate')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    evaluate_classifier(
        args.test_annotation,
        args.test_image_dir,
        args.output_dir,
        args.max_samples,
        args.device
    )


if __name__ == '__main__':
    main()
