#!/usr/bin/env python3
"""
Generate baseline data for hand analysis.

This script generates:
1. Skin tone reference histogram from empty hand samples (T004)
2. Empty hand shape statistics (contour complexity, Hu moments) (T005)

Usage:
    python scripts/generate_baselines.py --input-dir data/test_images/empty_hands --output-dir data/baselines
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_hand_images(input_dir: Path) -> List[np.ndarray]:
    """
    Load all hand images from the input directory.
    
    Args:
        input_dir: Directory containing hand crop images
        
    Returns:
        List of BGR images
    """
    images = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    for img_path in sorted(input_dir.glob('*')):
        if img_path.suffix.lower() in image_extensions:
            img = cv2.imread(str(img_path))
            if img is not None:
                images.append(img)
                logger.debug(f"Loaded: {img_path.name} ({img.shape})")
            else:
                logger.warning(f"Failed to load: {img_path.name}")
    
    logger.info(f"Loaded {len(images)} hand images from {input_dir}")
    return images


def generate_skin_tone_histogram(images: List[np.ndarray], output_path: Path) -> None:
    """
    Generate average skin tone histogram from hand images (T004).
    
    Args:
        images: List of BGR hand crop images
        output_path: Path to save the histogram (.npy file)
    """
    logger.info("Generating skin tone histogram...")
    
    # Initialize histogram accumulator
    hist_accumulator = None
    bins = 32  # 32 bins per channel
    
    for idx, img in enumerate(images):
        # Convert to YCrCb
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        
        # Compute 3D histogram (32 bins per channel)
        hist = cv2.calcHist(
            [ycrcb], 
            [0, 1, 2],  # Y, Cr, Cb channels
            None, 
            [bins, bins, bins],  # 32 bins per channel
            [0, 256, 0, 256, 0, 256]  # Range for each channel
        )
        
        # Normalize histogram
        hist = hist / hist.sum()
        
        # Accumulate
        if hist_accumulator is None:
            hist_accumulator = hist
        else:
            hist_accumulator += hist
        
        if (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{len(images)} images")
    
    # Average the histogram
    avg_histogram = hist_accumulator / len(images)
    
    # Normalize to ensure sum = 1.0
    avg_histogram = avg_histogram / avg_histogram.sum()
    
    # Save histogram
    np.save(output_path, avg_histogram)
    logger.info(f"Saved skin tone histogram to {output_path}")
    logger.info(f"Histogram shape: {avg_histogram.shape}, sum: {avg_histogram.sum():.6f}")


def compute_contour_complexity(mask: np.ndarray) -> float:
    """
    Compute contour complexity as (perimeter^2 / area).
    
    Args:
        mask: Binary mask of hand region
        
    Returns:
        Contour complexity value
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return 0.0
    
    # Use largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, closed=True)
    
    if area == 0:
        return 0.0
    
    # Isoperimetric quotient variant
    complexity = (perimeter ** 2) / area
    return complexity


def compute_hu_moments(img: np.ndarray) -> np.ndarray:
    """
    Compute 7 Hu moments for an image.
    
    Args:
        img: BGR or grayscale image
        
    Returns:
        Array of 7 Hu moments
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Compute moments
    moments = cv2.moments(gray)
    
    # Compute Hu moments
    hu = cv2.HuMoments(moments).flatten()
    
    return hu


def generate_empty_hand_statistics(images: List[np.ndarray], output_path: Path) -> None:
    """
    Generate empty hand shape statistics (T005).
    
    Computes:
    - Contour complexity mean and std
    - Hu moments mean and std (7 values each)
    
    Args:
        images: List of BGR hand crop images
        output_path: Path to save the statistics (.json file)
    """
    logger.info("Generating empty hand shape statistics...")
    
    # Use subset of images (recommended: 20-50 samples)
    num_samples = min(50, len(images))
    sample_images = images[:num_samples]
    
    logger.info(f"Using {num_samples} samples for statistics")
    
    contour_complexities = []
    hu_moments_list = []
    
    # Skin segmentation parameters (from config)
    ycrcb_lower = np.array([0, 133, 77], dtype=np.uint8)
    ycrcb_upper = np.array([255, 173, 127], dtype=np.uint8)
    
    for idx, img in enumerate(sample_images):
        # Convert to YCrCb and segment skin
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(ycrcb, ycrcb_lower, ycrcb_upper)
        
        # Compute contour complexity
        complexity = compute_contour_complexity(skin_mask)
        contour_complexities.append(complexity)
        
        # Compute Hu moments
        hu = compute_hu_moments(img)
        hu_moments_list.append(hu)
        
        if (idx + 1) % 10 == 0:
            logger.info(f"Processed {idx + 1}/{num_samples} samples")
    
    # Calculate statistics
    contour_complexities = np.array(contour_complexities)
    hu_moments_array = np.array(hu_moments_list)  # Shape: (num_samples, 7)
    
    stats = {
        'contour_complexity': {
            'mean': float(np.mean(contour_complexities)),
            'std': float(np.std(contour_complexities)),
            'samples': len(contour_complexities)
        },
        'hu_moments': {
            'mean': hu_moments_array.mean(axis=0).tolist(),
            'std': hu_moments_array.std(axis=0).tolist(),
            'samples': len(hu_moments_list)
        }
    }
    
    # Save statistics
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"Saved empty hand statistics to {output_path}")
    logger.info(f"Contour complexity: mean={stats['contour_complexity']['mean']:.2f}, "
                f"std={stats['contour_complexity']['std']:.2f}")
    logger.info(f"Hu moments mean: {[f'{x:.4f}' for x in stats['hu_moments']['mean']]}")


def create_synthetic_empty_hands(output_dir: Path, num_samples: int = 50) -> None:
    """
    Create synthetic empty hand images for testing (if no real data available).
    
    Args:
        output_dir: Directory to save synthetic images
        num_samples: Number of synthetic images to generate
    """
    logger.info(f"Creating {num_samples} synthetic empty hand images...")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i in range(num_samples):
        # Create a synthetic hand-like region (ellipse with skin-like color)
        img = np.zeros((60, 60, 3), dtype=np.uint8)
        
        # Vary the skin tone slightly
        base_color = np.array([150, 140, 180], dtype=np.uint8)  # YCrCb-like
        noise = np.random.randint(-20, 20, size=3)
        color = np.clip(base_color + noise, 0, 255).astype(np.uint8)
        
        # Draw ellipse (hand-like shape)
        center = (30 + np.random.randint(-5, 5), 30 + np.random.randint(-5, 5))
        axes = (20 + np.random.randint(-3, 3), 25 + np.random.randint(-3, 3))
        angle = np.random.randint(0, 180)
        
        cv2.ellipse(img, center, axes, angle, 0, 360, color.tolist(), -1)
        
        # Add slight Gaussian noise
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Save image
        output_path = output_dir / f"synthetic_empty_hand_{i:03d}.png"
        cv2.imwrite(str(output_path), img)
    
    logger.info(f"Created {num_samples} synthetic images in {output_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Generate baseline data for hand analysis')
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=Path('data/test_images/empty_hands'),
        help='Directory containing empty hand images'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('data/baselines'),
        help='Directory to save baseline data'
    )
    parser.add_argument(
        '--create-synthetic',
        action='store_true',
        help='Create synthetic empty hand images if no real data available'
    )
    parser.add_argument(
        '--num-synthetic',
        type=int,
        default=50,
        help='Number of synthetic images to create'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if input directory exists and has images
    if not args.input_dir.exists() or len(list(args.input_dir.glob('*.png'))) == 0:
        if args.create_synthetic:
            logger.warning(f"No images found in {args.input_dir}, creating synthetic data")
            create_synthetic_empty_hands(args.input_dir, args.num_synthetic)
        else:
            logger.error(f"No images found in {args.input_dir}")
            logger.info("Use --create-synthetic to generate synthetic test data")
            return
    
    # Load images
    images = load_hand_images(args.input_dir)
    
    if len(images) == 0:
        logger.error("No valid images loaded")
        return
    
    # Generate skin tone histogram (T004)
    hist_output = args.output_dir / 'skin_tone_histogram.npy'
    generate_skin_tone_histogram(images, hist_output)
    
    # Generate empty hand statistics (T005)
    stats_output = args.output_dir / 'empty_hand_stats.json'
    generate_empty_hand_statistics(images, stats_output)
    
    # Create README
    readme_path = args.output_dir / 'README.md'
    with open(readme_path, 'w') as f:
        f.write(f"""# Hand Analysis Baselines

Generated on: {Path(__file__).name}

## Files

- `skin_tone_histogram.npy`: Average YCrCb histogram from {len(images)} empty hand samples
- `empty_hand_stats.json`: Contour complexity and Hu moments statistics

## Collection Details

- Number of samples: {len(images)}
- Image source: {args.input_dir}
- Processing: Automated baseline generation

## Usage

These baseline files are loaded automatically by HandAnalyzer class.
""")
    
    logger.info("Baseline generation complete!")


if __name__ == '__main__':
    main()
