#!/usr/bin/env python3
"""
Create Synthetic Unusual Objects (T043)

Purpose: Generate synthetic images of "unusual" handheld objects by overlaying
unusual items onto hand regions. These serve as positive samples for novelty detection training.

Strategy:
    1. Load hand crop images from COCO dataset (without objects)
    2. Overlay unusual object images (tools, electronics, weapons)
    3. Apply random augmentations (rotation, scale, blur, occlusion)
    4. Save synthetic unusual samples

Usage:
    python scripts/create_synthetic_unusual.py \
        --hand-images data/coco_handheld/empty_hands/ \
        --unusual-templates data/templates/unusual_objects/ \
        --output data/synthetic/unusual/ \
        --num-samples 2000 \
        --seed 42

Output:
    - data/synthetic/unusual/*.jpg: Synthetic unusual object images
    - data/synthetic/unusual_metadata.json: Object types and parameters
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from src.utils.logging import setup_logging


# List of unusual object categories for novelty detection
UNUSUAL_CATEGORIES = [
    'hammer',
    'drill',
    'wrench',
    'screwdriver',
    'circuit_board',
    'power_tool',
    'knife',
    'gun_replica',
    'explosive_device',
    'electronic_device',
    'unknown_tool'
]


def load_hand_images(hand_dir: Path, max_images: int = 1000) -> List[np.ndarray]:
    """Load empty hand crop images.
    
    Args:
        hand_dir: Directory containing hand crop images
        max_images: Maximum number to load
        
    Returns:
        List of hand images (128x128)
    """
    hand_images = []
    
    image_paths = list(hand_dir.glob('*.jpg')) + list(hand_dir.glob('*.png'))
    
    for img_path in tqdm(image_paths[:max_images], desc="Loading hand images"):
        img = cv2.imread(str(img_path))
        if img is not None:
            # Resize to standard size
            img_resized = cv2.resize(img, (128, 128))
            hand_images.append(img_resized)
    
    logging.info(f"Loaded {len(hand_images)} hand images")
    return hand_images


def load_unusual_templates(template_dir: Path) -> dict:
    """Load unusual object template images.
    
    Args:
        template_dir: Directory containing template images organized by category
        
    Returns:
        Dict mapping category name to list of template images
    """
    templates = {}
    
    if not template_dir.exists():
        logging.warning(f"Template directory {template_dir} not found")
        logging.warning("Creating placeholder templates...")
        return create_placeholder_templates()
    
    for category in UNUSUAL_CATEGORIES:
        category_dir = template_dir / category
        if category_dir.exists():
            category_images = []
            for img_path in category_dir.glob('*.png'):
                img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)  # Keep alpha channel
                if img is not None:
                    category_images.append(img)
            templates[category] = category_images
            logging.info(f"Loaded {len(category_images)} templates for {category}")
    
    if not templates:
        logging.warning("No templates found, creating placeholders...")
        return create_placeholder_templates()
    
    return templates


def create_placeholder_templates() -> dict:
    """Create placeholder templates using geometric shapes.
    
    Returns:
        Dict mapping category name to placeholder images
    """
    templates = {}
    
    for category in UNUSUAL_CATEGORIES[:5]:  # Create 5 basic templates
        # Create simple geometric shape templates
        template = np.zeros((64, 64, 4), dtype=np.uint8)
        
        if 'hammer' in category or 'tool' in category:
            # L-shaped hammer
            cv2.rectangle(template, (10, 10), (54, 25), (180, 180, 180, 255), -1)
            cv2.rectangle(template, (25, 25), (39, 54), (160, 82, 45, 255), -1)
        elif 'drill' in category or 'power' in category:
            # Drill shape
            cv2.rectangle(template, (15, 20), (49, 35), (128, 128, 128, 255), -1)
            cv2.circle(template, (15, 28), 8, (64, 64, 64, 255), -1)
        elif 'wrench' in category:
            # Wrench shape
            cv2.rectangle(template, (10, 25), (54, 35), (160, 160, 160, 255), -1)
            cv2.circle(template, (10, 30), 12, (160, 160, 160, 255), -1)
        elif 'circuit' in category or 'electronic' in category:
            # Circuit board pattern
            cv2.rectangle(template, (10, 10), (54, 54), (34, 139, 34, 255), -1)
            for i in range(5):
                cv2.circle(template, (15 + i*10, 20), 3, (255, 215, 0, 255), -1)
        else:
            # Generic unusual object
            cv2.ellipse(template, (32, 32), (20, 30), 45, 0, 360, (200, 100, 100, 255), -1)
        
        templates[category] = [template]
    
    logging.info(f"Created {len(templates)} placeholder templates")
    return templates


def overlay_template(hand_image: np.ndarray, 
                     template: np.ndarray,
                     position: Tuple[int, int],
                     scale: float = 1.0,
                     rotation: float = 0.0,
                     alpha: float = 0.9) -> np.ndarray:
    """Overlay template onto hand image with transformations.
    
    Args:
        hand_image: Background hand image (128x128)
        template: Template with alpha channel
        position: (x, y) center position for overlay
        scale: Scale factor
        rotation: Rotation angle in degrees
        alpha: Opacity (0-1)
        
    Returns:
        Composite image
    """
    result = hand_image.copy()
    
    h, w = template.shape[:2]
    
    # Apply scale
    if scale != 1.0:
        new_size = (int(w * scale), int(h * scale))
        template = cv2.resize(template, new_size, interpolation=cv2.INTER_LINEAR)
        h, w = template.shape[:2]
    
    # Apply rotation
    if rotation != 0.0:
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, rotation, 1.0)
        template = cv2.warpAffine(template, M, (w, h), 
                                  flags=cv2.INTER_LINEAR, 
                                  borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(0, 0, 0, 0))
    
    # Calculate paste position
    x, y = position
    x1 = max(0, x - w // 2)
    y1 = max(0, y - h // 2)
    x2 = min(result.shape[1], x1 + w)
    y2 = min(result.shape[0], y1 + h)
    
    # Crop template if needed
    template_crop = template[0:y2-y1, 0:x2-x1]
    
    # Handle alpha channel
    if template_crop.shape[2] == 4:
        # Has alpha channel
        rgb = template_crop[:, :, :3]
        alpha_mask = (template_crop[:, :, 3] / 255.0 * alpha).astype(np.float32)
        alpha_mask = np.expand_dims(alpha_mask, axis=2)
        
        # Blend
        result[y1:y2, x1:x2] = (result[y1:y2, x1:x2] * (1 - alpha_mask) + rgb * alpha_mask).astype(np.uint8)
    else:
        # No alpha channel, just overlay
        result[y1:y2, x1:x2] = cv2.addWeighted(result[y1:y2, x1:x2], 1-alpha, 
                                               template_crop, alpha, 0)
    
    return result


def apply_augmentations(image: np.ndarray) -> np.ndarray:
    """Apply random augmentations to make synthetic images more realistic.
    
    Args:
        image: Input image
        
    Returns:
        Augmented image
    """
    aug = image.copy()
    
    # Random Gaussian blur (simulate motion or focus)
    if random.random() < 0.3:
        ksize = random.choice([3, 5])
        aug = cv2.GaussianBlur(aug, (ksize, ksize), 0)
    
    # Random brightness adjustment
    if random.random() < 0.5:
        factor = random.uniform(0.8, 1.2)
        aug = np.clip(aug * factor, 0, 255).astype(np.uint8)
    
    # Random noise
    if random.random() < 0.2:
        noise = np.random.randint(-15, 15, aug.shape, dtype=np.int16)
        aug = np.clip(aug.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Random occlusion (partial hand overlap)
    if random.random() < 0.15:
        x, y = random.randint(0, aug.shape[1]-20), random.randint(0, aug.shape[0]-20)
        w, h = random.randint(10, 30), random.randint(10, 30)
        color = aug[y, x].tolist()  # Sample color from image
        cv2.rectangle(aug, (x, y), (x+w, y+h), color, -1)
    
    return aug


def generate_synthetic_samples(hand_images: List[np.ndarray],
                               templates: dict,
                               num_samples: int,
                               output_dir: Path) -> List[dict]:
    """Generate synthetic unusual object samples.
    
    Args:
        hand_images: List of hand crop images
        templates: Dict of template images by category
        num_samples: Number of samples to generate
        output_dir: Output directory
        
    Returns:
        List of metadata dicts
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = []
    
    # Flatten templates
    all_templates = []
    for category, template_list in templates.items():
        for template in template_list:
            all_templates.append((category, template))
    
    if not all_templates:
        raise ValueError("No templates available!")
    
    pbar = tqdm(range(num_samples), desc="Generating synthetic samples")
    
    for idx in pbar:
        # Random hand image
        hand_img = random.choice(hand_images)
        
        # Random template
        category, template = random.choice(all_templates)
        
        # Random parameters
        scale = random.uniform(0.6, 1.2)
        rotation = random.uniform(-45, 45)
        position = (random.randint(30, 98), random.randint(30, 98))
        alpha = random.uniform(0.85, 0.95)
        
        # Overlay template
        synthetic = overlay_template(hand_img, template, position, scale, rotation, alpha)
        
        # Apply augmentations
        synthetic = apply_augmentations(synthetic)
        
        # Save
        output_path = output_dir / f"unusual_{idx:05d}.jpg"
        cv2.imwrite(str(output_path), synthetic, [cv2.IMWRITE_JPEG_QUALITY, 95])
        
        # Record metadata
        metadata.append({
            'filename': output_path.name,
            'category': category,
            'scale': scale,
            'rotation': rotation,
            'position': position,
            'alpha': alpha
        })
        
        pbar.set_postfix({'category': category})
    
    pbar.close()
    
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Create synthetic unusual object samples")
    parser.add_argument('--hand-images', type=str, default='data/coco_handheld/empty_hands/',
                        help="Directory with empty hand images")
    parser.add_argument('--unusual-templates', type=str, default='data/templates/unusual_objects/',
                        help="Directory with unusual object templates")
    parser.add_argument('--output', type=str, default='data/synthetic/unusual/',
                        help="Output directory for synthetic samples")
    parser.add_argument('--num-samples', type=int, default=2000,
                        help="Number of synthetic samples to generate")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging('INFO')
    logger = logging.getLogger(__name__)
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    logger.info("Starting synthetic unusual object generation...")
    
    # Load hand images
    hand_dir = Path(args.hand_images)
    if not hand_dir.exists():
        logger.warning(f"Hand images directory {hand_dir} not found")
        logger.warning("Creating placeholder hand images...")
        hand_dir.mkdir(parents=True, exist_ok=True)
        # Create simple placeholder hands
        hand_images = [np.ones((128, 128, 3), dtype=np.uint8) * 200 for _ in range(10)]
    else:
        hand_images = load_hand_images(hand_dir, max_images=500)
    
    if not hand_images:
        logger.error("No hand images available!")
        return
    
    # Load templates
    template_dir = Path(args.unusual_templates)
    templates = load_unusual_templates(template_dir)
    
    if not templates:
        logger.error("No templates available!")
        return
    
    # Generate synthetic samples
    output_dir = Path(args.output)
    logger.info(f"Generating {args.num_samples} synthetic samples...")
    metadata = generate_synthetic_samples(hand_images, templates, args.num_samples, output_dir)
    
    # Save metadata
    metadata_path = output_dir / 'unusual_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump({
            'num_samples': len(metadata),
            'categories': list(templates.keys()),
            'samples': metadata
        }, f, indent=2)
    
    logger.info(f"Generated {len(metadata)} synthetic unusual samples")
    logger.info(f"Saved to {output_dir}")
    logger.info(f"Metadata saved to {metadata_path}")
    logger.info("✅ Synthetic data generation complete!")
    
    # Category distribution
    category_counts = {}
    for meta in metadata:
        cat = meta['category']
        category_counts[cat] = category_counts.get(cat, 0) + 1
    
    logger.info("Category distribution:")
    for cat, count in sorted(category_counts.items()):
        logger.info(f"  {cat}: {count}")


if __name__ == '__main__':
    main()
