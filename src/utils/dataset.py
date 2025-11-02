"""PyTorch dataset classes for handheld object classification training.

Supports COCO format annotations with augmentation pipeline for training.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np

from ..utils.logging import setup_logging

logger = setup_logging().logger


class HandCropDataset(Dataset):
    """Dataset for hand crop classification.
    
    Loads COCO-format annotations and extracts hand region crops for training
    objectness and object classification models.
    """
    
    def __init__(
        self,
        annotation_file: str,
        image_dir: str,
        target_size: Tuple[int, int] = (128, 128),
        augment: bool = True,
        transform: Optional[Callable] = None,
        classification_mode: str = 'objectness'  # 'objectness' or 'multiclass'
    ):
        """Initialize dataset.
        
        Args:
            annotation_file: Path to COCO JSON annotations
            image_dir: Directory containing images
            target_size: Target size for hand crops
            augment: Whether to apply augmentation
            transform: Additional custom transforms
            classification_mode: 'objectness' (binary) or 'multiclass' (4 classes)
        """
        self.annotation_file = Path(annotation_file)
        self.image_dir = Path(image_dir)
        self.target_size = target_size
        self.augment = augment
        self.transform = transform
        self.classification_mode = classification_mode
        
        # Load annotations
        with open(self.annotation_file, 'r') as f:
            self.coco_data = json.load(f)
        
        # Create category mapping
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        
        # Category name to label index
        if classification_mode == 'multiclass':
            self.class_names = ['cell phone', 'handbag', 'cup', 'umbrella']
            self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        else:
            self.class_names = ['empty', 'object']
            self.class_to_idx = {'empty': 0, 'object': 1}
        
        # Build image ID to annotations mapping
        self.image_id_to_anns = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.image_id_to_anns:
                self.image_id_to_anns[img_id] = []
            self.image_id_to_anns[img_id].append(ann)
        
        # Build samples list (image_id, annotation)
        self.samples = []
        for img_info in self.coco_data['images']:
            img_id = img_info['id']
            if img_id in self.image_id_to_anns:
                for ann in self.image_id_to_anns[img_id]:
                    self.samples.append((img_id, ann, img_info))
        
        logger.info(f"Loaded {len(self.samples)} samples from {self.annotation_file}")
        logger.info(f"  Images: {len(self.coco_data['images'])}")
        logger.info(f"  Categories: {self.class_names}")
        logger.info(f"  Mode: {classification_mode}")
    
    def __len__(self) -> int:
        """Get dataset size."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample.
        
        Returns:
            Tuple of (image_tensor, label)
        """
        img_id, annotation, img_info = self.samples[idx]
        
        # Load image
        img_path = self.image_dir / img_info['file_name']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Failed to load image {img_path}: {e}")
            # Return black image as fallback
            image = Image.new('RGB', self.target_size, (0, 0, 0))
            label = 0 if self.classification_mode == 'objectness' else 0
            return TF.to_tensor(image), label
        
        # Extract bounding box
        bbox = annotation['bbox']  # [x, y, width, height]
        x, y, w, h = [int(v) for v in bbox]
        
        # Crop to bounding box
        try:
            crop = image.crop((x, y, x + w, y + h))
        except Exception as e:
            logger.error(f"Failed to crop bbox {bbox} from image {img_path}: {e}")
            crop = image.resize(self.target_size)
        
        # Get label
        cat_id = annotation['category_id']
        cat_name = self.categories[cat_id]
        
        if self.classification_mode == 'objectness':
            # Binary: empty (0) vs object (1)
            label = 1  # All COCO samples have objects
        else:
            # Multiclass: phone/bag/cup/umbrella
            if cat_name in self.class_to_idx:
                label = self.class_to_idx[cat_name]
            else:
                logger.warning(f"Unknown category: {cat_name}, using label 0")
                label = 0
        
        # Apply augmentation
        if self.augment:
            crop = self._augment(crop)
        
        # Resize to target size
        crop = crop.resize(self.target_size, Image.BILINEAR)
        
        # Convert to tensor
        if self.transform:
            crop = self.transform(crop)
        else:
            crop = TF.to_tensor(crop)
            # Normalize to ImageNet stats (for pretrained models)
            crop = TF.normalize(crop, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        return crop, label
    
    def _augment(self, image: Image.Image) -> Image.Image:
        """Apply augmentation to image.
        
        Args:
            image: PIL Image
            
        Returns:
            Augmented PIL Image
        """
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
        
        # Random crop (zoom in slightly)
        if random.random() > 0.5:
            w, h = image.size
            crop_size = int(min(w, h) * random.uniform(0.8, 1.0))
            i = random.randint(0, max(0, h - crop_size))
            j = random.randint(0, max(0, w - crop_size))
            image = TF.crop(image, i, j, crop_size, crop_size)
        
        # Random rotation (small)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle)
        
        # Color jitter
        if random.random() > 0.5:
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            saturation = random.uniform(0.8, 1.2)
            image = TF.adjust_brightness(image, brightness)
            image = TF.adjust_contrast(image, contrast)
            image = TF.adjust_saturation(image, saturation)
        
        return image
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get distribution of classes in dataset."""
        distribution = {name: 0 for name in self.class_names}
        
        for _, annotation, _ in self.samples:
            cat_id = annotation['category_id']
            cat_name = self.categories[cat_id]
            
            if self.classification_mode == 'objectness':
                distribution['object'] += 1
            else:
                if cat_name in self.class_to_idx:
                    distribution[cat_name] += 1
        
        return distribution


class HandCropWithEmptyDataset(HandCropDataset):
    """Hand crop dataset that includes empty hands (no objects).
    
    For objectness classification training, we need both positive (object present)
    and negative (empty hand) samples. This dataset augments COCO data with
    synthetic empty hand crops.
    """
    
    def __init__(
        self,
        annotation_file: str,
        image_dir: str,
        empty_ratio: float = 0.5,
        **kwargs
    ):
        """Initialize dataset with empty samples.
        
        Args:
            annotation_file: Path to COCO JSON annotations
            image_dir: Directory containing images
            empty_ratio: Ratio of empty samples to add (0.5 = 50% empty)
            **kwargs: Additional arguments for HandCropDataset
        """
        super().__init__(annotation_file, image_dir, classification_mode='objectness', **kwargs)
        
        # Generate empty samples by cropping person regions without objects
        # For prototype, we'll use random crops from images as "empty" samples
        n_empty = int(len(self.samples) * empty_ratio)
        
        logger.info(f"Adding {n_empty} synthetic empty hand samples")
        
        # Sample random images for empty crops
        for _ in range(n_empty):
            # Pick random image
            img_info = random.choice(self.coco_data['images'])
            img_id = img_info['id']
            
            # Create synthetic "empty" annotation
            # Use random crop from image (likely background/person without object)
            w, h = img_info['width'], img_info['height']
            crop_size = random.randint(50, min(200, min(w, h)))
            x = random.randint(0, max(0, w - crop_size))
            y = random.randint(0, max(0, h - crop_size))
            
            empty_ann = {
                'image_id': img_id,
                'category_id': -1,  # Special ID for empty
                'bbox': [x, y, crop_size, crop_size],
                'area': crop_size * crop_size,
                'iscrowd': 0
            }
            
            self.samples.append((img_id, empty_ann, img_info))
        
        # Update categories
        self.categories[-1] = 'empty'
        
        logger.info(f"Total samples: {len(self.samples)} ({n_empty} empty + "
                   f"{len(self.samples) - n_empty} with objects)")
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample with proper empty/object label."""
        img_id, annotation, img_info = self.samples[idx]
        
        # Check if empty sample
        is_empty = annotation['category_id'] == -1
        
        # Load and process image (same as parent)
        img_path = self.image_dir / img_info['file_name']
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.error(f"Failed to load image {img_path}: {e}")
            image = Image.new('RGB', self.target_size, (0, 0, 0))
            return TF.to_tensor(image), 0
        
        # Extract bounding box
        bbox = annotation['bbox']
        x, y, w, h = [int(v) for v in bbox]
        
        try:
            crop = image.crop((x, y, x + w, y + h))
        except Exception as e:
            logger.error(f"Failed to crop bbox {bbox}: {e}")
            crop = image.resize(self.target_size)
        
        # Label: 0 for empty, 1 for object
        label = 0 if is_empty else 1
        
        # Apply augmentation
        if self.augment:
            crop = self._augment(crop)
        
        # Resize
        crop = crop.resize(self.target_size, Image.BILINEAR)
        
        # To tensor
        if self.transform:
            crop = self.transform(crop)
        else:
            crop = TF.to_tensor(crop)
            crop = TF.normalize(crop, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        return crop, label


def create_dataloaders(
    train_annotation: str,
    val_annotation: str,
    train_image_dir: str,
    val_image_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    classification_mode: str = 'objectness',
    include_empty: bool = True
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Create train and validation dataloaders.
    
    Args:
        train_annotation: Training annotations JSON
        val_annotation: Validation annotations JSON
        train_image_dir: Training images directory
        val_image_dir: Validation images directory
        batch_size: Batch size
        num_workers: Number of dataloader workers
        classification_mode: 'objectness' or 'multiclass'
        include_empty: Include empty hand samples (for objectness only)
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets
    if classification_mode == 'objectness' and include_empty:
        train_dataset = HandCropWithEmptyDataset(
            train_annotation,
            train_image_dir,
            augment=True,
            empty_ratio=0.5
        )
    else:
        train_dataset = HandCropDataset(
            train_annotation,
            train_image_dir,
            augment=True,
            classification_mode=classification_mode
        )
    
    val_dataset = HandCropDataset(
        val_annotation,
        val_image_dir,
        augment=False,
        classification_mode=classification_mode
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    logger.info(f"Created dataloaders:")
    logger.info(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    logger.info(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    
    return train_loader, val_loader


if __name__ == '__main__':
    # Test dataset loading
    import argparse
    
    parser = argparse.ArgumentParser(description="Test dataset loading")
    parser.add_argument('--annotation', required=True, help='Annotation JSON file')
    parser.add_argument('--image-dir', required=True, help='Image directory')
    parser.add_argument('--mode', choices=['objectness', 'multiclass'], default='objectness')
    parser.add_argument('--visualize', action='store_true', help='Visualize samples')
    
    args = parser.parse_args()
    
    # Create dataset
    if args.mode == 'objectness':
        dataset = HandCropWithEmptyDataset(
            args.annotation,
            args.image_dir,
            augment=True
        )
    else:
        dataset = HandCropDataset(
            args.annotation,
            args.image_dir,
            augment=True,
            classification_mode='multiclass'
        )
    
    print(f"\nDataset: {len(dataset)} samples")
    print(f"Class distribution: {dataset.get_class_distribution()}")
    
    # Test loading samples
    print("\nTesting sample loading...")
    for i in range(min(5, len(dataset))):
        image, label = dataset[i]
        print(f"Sample {i}: shape={image.shape}, label={label} ({dataset.class_names[label]})")
    
    # Visualize if requested
    if args.visualize:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()
        
        for i in range(min(8, len(dataset))):
            image, label = dataset[i]
            
            # Denormalize
            image = image * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            image = image + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            image = torch.clamp(image, 0, 1)
            
            # Plot
            axes[i].imshow(image.permute(1, 2, 0))
            axes[i].set_title(f"{dataset.class_names[label]}")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
