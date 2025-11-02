"""Train 4-class object classifier for handheld items.

Multi-class classification: cell phone, handbag, cup, umbrella
Target: ≥80% accuracy
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.models as models
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.dataset import create_dataloaders
from src.utils.logging import setup_logging

logger = setup_logging().logger


class ObjectClassifier(nn.Module):
    """4-class classifier for handheld objects.
    
    Uses MobileNetV3-Small for efficient inference.
    Classes: cell phone (0), handbag (1), cup (2), umbrella (3)
    """
    
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        """Initialize classifier.
        
        Args:
            num_classes: Number of output classes
            pretrained: Use ImageNet pretrained weights
        """
        super().__init__()
        
        # Load MobileNetV3-Small
        if pretrained:
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            self.backbone = models.mobilenet_v3_small(weights=weights)
        else:
            self.backbone = models.mobilenet_v3_small(weights=None)
        
        # Replace classifier head
        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Logits [B, num_classes]
        """
        return self.backbone(x)


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """Train for one epoch.
    
    Returns:
        Dictionary of metrics
    """
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        # Metrics
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': loss.item(),
            'acc': 100.0 * correct / total
        })
    
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    
    return {
        'loss': epoch_loss,
        'accuracy': epoch_acc
    }


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str]
) -> Dict[str, any]:
    """Validate model.
    
    Returns:
        Dictionary of metrics including per-class accuracy and confusion matrix
    """
    model.eval()
    
    running_loss = 0.0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            
            # Get predictions
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Overall accuracy
    accuracy = 100.0 * (all_predictions == all_labels).sum() / len(all_labels)
    
    # Per-class accuracy
    per_class_acc = {}
    for i, class_name in enumerate(class_names):
        class_mask = all_labels == i
        if class_mask.sum() > 0:
            class_correct = (all_predictions[class_mask] == all_labels[class_mask]).sum()
            per_class_acc[class_name] = 100.0 * class_correct / class_mask.sum()
        else:
            per_class_acc[class_name] = 0.0
    
    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_predictions)
    
    val_loss = running_loss / len(all_labels)
    
    return {
        'loss': val_loss,
        'accuracy': accuracy,
        'per_class_accuracy': per_class_acc,
        'confusion_matrix': conf_matrix.tolist(),
        'predictions': all_predictions.tolist(),
        'labels': all_labels.tolist()
    }


def train(
    train_annotation: str,
    val_annotation: str,
    train_image_dir: str,
    val_image_dir: str,
    output_dir: str,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    device: str = 'cuda',
    num_workers: int = 4
):
    """Train 4-class object classifier.
    
    Args:
        train_annotation: Training annotations JSON
        val_annotation: Validation annotations JSON
        train_image_dir: Training images directory
        val_image_dir: Validation images directory
        output_dir: Output directory for checkpoints and logs
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device to train on
        num_workers: DataLoader workers
    """
    # Setup
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Training on device: {device}")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_annotation,
        val_annotation,
        train_image_dir,
        val_image_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        classification_mode='multiclass',
        include_empty=False
    )
    
    # Class names
    class_names = ['cell phone', 'handbag', 'cup', 'umbrella']
    
    # Create model
    model = ObjectClassifier(num_classes=4, pretrained=True)
    model = model.to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer (weighted for class imbalance)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )
    
    # Training loop
    best_acc = 0.0
    best_epoch = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'per_class_acc': {name: [] for name in class_names}
    }
    
    for epoch in range(1, epochs + 1):
        logger.info(f"\nEpoch {epoch}/{epochs}")
        logger.info("-" * 50)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        logger.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                   f"Train Acc: {train_metrics['accuracy']:.2f}%")
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, class_names)
        logger.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                   f"Val Acc: {val_metrics['accuracy']:.2f}%")
        
        # Per-class accuracy
        logger.info("Per-class accuracy:")
        for class_name, acc in val_metrics['per_class_accuracy'].items():
            logger.info(f"  {class_name}: {acc:.2f}%")
        
        # Confusion matrix
        logger.info("Confusion matrix:")
        conf_matrix = np.array(val_metrics['confusion_matrix'])
        for i, row in enumerate(conf_matrix):
            logger.info(f"  {class_names[i]}: {row}")
        
        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        for class_name, acc in val_metrics['per_class_accuracy'].items():
            history['per_class_acc'][class_name].append(acc)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['accuracy'])
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'metrics': val_metrics,
            'history': history,
            'class_names': class_names
        }
        
        # Save latest
        torch.save(checkpoint, output_dir / 'checkpoint_latest.pth')
        
        # Save best
        if val_metrics['accuracy'] > best_acc:
            best_acc = val_metrics['accuracy']
            best_epoch = epoch
            torch.save(checkpoint, output_dir / 'checkpoint_best.pth')
            logger.info(f"✓ New best accuracy: {best_acc:.2f}%")
        
        # Check success criteria: ≥80% accuracy
        if val_metrics['accuracy'] >= 80.0:
            logger.info(f"\n{'='*50}")
            logger.info(f"SUCCESS CRITERIA MET!")
            logger.info(f"  Accuracy: {val_metrics['accuracy']:.2f}% (target: ≥80%)")
            logger.info(f"{'='*50}\n")
    
    # Training complete
    logger.info(f"\n{'='*50}")
    logger.info(f"Training Complete!")
    logger.info(f"  Best Accuracy: {best_acc:.2f}% at epoch {best_epoch}")
    logger.info(f"  Checkpoints saved to: {output_dir}")
    logger.info(f"{'='*50}\n")
    
    # Save training history
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Export final model (PyTorch)
    logger.info("Exporting final model...")
    model.load_state_dict(torch.load(output_dir / 'checkpoint_best.pth')['model_state_dict'])
    torch.save(model.state_dict(), output_dir / 'mobilenetv3-classifier.pth')
    logger.info(f"Saved to: {output_dir / 'mobilenetv3-classifier.pth'}")
    
    # Generate classification report
    logger.info("\nFinal Classification Report:")
    best_checkpoint = torch.load(output_dir / 'checkpoint_best.pth')
    best_metrics = best_checkpoint['metrics']
    print(classification_report(
        best_metrics['labels'],
        best_metrics['predictions'],
        target_names=class_names,
        digits=2
    ))
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train 4-class object classifier")
    parser.add_argument('--train-annotation', required=True, help='Training annotations JSON')
    parser.add_argument('--val-annotation', required=True, help='Validation annotations JSON')
    parser.add_argument('--train-image-dir', required=True, help='Training images directory')
    parser.add_argument('--val-image-dir', required=True, help='Validation images directory')
    parser.add_argument('--output-dir', default='models/classifier', help='Output directory')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    
    args = parser.parse_args()
    
    train(
        args.train_annotation,
        args.val_annotation,
        args.train_image_dir,
        args.val_image_dir,
        args.output_dir,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.device,
        args.num_workers
    )


if __name__ == '__main__':
    main()
