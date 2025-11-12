"""
Train Damage Classifier on RGBD synthetic damage dataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from pathlib import Path
import argparse
from tqdm import tqdm
import wandb
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.damage_classifier import DamageClassifier
from data.dataloader import create_mixed_dataloaders
from utils.metrics import AverageMeter


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch in pbar:
        inputs = batch['input'].to(device)  # RGBD [B, 4, H, W]
        labels = batch['damage_type'].to(device)  # [B]
        
        # Forward
        logits = model(inputs)
        loss = criterion(logits, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Compute accuracy
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == labels).float().mean()
        
        # Update meters
        batch_size = inputs.size(0)
        losses.update(loss.item(), batch_size)
        accuracies.update(accuracy.item(), batch_size)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'acc': f'{accuracies.avg:.4f}'
        })
    
    return losses.avg, accuracies.avg


def validate(model, dataloader, criterion, device, epoch):
    """Validate model"""
    model.eval()
    
    losses = AverageMeter()
    accuracies = AverageMeter()
    
    all_predictions = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    
    with torch.no_grad():
        for batch in pbar:
            inputs = batch['input'].to(device)
            labels = batch['damage_type'].to(device)
            
            # Forward
            logits = model(inputs)
            loss = criterion(logits, labels)
            
            # Compute accuracy
            predictions = torch.argmax(logits, dim=1)
            accuracy = (predictions == labels).float().mean()
            
            # Update meters
            batch_size = inputs.size(0)
            losses.update(loss.item(), batch_size)
            accuracies.update(accuracy.item(), batch_size)
            
            # Store for confusion matrix
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'acc': f'{accuracies.avg:.4f}'
            })
    
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    return losses.avg, accuracies.avg, cm, all_predictions, all_labels


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_mixed_dataloaders(
        data_dir=config['data']['root_dir'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        image_size=config['data']['image_size'],
        train_split=config['data']['train_split'],
        val_split=config['data']['val_split']
    )
    
    # Create model
    print("Creating model...")
    model = DamageClassifier(
        num_classes=config['model']['damage_classes'],
        pretrained=True
    )
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config['training']['classifier']['learning_rate']),
        weight_decay=float(config['training']['classifier']['weight_decay'])
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['training']['classifier']['epochs']
    )
    
    # Initialize wandb if enabled
    if config['logging'].get('use_wandb', False):
        wandb.init(
            project='damage-aware-restoration',
            name='classifier',
            config=config
        )
    
    # Training loop
    best_acc = 0.0
    patience_counter = 0
    patience = config['training']['classifier']['early_stopping_patience']
    
    checkpoint_dir = Path(config['logging']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print("Starting training...")
    
    for epoch in range(1, config['training']['classifier']['epochs'] + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc, cm, predictions, labels = validate(
            model, val_loader, criterion, device, epoch
        )
        
        # Update scheduler
        scheduler.step()
        
        # Log metrics
        print(f"\nEpoch {epoch}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        
        if config['logging'].get('use_wandb', False):
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # Print confusion matrix every 5 epochs
        if epoch % 5 == 0:
            print("\nConfusion Matrix:")
            print(cm)
            print("\nClassification Report:")
            class_names = ['blur', 'noise', 'scratch']
            print(classification_report(labels, predictions, target_names=class_names))
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss
            }
            
            save_path = checkpoint_dir / 'damage_classifier_best.pth'
            torch.save(checkpoint, save_path)
            print(f"  Saved best model with accuracy: {best_acc:.4f}")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
        
        print()
    
    print(f"\nTraining completed! Best validation accuracy: {best_acc:.4f}")
    
    # Test on test set
    print("\nEvaluating on test set...")
    test_loss, test_acc, test_cm, test_predictions, test_labels = validate(
        model, test_loader, criterion, device, 0
    )
    
    print(f"Test Accuracy: {test_acc:.4f}")
    print("\nTest Confusion Matrix:")
    print(test_cm)
    print("\nTest Classification Report:")
    print(classification_report(test_labels, test_predictions, target_names=class_names))
    
    if config['logging'].get('use_wandb', False):
        wandb.log({
            'test_loss': test_loss,
            'test_acc': test_acc
        })
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Damage Classifier')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    
    args = parser.parse_args()
    main(args)

