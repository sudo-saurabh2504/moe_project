"""
Train RGBD-UNet Expert for specific damage type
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
import torchvision.models as models

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.rgbd_unet import RGBDUNet
from data.dataloader import create_dataloaders
from utils.metrics import compute_psnr, compute_ssim, AverageMeter
from utils.visualization import visualize_batch_results


class PerceptualLoss(nn.Module):
    """VGG-based perceptual loss"""
    
    def __init__(self, device='cuda'):
        super().__init__()
        vgg = models.vgg16(pretrained=True).features
        self.layers = nn.Sequential(*list(vgg.children())[:16]).to(device).eval()
        
        # Freeze parameters
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, pred, target):
        """Compute perceptual loss"""
        pred_features = self.layers(pred)
        target_features = self.layers(target)
        
        loss = nn.functional.l1_loss(pred_features, target_features)
        return loss


def train_epoch(model, dataloader, criterion, perceptual_loss, optimizer, device, epoch, config):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    l1_losses = AverageMeter()
    perceptual_losses = AverageMeter()
    psnr_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch in pbar:
        inputs = batch['input'].to(device)  # RGBD [B, 4, H, W]
        targets = batch['target'].to(device)  # RGB [B, 3, H, W]
        
        # Forward
        outputs = model(inputs)
        
        # Compute losses
        l1_loss = criterion(outputs, targets)
        
        # Perceptual loss (only on RGB)
        perc_weight = config['training']['expert']['perceptual_weight']
        if perceptual_loss is not None and perc_weight > 0:
            perc_loss = perceptual_loss(outputs, targets)
            total_loss = l1_loss + perc_weight * perc_loss
            perceptual_losses.update(perc_loss.item(), inputs.size(0))
        else:
            total_loss = l1_loss
            perc_loss = torch.tensor(0.0)
        
        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Compute PSNR
        with torch.no_grad():
            psnr = compute_psnr(outputs, targets)
        
        # Update meters
        batch_size = inputs.size(0)
        losses.update(total_loss.item(), batch_size)
        l1_losses.update(l1_loss.item(), batch_size)
        psnr_meter.update(psnr, batch_size)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{losses.avg:.4f}',
            'l1': f'{l1_losses.avg:.4f}',
            'perc': f'{perceptual_losses.avg:.4f}',
            'psnr': f'{psnr_meter.avg:.2f}'
        })
    
    return losses.avg, psnr_meter.avg


def validate(model, dataloader, criterion, device, epoch, save_samples=False, output_dir=None):
    """Validate model"""
    model.eval()
    
    losses = AverageMeter()
    psnr_meter = AverageMeter()
    ssim_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    
    first_batch_saved = False
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            
            # Forward
            outputs = model(inputs)
            
            # Compute loss
            loss = criterion(outputs, targets)
            
            # Compute metrics
            psnr = compute_psnr(outputs, targets)
            ssim = compute_ssim(outputs, targets)
            
            # Update meters
            batch_size = inputs.size(0)
            losses.update(loss.item(), batch_size)
            psnr_meter.update(psnr, batch_size)
            ssim_meter.update(ssim, batch_size)
            
            # Save first batch visualization
            if save_samples and not first_batch_saved and output_dir is not None:
                first_batch_saved = True
                damaged_rgb = inputs[:, :3, :, :]  # Extract RGB from RGBD
                depth = inputs[:, 3:4, :, :]  # Extract depth
                
                save_path = Path(output_dir) / f"val_epoch_{epoch}.png"
                visualize_batch_results(
                    damaged_rgb, outputs, targets, depth,
                    num_samples=min(4, inputs.size(0)),
                    save_path=str(save_path)
                )
            
            pbar.set_postfix({
                'loss': f'{losses.avg:.4f}',
                'psnr': f'{psnr_meter.avg:.2f}',
                'ssim': f'{ssim_meter.avg:.4f}'
            })
    
    return losses.avg, psnr_meter.avg, ssim_meter.avg


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataloaders for specific damage type
    print(f"Creating dataloaders for {args.damage_type}...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=config['data']['root_dir'],
        damage_type=args.damage_type,
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        image_size=config['data']['image_size'],
        train_split=config['data']['train_split'],
        val_split=config['data']['val_split']
    )
    
    # Create model
    print("Creating RGBD-UNet expert...")
    model = RGBDUNet(
        n_channels=config['model']['input_channels'],
        n_classes=config['model']['output_channels']
    )
    model = model.to(device)
    
    # Loss functions
    criterion = nn.L1Loss()
    
    # Perceptual loss
    if config['training']['expert']['perceptual_weight'] > 0:
        print("Initializing perceptual loss...")
        perceptual_loss = PerceptualLoss(device=device)
    else:
        perceptual_loss = None
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config['training']['expert']['learning_rate']),
        weight_decay=float(config['training']['expert']['weight_decay'])
    )
    
    # Learning rate scheduler
    num_epochs = config['training']['expert']['epochs']
    if args.damage_type == 'scratch':
        num_epochs = config['training']['scratch_expert']['epochs']
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs
    )
    
    # Initialize wandb if enabled
    if config['logging'].get('use_wandb', False):
        wandb.init(
            project='damage-aware-restoration',
            name=f'{args.damage_type}_expert',
            config=config
        )
    
    # Training loop
    best_psnr = 0.0
    patience_counter = 0
    patience = 10  # Early stopping patience
    
    checkpoint_dir = Path(config['logging']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    output_dir = Path(config['logging']['log_dir']) / args.damage_type
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Starting training for {args.damage_type} expert...")
    
    for epoch in range(1, num_epochs + 1):
        # Train
        train_loss, train_psnr = train_epoch(
            model, train_loader, criterion, perceptual_loss, 
            optimizer, device, epoch, config
        )
        
        # Validate
        save_samples = (epoch % config['logging']['log_interval'] == 0)
        val_loss, val_psnr, val_ssim = validate(
            model, val_loader, criterion, device, epoch,
            save_samples=save_samples,
            output_dir=output_dir
        )
        
        # Update scheduler
        scheduler.step()
        
        # Log metrics
        print(f"\nEpoch {epoch}:")
        print(f"  Train - Loss: {train_loss:.4f}, PSNR: {train_psnr:.2f} dB")
        print(f"  Val   - Loss: {val_loss:.4f}, PSNR: {val_psnr:.2f} dB, SSIM: {val_ssim:.4f}")
        
        if config['logging'].get('use_wandb', False):
            wandb.log({
                'epoch': epoch,
                'train_loss': train_loss,
                'train_psnr': train_psnr,
                'val_loss': val_loss,
                'val_psnr': val_psnr,
                'val_ssim': val_ssim,
                'lr': optimizer.param_groups[0]['lr']
            })
        
        # Save checkpoint every 5 epochs
        if epoch % config['logging']['save_interval'] == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_psnr': val_psnr,
                'val_loss': val_loss
            }
            
            save_path = checkpoint_dir / f'{args.damage_type}_expert_epoch_{epoch}.pth'
            torch.save(checkpoint, save_path)
            print(f"  Saved checkpoint: {save_path}")
        
        # Save best model
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_psnr': val_psnr,
                'val_loss': val_loss
            }
            
            save_path = checkpoint_dir / f'{args.damage_type}_expert_best.pth'
            torch.save(checkpoint, save_path)
            print(f"  Saved best model with PSNR: {best_psnr:.2f} dB")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
        
        print()
    
    print(f"\nTraining completed! Best validation PSNR: {best_psnr:.2f} dB")
    
    # Test on test set
    print("\nEvaluating on test set...")
    test_loss, test_psnr, test_ssim = validate(
        model, test_loader, criterion, device, 0,
        save_samples=True,
        output_dir=output_dir
    )
    
    print(f"Test Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  PSNR: {test_psnr:.2f} dB")
    print(f"  SSIM: {test_ssim:.4f}")
    
    if config['logging'].get('use_wandb', False):
        wandb.log({
            'test_loss': test_loss,
            'test_psnr': test_psnr,
            'test_ssim': test_ssim
        })
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train RGBD-UNet Expert')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--damage_type', type=str, required=True,
                        choices=['blur', 'noise', 'scratch'],
                        help='Damage type to train expert for')
    
    args = parser.parse_args()
    main(args)

