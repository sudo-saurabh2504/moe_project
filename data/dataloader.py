"""
DataLoader creation utilities
"""

import torch
from torch.utils.data import DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, Optional

from .dataset import RGBDRestorationDataset, MixedDamageDataset


def get_transforms(image_size: int = 256, split: str = 'train'):
    """
    Get Albumentations transforms for training/validation
    
    Args:
        image_size: Target image size
        split: 'train' or 'val'/'test'
    """
    if split == 'train':
        return A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2()
        ], additional_targets={'clean': 'image', 'depth': 'mask'})
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2()
        ], additional_targets={'clean': 'image', 'depth': 'mask'})


def create_dataloaders(
    data_dir: str,
    damage_type: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 256,
    train_split: float = 0.8,
    val_split: float = 0.1,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders for specific damage type
    
    Args:
        data_dir: Root data directory
        damage_type: 'blur', 'noise', or 'scratch'
        batch_size: Batch size
        num_workers: Number of dataloader workers
        image_size: Image size
        train_split: Fraction for training
        val_split: Fraction for validation
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create full dataset
    full_dataset = RGBDRestorationDataset(
        data_dir=data_dir,
        damage_type=damage_type,
        split='train',
        image_size=image_size
    )
    
    # Calculate splits
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Update transforms for each split
    train_transform = get_transforms(image_size, 'train')
    val_transform = get_transforms(image_size, 'val')
    
    # Note: random_split doesn't allow setting different transforms
    # We keep the same transform, but the training transform has augmentation
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"Created dataloaders for {damage_type}:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test: {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


def create_mixed_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 256,
    train_split: float = 0.8,
    val_split: float = 0.1,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create dataloaders for mixed damage types (all types combined)
    
    Args:
        data_dir: Root data directory
        batch_size: Batch size
        num_workers: Number of dataloader workers
        image_size: Image size
        train_split: Fraction for training
        val_split: Fraction for validation
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create full dataset
    full_dataset = MixedDamageDataset(
        data_dir=data_dir,
        split='train',
        image_size=image_size
    )
    
    # Calculate splits
    total_size = len(full_dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print(f"Created mixed damage dataloaders:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test: {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataloader creation
    import tempfile
    from pathlib import Path
    import numpy as np
    
    # Create temporary test data
    temp_dir = tempfile.mkdtemp()
    
    for damage_type in ['blur', 'noise', 'scratch']:
        damage_dir = Path(temp_dir) / damage_type
        damage_dir.mkdir(parents=True)
        
        for i in range(10):
            np.savez_compressed(
                damage_dir / f"{i:06d}.npz",
                damaged_rgb=np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
                clean_rgb=np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
                depth_map=np.random.randint(0, 255, (256, 256), dtype=np.uint8),
                damage_type=damage_type
            )
    
    # Test single damage type
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=temp_dir,
        damage_type='blur',
        batch_size=2,
        num_workers=0
    )
    
    # Test batch
    batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  Input shape: {batch['input'].shape}")
    print(f"  Target shape: {batch['target'].shape}")
    print(f"  Damage types: {batch['damage_type']}")
    
    # Clean up
    import shutil
    shutil.rmtree(temp_dir)

