"""
PyTorch Dataset classes for RGBD restoration
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Callable, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2


class RGBDRestorationDataset(Dataset):
    """
    Dataset for RGBD image restoration
    Loads: damaged_rgb (3 channels), clean_rgb (3 channels), depth_map (1 channel)
    Returns: 4-channel RGBD input and 3-channel RGB target
    """
    
    def __init__(
        self,
        data_dir: str,
        damage_type: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        image_size: int = 256
    ):
        """
        Args:
            data_dir: Root directory containing damage type subdirectories
            damage_type: 'blur', 'noise', or 'scratch'
            split: 'train', 'val', or 'test'
            transform: Albumentations transform
            image_size: Target image size
        """
        self.data_dir = Path(data_dir) / damage_type
        self.damage_type = damage_type
        self.split = split
        self.image_size = image_size
        
        # Damage type to label mapping
        self.damage_to_label = {
            'blur': 0,
            'noise': 1,
            'scratch': 2
        }
        
        # Get all .npz files
        self.samples = sorted(list(self.data_dir.glob("*.npz")))
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {self.data_dir}")
        
        # Create or use provided transform
        if transform is None:
            self.transform = self._default_transform()
        else:
            self.transform = transform
        
        print(f"Loaded {len(self.samples)} {damage_type} samples for {split}")
    
    def _default_transform(self):
        """Create default Albumentations transform"""
        
        if self.split == 'train':
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.3),
                # Color jitter only for RGB, not depth
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ToTensorV2()
            ], additional_targets={'clean': 'image', 'depth': 'mask'})
        else:
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ToTensorV2()
            ], additional_targets={'clean': 'image', 'depth': 'mask'})
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict with keys:
                'input': RGBD tensor [4, H, W]
                'target': Clean RGB tensor [3, H, W]
                'damage_type': Damage label (int)
        """
        # Load .npz file
        sample_path = self.samples[idx]
        data = np.load(sample_path)
        
        damaged_rgb = data['damaged_rgb']  # [H, W, 3]
        clean_rgb = data['clean_rgb']      # [H, W, 3]
        depth_map = data['depth_map']      # [H, W]
        
        # Normalize depth to [0, 1]
        if depth_map.max() > 1.0:
            depth_map = depth_map.astype(np.float32) / 255.0
        
        # Apply transforms
        if self.transform:
            # Apply same geometric transforms to all
            transformed = self.transform(
                image=damaged_rgb,
                clean=clean_rgb,
                depth=depth_map
            )
            
            damaged_rgb = transformed['image']  # [3, H, W]
            clean_rgb = transformed['clean']    # [3, H, W]
            depth_map = transformed['depth']    # [H, W]
        
        # Convert to tensors if not already
        if not isinstance(damaged_rgb, torch.Tensor):
            damaged_rgb = torch.from_numpy(damaged_rgb).float()
            clean_rgb = torch.from_numpy(clean_rgb).float()
            depth_map = torch.from_numpy(depth_map).float()
        
        # Ensure depth is [1, H, W]
        if depth_map.ndim == 2:
            depth_map = depth_map.unsqueeze(0)
        
        # Concatenate RGBD
        rgbd_input = torch.cat([damaged_rgb, depth_map], dim=0)  # [4, H, W]
        
        # Get damage label
        damage_label = self.damage_to_label[self.damage_type]
        
        return {
            'input': rgbd_input,
            'target': clean_rgb,
            'damage_type': damage_label
        }


class MixedDamageDataset(Dataset):
    """
    Dataset that combines all damage types
    Useful for training MoE system end-to-end
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        image_size: int = 256
    ):
        """
        Args:
            data_dir: Root directory containing damage type subdirectories
            split: 'train', 'val', or 'test'
            transform: Albumentations transform
            image_size: Target image size
        """
        self.datasets = []
        
        damage_types = ['blur', 'noise', 'scratch']
        
        for damage_type in damage_types:
            try:
                dataset = RGBDRestorationDataset(
                    data_dir=data_dir,
                    damage_type=damage_type,
                    split=split,
                    transform=transform,
                    image_size=image_size
                )
                self.datasets.append(dataset)
            except ValueError:
                print(f"Warning: No {damage_type} samples found, skipping")
        
        if len(self.datasets) == 0:
            raise ValueError("No valid datasets found")
        
        # Calculate cumulative lengths
        self.cumulative_lengths = []
        cumsum = 0
        for dataset in self.datasets:
            cumsum += len(dataset)
            self.cumulative_lengths.append(cumsum)
    
    def __len__(self):
        return self.cumulative_lengths[-1] if self.cumulative_lengths else 0
    
    def __getitem__(self, idx):
        """
        Find which dataset the index belongs to and fetch sample
        """
        # Find dataset index
        dataset_idx = 0
        for i, cumlen in enumerate(self.cumulative_lengths):
            if idx < cumlen:
                dataset_idx = i
                break
        
        # Calculate local index
        if dataset_idx == 0:
            local_idx = idx
        else:
            local_idx = idx - self.cumulative_lengths[dataset_idx - 1]
        
        return self.datasets[dataset_idx][local_idx]


if __name__ == "__main__":
    # Test dataset
    import tempfile
    import os
    
    # Create temporary test data
    temp_dir = tempfile.mkdtemp()
    blur_dir = Path(temp_dir) / 'blur'
    blur_dir.mkdir(parents=True)
    
    # Create dummy .npz files
    for i in range(5):
        np.savez_compressed(
            blur_dir / f"{i:06d}.npz",
            damaged_rgb=np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
            clean_rgb=np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
            depth_map=np.random.randint(0, 255, (256, 256), dtype=np.uint8),
            damage_type='blur'
        )
    
    # Test dataset
    dataset = RGBDRestorationDataset(
        data_dir=temp_dir,
        damage_type='blur',
        split='train',
        image_size=256
    )
    
    print(f"Dataset length: {len(dataset)}")
    
    # Test __getitem__
    sample = dataset[0]
    print(f"Input shape (RGBD): {sample['input'].shape}")
    print(f"Target shape (RGB): {sample['target'].shape}")
    print(f"Damage type: {sample['damage_type']}")
    
    # Clean up
    import shutil
    shutil.rmtree(temp_dir)

