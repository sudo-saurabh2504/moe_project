"""
Visualization utilities for image restoration
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
from typing import Optional, List, Union


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    """
    Denormalize image from [-1, 1] to [0, 255]
    
    Args:
        image: Tensor [C, H, W] or [B, C, H, W]
        
    Returns:
        image_np: Numpy array [H, W, C] or [B, H, W, C]
    """
    if image.ndim == 4:
        # Batch of images
        image = image.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
    elif image.ndim == 3:
        image = image.permute(1, 2, 0)  # [C, H, W] -> [H, W, C]
    
    image = image.cpu().numpy()
    image = (image + 1) * 127.5  # [-1, 1] -> [0, 255]
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    return image


def visualize_restoration(
    damaged: torch.Tensor,
    restored: torch.Tensor,
    target: torch.Tensor,
    depth: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Visualize restoration results
    
    Args:
        damaged: Damaged RGB image [3, H, W]
        restored: Restored RGB image [3, H, W]
        target: Target clean image [3, H, W]
        depth: Optional depth map [1, H, W]
        save_path: Path to save figure
        show: Whether to display figure
    """
    # Denormalize images
    damaged_np = denormalize_image(damaged)
    restored_np = denormalize_image(restored)
    target_np = denormalize_image(target)
    
    # Create figure
    if depth is not None:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Depth visualization
        depth_np = depth.squeeze().cpu().numpy()
        depth_colored = cv2.applyColorMap(
            (depth_np * 255).astype(np.uint8),
            cv2.COLORMAP_INFERNO
        )
        depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        
        axes[0].imshow(damaged_np)
        axes[0].set_title('Damaged Input')
        axes[0].axis('off')
        
        axes[1].imshow(depth_colored)
        axes[1].set_title('Depth Map')
        axes[1].axis('off')
        
        axes[2].imshow(restored_np)
        axes[2].set_title('Restored')
        axes[2].axis('off')
        
        axes[3].imshow(target_np)
        axes[3].set_title('Ground Truth')
        axes[3].axis('off')
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(damaged_np)
        axes[0].set_title('Damaged Input')
        axes[0].axis('off')
        
        axes[1].imshow(restored_np)
        axes[1].set_title('Restored')
        axes[1].axis('off')
        
        axes[2].imshow(target_np)
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_comparison(
    images_dict: dict,
    save_path: str,
    titles: Optional[List[str]] = None
):
    """
    Save comparison of multiple images
    
    Args:
        images_dict: Dictionary of {name: image_tensor}
        save_path: Path to save figure
        titles: Optional custom titles
    """
    num_images = len(images_dict)
    
    fig, axes = plt.subplots(1, num_images, figsize=(5 * num_images, 5))
    
    if num_images == 1:
        axes = [axes]
    
    for idx, (name, image) in enumerate(images_dict.items()):
        if isinstance(image, torch.Tensor):
            if image.shape[0] == 3:  # RGB
                image_np = denormalize_image(image)
            elif image.shape[0] == 1:  # Depth or grayscale
                image_np = image.squeeze().cpu().numpy()
                image_np = (image_np * 255).astype(np.uint8)
                image_np = cv2.applyColorMap(image_np, cv2.COLORMAP_INFERNO)
                image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        else:
            image_np = image
        
        axes[idx].imshow(image_np)
        title = titles[idx] if titles else name
        axes[idx].set_title(title)
        axes[idx].axis('off')
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_batch_results(
    batch_damaged: torch.Tensor,
    batch_restored: torch.Tensor,
    batch_target: torch.Tensor,
    batch_depth: Optional[torch.Tensor] = None,
    num_samples: int = 4,
    save_path: Optional[str] = None
):
    """
    Visualize multiple restoration results in a grid
    
    Args:
        batch_damaged: Batch of damaged images [B, 3, H, W]
        batch_restored: Batch of restored images [B, 3, H, W]
        batch_target: Batch of target images [B, 3, H, W]
        batch_depth: Optional batch of depth maps [B, 1, H, W]
        num_samples: Number of samples to visualize
        save_path: Path to save figure
    """
    num_samples = min(num_samples, batch_damaged.shape[0])
    
    if batch_depth is not None:
        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    else:
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Denormalize
        damaged_np = denormalize_image(batch_damaged[i])
        restored_np = denormalize_image(batch_restored[i])
        target_np = denormalize_image(batch_target[i])
        
        axes[i, 0].imshow(damaged_np)
        if i == 0:
            axes[i, 0].set_title('Damaged')
        axes[i, 0].axis('off')
        
        if batch_depth is not None:
            depth_np = batch_depth[i].squeeze().cpu().numpy()
            depth_colored = cv2.applyColorMap(
                (depth_np * 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO
            )
            depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
            
            axes[i, 1].imshow(depth_colored)
            if i == 0:
                axes[i, 1].set_title('Depth')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(restored_np)
            if i == 0:
                axes[i, 2].set_title('Restored')
            axes[i, 2].axis('off')
            
            axes[i, 3].imshow(target_np)
            if i == 0:
                axes[i, 3].set_title('Target')
            axes[i, 3].axis('off')
        else:
            axes[i, 1].imshow(restored_np)
            if i == 0:
                axes[i, 1].set_title('Restored')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(target_np)
            if i == 0:
                axes[i, 2].set_title('Target')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved batch visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_side_by_side(
    image1: Union[torch.Tensor, np.ndarray],
    image2: Union[torch.Tensor, np.ndarray],
    save_path: str
):
    """
    Create side-by-side comparison
    
    Args:
        image1: First image (damaged/input)
        image2: Second image (restored/output)
        save_path: Path to save comparison
    """
    if isinstance(image1, torch.Tensor):
        image1 = denormalize_image(image1)
    if isinstance(image2, torch.Tensor):
        image2 = denormalize_image(image2)
    
    # Concatenate horizontally
    combined = np.hstack([image1, image2])
    
    # Save
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, combined_bgr)


if __name__ == "__main__":
    # Test visualization
    print("Testing visualization utilities...")
    
    # Create test tensors
    damaged = torch.randn(3, 256, 256)
    restored = torch.randn(3, 256, 256)
    target = torch.randn(3, 256, 256)
    depth = torch.rand(1, 256, 256)
    
    # Test single visualization
    visualize_restoration(
        damaged, restored, target, depth,
        save_path="test_restoration.png",
        show=False
    )
    print("Saved test_restoration.png")
    
    # Test batch visualization
    batch_damaged = torch.randn(4, 3, 256, 256)
    batch_restored = torch.randn(4, 3, 256, 256)
    batch_target = torch.randn(4, 3, 256, 256)
    batch_depth = torch.rand(4, 1, 256, 256)
    
    visualize_batch_results(
        batch_damaged, batch_restored, batch_target, batch_depth,
        num_samples=4,
        save_path="test_batch.png"
    )
    print("Saved test_batch.png")

