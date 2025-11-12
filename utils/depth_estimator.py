"""
Monocular Depth Estimation using MiDaS
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Union, Optional


class MiDaSDepthEstimator:
    """
    Wrapper for MiDaS monocular depth estimation
    Uses DPT_Large model for high-quality depth maps
    """
    
    def __init__(self, model_type: str = 'DPT_Large', device: Optional[str] = None):
        """
        Args:
            model_type: MiDaS model variant ('DPT_Large', 'DPT_Hybrid', 'MiDaS_small')
            device: Device to run on ('cuda' or 'cpu')
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model_type = model_type
        
        # Load MiDaS model from torch hub
        print(f"Loading MiDaS {model_type} model...")
        try:
            self.model = torch.hub.load("intel-isl/MiDaS", model_type, pretrained=True)
            self.model.to(self.device)
            self.model.eval()
            print(f"MiDaS model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Error loading MiDaS model: {e}")
            print("Falling back to DPT_Hybrid...")
            self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Hybrid", pretrained=True)
            self.model.to(self.device)
            self.model.eval()
        
        # Load transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        
        if model_type in ["DPT_Large", "DPT_Hybrid"]:
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform
    
    def estimate_depth(
        self,
        image: Union[np.ndarray, torch.Tensor],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Estimate depth map from RGB image
        
        Args:
            image: RGB image as numpy array [H, W, 3] (0-255) or torch tensor [3, H, W] (-1 to 1)
            normalize: If True, normalize depth to [0, 1]
            
        Returns:
            depth_map: Depth map as numpy array [H, W] (normalized if normalize=True)
        """
        # Convert torch tensor to numpy if needed
        if isinstance(image, torch.Tensor):
            if image.ndim == 4:
                image = image[0]  # Remove batch dimension
            image = image.permute(1, 2, 0).cpu().numpy()  # [3, H, W] -> [H, W, 3]
            # Denormalize from [-1, 1] to [0, 255]
            image = ((image + 1) * 127.5).astype(np.uint8)
        
        # Ensure RGB format
        if image.shape[2] == 3:
            # Convert BGR to RGB if needed (OpenCV loads as BGR)
            # We assume input is already RGB
            pass
        
        # Apply MiDaS transform
        input_batch = self.transform(image).to(self.device)
        
        # Predict depth
        with torch.no_grad():
            prediction = self.model(input_batch)
            
            # Resize to original resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        
        # Normalize to [0, 1] if requested
        if normalize:
            depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        
        return depth_map
    
    def estimate_depth_batch(
        self,
        images: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Estimate depth for batch of images
        
        Args:
            images: Batch of RGB images [B, 3, H, W] (normalized -1 to 1)
            normalize: If True, normalize depth to [0, 1]
            
        Returns:
            depth_maps: Batch of depth maps [B, 1, H, W]
        """
        batch_size = images.shape[0]
        depth_maps = []
        
        for i in range(batch_size):
            depth = self.estimate_depth(images[i], normalize=normalize)
            depth_maps.append(depth)
        
        # Stack and convert to tensor
        depth_maps = np.stack(depth_maps, axis=0)  # [B, H, W]
        depth_maps = torch.from_numpy(depth_maps).unsqueeze(1).float()  # [B, 1, H, W]
        
        return depth_maps
    
    def check_depth_quality(self, depth_map: np.ndarray, threshold: float = 0.1) -> bool:
        """
        Check if depth map has sufficient variance (not flat/poor quality)
        
        Args:
            depth_map: Depth map [H, W]
            threshold: Minimum variance threshold
            
        Returns:
            is_good: True if depth map has good quality
        """
        variance = np.var(depth_map)
        return variance > threshold
    
    def visualize_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Create visualization of depth map (colorized)
        
        Args:
            depth_map: Depth map [H, W]
            
        Returns:
            colored_depth: Colorized depth map [H, W, 3]
        """
        # Normalize to [0, 255]
        depth_normalized = ((depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8) * 255).astype(np.uint8)
        
        # Apply colormap
        colored_depth = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
        
        return colored_depth


def create_rgbd_from_rgb(
    rgb_image: Union[np.ndarray, torch.Tensor],
    depth_estimator: Optional[MiDaSDepthEstimator] = None
) -> torch.Tensor:
    """
    Create RGBD tensor from RGB image using depth estimation
    
    Args:
        rgb_image: RGB image as numpy [H, W, 3] or tensor [3, H, W]
        depth_estimator: MiDaS depth estimator (creates new if None)
        
    Returns:
        rgbd: RGBD tensor [4, H, W]
    """
    if depth_estimator is None:
        depth_estimator = MiDaSDepthEstimator()
    
    # Estimate depth
    depth_map = depth_estimator.estimate_depth(rgb_image, normalize=True)
    
    # Convert to tensor if needed
    if isinstance(rgb_image, np.ndarray):
        rgb_image = torch.from_numpy(rgb_image).permute(2, 0, 1).float() / 255.0
        rgb_image = (rgb_image - 0.5) / 0.5  # Normalize to [-1, 1]
    
    depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).float()
    
    # Concatenate RGBD
    rgbd = torch.cat([rgb_image, depth_tensor], dim=0)
    
    return rgbd


if __name__ == "__main__":
    # Test depth estimator
    print("Testing MiDaS Depth Estimator...")
    
    estimator = MiDaSDepthEstimator(model_type='DPT_Large')
    
    # Create test image
    test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Estimate depth
    depth_map = estimator.estimate_depth(test_image, normalize=True)
    print(f"Depth map shape: {depth_map.shape}")
    print(f"Depth range: [{depth_map.min():.4f}, {depth_map.max():.4f}]")
    
    # Check quality
    is_good = estimator.check_depth_quality(depth_map)
    print(f"Depth quality good: {is_good}")
    
    # Test batch estimation
    test_batch = torch.randn(2, 3, 256, 256)
    depth_batch = estimator.estimate_depth_batch(test_batch)
    print(f"Batch depth shape: {depth_batch.shape}")
    
    # Test RGBD creation
    rgbd = create_rgbd_from_rgb(test_image, estimator)
    print(f"RGBD shape: {rgbd.shape}")
    
    print("Depth estimator test complete!")

