"""
Depth-Aware Fusion Module
Fuses RGB and depth features with learnable attention
"""

import torch
import torch.nn as nn


class DepthAwareFusion(nn.Module):
    """
    Fusion module that processes RGB and depth separately,
    then combines them with learnable attention weights
    """
    
    def __init__(self, rgb_channels=3, depth_channels=1, out_channels=64):
        super(DepthAwareFusion, self).__init__()
        
        # Separate processing for RGB
        self.rgb_conv = nn.Sequential(
            nn.Conv2d(rgb_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Separate processing for depth
        self.depth_conv = nn.Sequential(
            nn.Conv2d(depth_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Learnable attention weights
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 2, kernel_size=1),
            nn.Softmax(dim=1)  # Softmax over RGB and depth weights
        )
        
        # Final fusion conv
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, rgbd):
        """
        Args:
            rgbd: Input tensor [B, 4, H, W] (RGBD)
        Returns:
            fused: Fused features [B, out_channels, H, W]
        """
        # Split RGBD into RGB and depth
        rgb = rgbd[:, :3, :, :]
        depth = rgbd[:, 3:4, :, :]
        
        # Process separately
        rgb_features = self.rgb_conv(rgb)
        depth_features = self.depth_conv(depth)
        
        # Compute attention weights
        concat_features = torch.cat([rgb_features, depth_features], dim=1)
        attention_weights = self.attention(concat_features)  # [B, 2, H, W]
        
        # Apply attention
        rgb_weight = attention_weights[:, 0:1, :, :]
        depth_weight = attention_weights[:, 1:2, :, :]
        
        fused = rgb_features * rgb_weight + depth_features * depth_weight
        
        # Final fusion
        fused = self.fusion_conv(fused)
        
        return fused


class SimpleRGBDFusion(nn.Module):
    """
    Simpler fusion: just concatenate and apply conv
    This is the baseline approach mentioned in the plan
    """
    
    def __init__(self, in_channels=4, out_channels=64):
        super(SimpleRGBDFusion, self).__init__()
        
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, rgbd):
        """
        Args:
            rgbd: Input tensor [B, 4, H, W] (RGBD)
        Returns:
            fused: Fused features [B, out_channels, H, W]
        """
        return self.fusion(rgbd)


if __name__ == "__main__":
    # Test both fusion modules
    x = torch.randn(2, 4, 256, 256)
    
    # Test DepthAwareFusion
    fusion1 = DepthAwareFusion()
    out1 = fusion1(x)
    print(f"DepthAwareFusion output shape: {out1.shape}")
    
    # Test SimpleRGBDFusion
    fusion2 = SimpleRGBDFusion()
    out2 = fusion2(x)
    print(f"SimpleRGBDFusion output shape: {out2.shape}")

