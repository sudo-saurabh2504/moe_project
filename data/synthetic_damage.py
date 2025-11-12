"""
Synthetic Damage Generation
Creates damaged versions of images with blur, noise, and scratches
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import random


class SyntheticDamageGenerator:
    """
    Generates synthetic damage on images
    Supports: blur, noise, scratches
    """
    
    def __init__(self, damage_params: Optional[dict] = None):
        """
        Args:
            damage_params: Dictionary with damage parameters
        """
        if damage_params is None:
            damage_params = {
                'blur': {
                    'gaussian_sigma_range': [3, 7],
                    'motion_blur_kernel_range': [15, 25]
                },
                'noise': {
                    'gaussian_sigma_range': [15, 50]
                },
                'scratch': {
                    'num_scratches_range': [5, 15],
                    'width_range': [2, 5],
                    'length_range': [50, 200]
                }
            }
        
        self.damage_params = damage_params
    
    def apply_gaussian_blur(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian blur
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
        Returns:
            blurred: Blurred image
        """
        sigma = random.uniform(*self.damage_params['blur']['gaussian_sigma_range'])
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
        return blurred
    
    def apply_motion_blur(self, image: np.ndarray) -> np.ndarray:
        """
        Apply motion blur
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
        Returns:
            blurred: Motion blurred image
        """
        kernel_size = random.randint(*self.damage_params['blur']['motion_blur_kernel_range'])
        
        # Random angle for motion blur
        angle = random.uniform(0, 180)
        
        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # Rotate kernel
        M = cv2.getRotationMatrix2D((kernel_size / 2, kernel_size / 2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        
        # Apply kernel
        blurred = cv2.filter2D(image, -1, kernel)
        return blurred
    
    def apply_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian noise
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
        Returns:
            noisy: Noisy image
        """
        sigma = random.uniform(*self.damage_params['noise']['gaussian_sigma_range'])
        
        noise = np.random.normal(0, sigma, image.shape)
        noisy = image + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        
        return noisy
    
    def apply_scratches(self, image: np.ndarray) -> np.ndarray:
        """
        Apply random line scratches
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
        Returns:
            scratched: Image with scratches
        """
        scratched = image.copy()
        h, w = image.shape[:2]
        
        num_scratches = random.randint(*self.damage_params['scratch']['num_scratches_range'])
        
        for _ in range(num_scratches):
            # Random start and end points
            x1 = random.randint(0, w - 1)
            y1 = random.randint(0, h - 1)
            
            # Random length and angle
            length = random.randint(*self.damage_params['scratch']['length_range'])
            angle = random.uniform(0, 2 * np.pi)
            
            x2 = int(x1 + length * np.cos(angle))
            y2 = int(y1 + length * np.sin(angle))
            
            # Clip to image bounds
            x2 = np.clip(x2, 0, w - 1)
            y2 = np.clip(y2, 0, h - 1)
            
            # Random width and color (typically white or black)
            width = random.randint(*self.damage_params['scratch']['width_range'])
            color = random.choice([
                (255, 255, 255),  # White
                (0, 0, 0),        # Black
                (200, 200, 200),  # Gray
            ])
            
            # Draw line
            cv2.line(scratched, (x1, y1), (x2, y2), color, width)
        
        return scratched
    
    def generate_damage(
        self,
        image: np.ndarray,
        damage_type: str
    ) -> np.ndarray:
        """
        Generate specific type of damage
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
            damage_type: 'blur', 'noise', or 'scratch'
        Returns:
            damaged: Damaged image
        """
        if damage_type == 'blur':
            # Randomly choose between Gaussian and motion blur
            if random.random() < 0.5:
                return self.apply_gaussian_blur(image)
            else:
                return self.apply_motion_blur(image)
        
        elif damage_type == 'noise':
            return self.apply_gaussian_noise(image)
        
        elif damage_type == 'scratch':
            return self.apply_scratches(image)
        
        else:
            raise ValueError(f"Unknown damage type: {damage_type}")
    
    def generate_mixed_damage(
        self,
        image: np.ndarray,
        damage_types: Optional[list] = None,
        num_damages: int = 1
    ) -> Tuple[np.ndarray, list]:
        """
        Apply multiple damage types
        Args:
            image: RGB image [H, W, 3], values in [0, 255]
            damage_types: List of damage types to choose from
            num_damages: Number of damage types to apply
        Returns:
            damaged: Damaged image
            applied_damages: List of applied damage types
        """
        if damage_types is None:
            damage_types = ['blur', 'noise', 'scratch']
        
        damaged = image.copy()
        applied_damages = random.sample(damage_types, min(num_damages, len(damage_types)))
        
        for damage_type in applied_damages:
            damaged = self.generate_damage(damaged, damage_type)
        
        return damaged, applied_damages


def create_synthetic_dataset(
    clean_images: list,
    depth_maps: list,
    output_dir: str,
    num_samples_per_type: int = 1000,
    damage_generator: Optional[SyntheticDamageGenerator] = None
):
    """
    Create synthetic damage dataset from clean images and depth maps
    
    Args:
        clean_images: List of clean RGB image paths
        depth_maps: List of corresponding depth map paths
        output_dir: Directory to save synthetic dataset
        num_samples_per_type: Number of samples per damage type
        damage_generator: SyntheticDamageGenerator instance
    """
    import os
    from pathlib import Path
    from tqdm import tqdm
    
    if damage_generator is None:
        damage_generator = SyntheticDamageGenerator()
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    damage_types = ['blur', 'noise', 'scratch']
    
    for damage_type in damage_types:
        print(f"Generating {damage_type} samples...")
        
        damage_dir = Path(output_dir) / damage_type
        damage_dir.mkdir(exist_ok=True)
        
        for i in tqdm(range(num_samples_per_type)):
            # Randomly select image
            idx = random.randint(0, len(clean_images) - 1)
            
            # Load clean image
            clean_img = cv2.imread(clean_images[idx])
            clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)
            
            # Load depth map
            depth_map = cv2.imread(depth_maps[idx], cv2.IMREAD_GRAYSCALE)
            
            # Generate damage
            damaged_img = damage_generator.generate_damage(clean_img, damage_type)
            
            # Save as .npz file
            save_path = damage_dir / f"{i:06d}.npz"
            np.savez_compressed(
                save_path,
                damaged_rgb=damaged_img,
                clean_rgb=clean_img,
                depth_map=depth_map,
                damage_type=damage_type
            )
    
    print(f"Synthetic dataset created in {output_dir}")


if __name__ == "__main__":
    # Test damage generation
    generator = SyntheticDamageGenerator()
    
    # Create test image
    test_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Test each damage type
    blur_img = generator.generate_damage(test_img, 'blur')
    print(f"Blur image shape: {blur_img.shape}")
    
    noise_img = generator.generate_damage(test_img, 'noise')
    print(f"Noise image shape: {noise_img.shape}")
    
    scratch_img = generator.generate_damage(test_img, 'scratch')
    print(f"Scratch image shape: {scratch_img.shape}")
    
    # Test mixed damage
    mixed_img, applied = generator.generate_mixed_damage(test_img, num_damages=2)
    print(f"Mixed damage applied: {applied}")

