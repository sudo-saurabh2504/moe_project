"""
Test data handling
"""

import torch
import pytest
import numpy as np
import tempfile
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from data.synthetic_damage import SyntheticDamageGenerator
from data.dataset import RGBDRestorationDataset


class TestData:
    """Test data processing"""
    
    def test_damage_generator(self):
        """Test synthetic damage generation"""
        generator = SyntheticDamageGenerator()
        
        test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Test blur
        blurred = generator.apply_gaussian_blur(test_image)
        assert blurred.shape == test_image.shape, "Blurred shape mismatch"
        
        # Test noise
        noisy = generator.apply_gaussian_noise(test_image)
        assert noisy.shape == test_image.shape, "Noisy shape mismatch"
        
        # Test scratches
        scratched = generator.apply_scratches(test_image)
        assert scratched.shape == test_image.shape, "Scratched shape mismatch"
    
    def test_dataset(self):
        """Test RGBD dataset"""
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
        
        assert len(dataset) == 5, "Dataset length mismatch"
        
        # Test __getitem__
        sample = dataset[0]
        assert sample['input'].shape == (4, 256, 256), "Input shape mismatch"
        assert sample['target'].shape == (3, 256, 256), "Target shape mismatch"
        assert isinstance(sample['damage_type'], int), "Damage type should be int"
        
        # Clean up
        import shutil
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

