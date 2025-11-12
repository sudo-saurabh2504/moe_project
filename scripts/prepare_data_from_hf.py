"""
Prepare synthetic damage dataset directly from HuggingFace NYU Depth dataset
"""

import argparse
import yaml
from pathlib import Path
import sys
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from data.synthetic_damage import SyntheticDamageGenerator


def load_huggingface_nyu(dataset_path):
    """Load NYU Depth dataset from HuggingFace format"""
    try:
        from datasets import load_from_disk
        
        print(f"Loading HuggingFace dataset from {dataset_path}...")
        dataset = load_from_disk(str(dataset_path))
        
        return dataset
    except ImportError:
        print("Error: datasets library not installed")
        print("Install with: pip install datasets")
        return None
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None


def to_numpy_array(data):
    """Convert various formats to numpy array"""
    if isinstance(data, np.ndarray):
        return data.copy()
    elif isinstance(data, Image.Image):
        return np.array(data)
    elif isinstance(data, (list, tuple)):
        # Handle nested lists
        try:
            arr = np.array(data)
            # If it's a list of lists (nested), try to flatten
            if arr.dtype == object:
                # Try to convert list of lists to array
                try:
                    arr = np.stack([np.array(x) for x in data])
                except:
                    # If that fails, try direct conversion
                    arr = np.array(data, dtype=np.float32)
            return arr
        except Exception as e:
            print(f"  Warning: Could not convert list to array: {e}")
            return None
    else:
        try:
            return np.array(data)
        except:
            return None


def extract_image_from_hf_sample(sample):
    """Extract RGB image from HuggingFace sample"""
    # Try common keys for images
    image_keys = ['image', 'rgb', 'rgb_image', 'color', 'img']
    
    for key in image_keys:
        if key in sample:
            img = sample[key]
            img_array = to_numpy_array(img)
            if img_array is not None:
                # Ensure it's a valid image array
                if img_array.ndim >= 2:
                    return img_array
    
    # Try to find any PIL Image or array-like field
    for key, value in sample.items():
        if isinstance(value, (Image.Image, np.ndarray)):
            img_array = to_numpy_array(value)
            if img_array is not None and img_array.ndim >= 2:
                return img_array
        elif isinstance(value, (list, tuple)) and len(value) > 0:
            # Check if it looks like image data
            try:
                img_array = to_numpy_array(value)
                if img_array is not None and img_array.ndim >= 2:
                    return img_array
            except:
                continue
    
    return None


def extract_depth_from_hf_sample(sample):
    """Extract depth map from HuggingFace sample"""
    # Try common keys for depth
    depth_keys = ['depth', 'depth_map', 'depth_image', 'disparity']
    
    for key in depth_keys:
        if key in sample:
            depth = sample[key]
            depth_array = to_numpy_array(depth)
            if depth_array is not None:
                # Ensure it's a valid depth array
                if depth_array.ndim >= 2:
                    return depth_array
    
    # Try to find any depth-like field
    for key, value in sample.items():
        if 'depth' in key.lower() or 'disparity' in key.lower():
            depth_array = to_numpy_array(value)
            if depth_array is not None and depth_array.ndim >= 2:
                return depth_array
    
    return None


def normalize_image_to_uint8(image):
    """Normalize image to uint8 format [H, W, 3]"""
    # Convert to numpy if needed
    if not isinstance(image, np.ndarray):
        image = to_numpy_array(image)
        if image is None:
            return None
    
    # Handle different dimensions
    if image.ndim == 2:
        # Grayscale - convert to RGB
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3:
        if image.shape[2] == 1:
            # Single channel - convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            # RGBA - convert to RGB
            image = image[:, :, :3]
        elif image.shape[2] != 3:
            # Unknown format, try to take first 3 channels
            image = image[:, :, :3]
    else:
        print(f"  Warning: Unexpected image shape: {image.shape}")
        return None
    
    # Normalize to uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
    
    return image


def normalize_depth_to_uint8(depth):
    """Normalize depth map to uint8 format [H, W]"""
    # Convert to numpy if needed
    if not isinstance(depth, np.ndarray):
        depth = to_numpy_array(depth)
        if depth is None:
            return None
    
    # Handle different dimensions
    if depth.ndim == 3:
        # Multi-channel depth - convert to grayscale
        if depth.shape[2] == 3:
            depth = cv2.cvtColor(depth, cv2.COLOR_RGB2GRAY)
        else:
            depth = depth[:, :, 0]
    elif depth.ndim != 2:
        print(f"  Warning: Unexpected depth shape: {depth.shape}")
        return None
    
    # Normalize to uint8
    if depth.dtype != np.uint8:
        if depth.max() <= 1.0:
            depth = (depth * 255).astype(np.uint8)
        else:
            # Normalize to 0-255 range
            depth_min, depth_max = depth.min(), depth.max()
            if depth_max > depth_min:
                depth = ((depth - depth_min) / (depth_max - depth_min + 1e-8) * 255).astype(np.uint8)
            else:
                depth = np.zeros_like(depth, dtype=np.uint8)
    
    return depth


def process_hf_dataset_to_synthetic(
    dataset_path,
    output_dir,
    num_samples_per_type=1000,
    split='train',
    damage_params=None
):
    """
    Process HuggingFace NYU Depth dataset directly to synthetic damage dataset
    
    Args:
        dataset_path: Path to HuggingFace dataset (with train/val directories)
        output_dir: Output directory for synthetic damage dataset
        num_samples_per_type: Number of samples per damage type
        split: Which split to use ('train' or 'val')
        damage_params: Damage generation parameters
    """
    # Load dataset
    dataset = load_huggingface_nyu(dataset_path)
    if dataset is None:
        return
    
    # Get the split
    if split in dataset:
        split_dataset = dataset[split]
    else:
        print(f"Warning: Split '{split}' not found, using 'train'")
        split_dataset = dataset['train'] if 'train' in dataset else list(dataset.values())[0]
    
    print(f"Found {len(split_dataset)} samples in {split} split")
    
    # Print dataset structure for debugging
    if len(split_dataset) > 0:
        print(f"Sample keys: {list(split_dataset[0].keys())}")
        print(f"Sample data types:")
        for key, value in split_dataset[0].items():
            print(f"  {key}: {type(value)}")
    
    # Initialize damage generator
    damage_generator = SyntheticDamageGenerator(damage_params)
    
    # Create output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    damage_types = ['blur', 'noise', 'scratch']
    
    # Track successful samples
    successful_samples = {dt: 0 for dt in damage_types}
    failed_samples = {dt: 0 for dt in damage_types}
    
    for damage_type in damage_types:
        print(f"\nGenerating {damage_type} samples...")
        
        damage_dir = output_path / damage_type
        damage_dir.mkdir(exist_ok=True)
        
        # Sample random indices (with replacement if needed)
        total_samples = len(split_dataset)
        if num_samples_per_type > total_samples:
            print(f"  Warning: Requested {num_samples_per_type} samples but only {total_samples} available. Using all samples.")
            indices = list(range(total_samples))
            # Repeat indices to get enough samples
            while len(indices) < num_samples_per_type:
                indices.extend(np.random.choice(total_samples, min(num_samples_per_type - len(indices), total_samples), replace=False).tolist())
            indices = indices[:num_samples_per_type]
        else:
            indices = np.random.choice(total_samples, num_samples_per_type, replace=False)
        
        sample_idx = 0
        for idx in tqdm(indices, desc=f"  {damage_type}"):
            max_retries = 10
            retry_count = 0
            success = False
            
            while retry_count < max_retries and not success:
                try:
                    # Get sample
                    sample = split_dataset[int(idx)]
                    
                    # Extract RGB image
                    rgb_image = extract_image_from_hf_sample(sample)
                    if rgb_image is None:
                        failed_samples[damage_type] += 1
                        # Try next index
                        idx = (idx + 1) % total_samples
                        retry_count += 1
                        continue
                    
                    # Normalize image
                    rgb_image = normalize_image_to_uint8(rgb_image)
                    if rgb_image is None:
                        failed_samples[damage_type] += 1
                        idx = (idx + 1) % total_samples
                        retry_count += 1
                        continue
                    
                    # Extract depth map
                    depth_map = extract_depth_from_hf_sample(sample)
                    if depth_map is None:
                        # Create dummy depth if not available
                        depth_map = np.zeros((rgb_image.shape[0], rgb_image.shape[1]), dtype=np.uint8)
                    else:
                        # Normalize depth
                        depth_map = normalize_depth_to_uint8(depth_map)
                        if depth_map is None:
                            depth_map = np.zeros((rgb_image.shape[0], rgb_image.shape[1]), dtype=np.uint8)
                    
                    # Resize depth to match image if needed
                    if rgb_image.shape[:2] != depth_map.shape[:2]:
                        depth_map = cv2.resize(depth_map, (rgb_image.shape[1], rgb_image.shape[0]), interpolation=cv2.INTER_NEAREST)
                    
                    # Generate damage
                    clean_rgb = rgb_image.copy()
                    damaged_rgb = damage_generator.generate_damage(clean_rgb, damage_type)
                    
                    # Save as .npz file
                    save_path = damage_dir / f"{sample_idx:06d}.npz"
                    np.savez_compressed(
                        save_path,
                        damaged_rgb=damaged_rgb,
                        clean_rgb=clean_rgb,
                        depth_map=depth_map,
                        damage_type=damage_type
                    )
                    
                    successful_samples[damage_type] += 1
                    sample_idx += 1
                    success = True
                    
                except Exception as e:
                    failed_samples[damage_type] += 1
                    retry_count += 1
                    # Try next index
                    idx = (idx + 1) % total_samples
                    if retry_count >= max_retries:
                        print(f"  Warning: Failed to process sample {idx} after {max_retries} retries: {e}")
        
        print(f"  ✓ Generated {successful_samples[damage_type]} samples for {damage_type}")
        if failed_samples[damage_type] > 0:
            print(f"  ⚠ Failed {failed_samples[damage_type]} samples for {damage_type}")
    
    print(f"\n✓ Synthetic dataset created in {output_dir}")
    print(f"Summary:")
    for dt in damage_types:
        print(f"  {dt}: {successful_samples[dt]} successful, {failed_samples[dt]} failed")


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    dataset_path = Path(args.input_dir)
    output_dir = config['data']['root_dir']
    
    # Check if it's a HuggingFace dataset
    if (dataset_path / 'train').exists() or (dataset_path / 'dataset_info.json').exists():
        print("Detected HuggingFace dataset format")
        
        # Process directly from HuggingFace format
        process_hf_dataset_to_synthetic(
            dataset_path=dataset_path,
            output_dir=output_dir,
            num_samples_per_type=args.num_samples,
            split=args.split,
            damage_params=config.get('damage', None)
        )
    else:
        print("Error: Could not detect HuggingFace dataset format")
        print("Expected structure: dataset_path/train/ or dataset_path/dataset_info.json")
        print("Please use the original prepare_data.py for folder-based datasets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Prepare synthetic damage from HuggingFace dataset')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Path to HuggingFace dataset directory')
    parser.add_argument('--output_dir', type=str, default='./data',
                        help='Output directory for synthetic damage dataset')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples per damage type')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val'],
                        help='Which split to use')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    
    args = parser.parse_args()
    main(args)