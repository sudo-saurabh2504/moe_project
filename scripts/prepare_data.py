"""
Prepare synthetic damage dataset from clean images and depth maps
"""

import argparse
import yaml
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from data.synthetic_damage import SyntheticDamageGenerator, create_synthetic_dataset


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create damage generator
    damage_generator = SyntheticDamageGenerator(config.get('damage', None))
    
    print(f"Creating synthetic dataset from {args.input_dir}...")
    print(f"Output directory: {config['data']['root_dir']}")
    
    # Get clean images and depth maps
    input_dir = Path(args.input_dir)
    
    # Assume images are in input_dir/images/ and depths in input_dir/depths/
    image_dir = input_dir / 'images'
    depth_dir = input_dir / 'depths'
    
    if not image_dir.exists():
        print(f"Error: Image directory not found: {image_dir}")
        print("Expected structure:")
        print("  input_dir/")
        print("    images/")
        print("    depths/")
        return
    
    # Get image and depth paths
    image_paths = sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))
    depth_paths = sorted(list(depth_dir.glob("*.png")) + list(depth_dir.glob("*.jpg")))
    
    if len(image_paths) == 0:
        print(f"Error: No images found in {image_dir}")
        return
    
    print(f"Found {len(image_paths)} clean images")
    print(f"Found {len(depth_paths)} depth maps")
    
    # Create synthetic dataset
    create_synthetic_dataset(
        clean_images=[str(p) for p in image_paths],
        depth_maps=[str(p) for p in depth_paths] if depth_paths else [str(p) for p in image_paths],
        output_dir=config['data']['root_dir'],
        num_samples_per_type=args.num_samples,
        damage_generator=damage_generator
    )
    
    print("\nDataset preparation complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Prepare synthetic damage dataset')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing clean images and depth maps')
    parser.add_argument('--num_samples', type=int, default=1000,
                        help='Number of samples per damage type')
    
    args = parser.parse_args()
    main(args)

