"""
Inference script for restoring individual images or batches
"""

import torch
import yaml
from pathlib import Path
import argparse
import cv2
import numpy as np
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.damage_classifier import DamageClassifier
from models.router import MoERouter
from models.rgbd_unet import RGBDUNet
from models.moe_system import DamageAwareMoE
from utils.depth_estimator import MiDaSDepthEstimator
from utils.visualization import create_side_by_side


def load_model(config_path='config.yaml'):
    """Load trained MoE model"""
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_dir = Path(config['logging']['checkpoint_dir'])
    
    # Load classifier
    classifier = DamageClassifier(num_classes=3)
    classifier.load_state_dict(
        torch.load(checkpoint_dir / 'damage_classifier_best.pth', 
                   map_location=device)['model_state_dict']
    )
    classifier = classifier.to(device).eval()
    
    # Load router
    router = MoERouter(feature_dim=512, num_experts=3, mode='rule_based')
    router = router.to(device)
    
    # Load experts
    experts = {}
    for damage_type, expert_name in zip(['blur', 'noise', 'scratch'], 
                                          ['deblur', 'denoise', 'scratch']):
        expert = RGBDUNet(n_channels=4, n_classes=3)
        expert.load_state_dict(
            torch.load(checkpoint_dir / f'{damage_type}_expert_best.pth',
                       map_location=device)['model_state_dict']
        )
        experts[expert_name] = expert.to(device).eval()
    
    # Create MoE system
    moe_system = DamageAwareMoE(
        classifier=classifier,
        router=router,
        experts=experts,
        routing_mode='top1',
        expert_names=['deblur', 'denoise', 'scratch']
    )
    
    return moe_system.to(device), device


def restore_image(image_path, moe_system, depth_estimator, device, output_path=None):
    """Restore single image"""
    
    # Load image
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize
    target_size = 256
    original_size = image.shape[:2]
    image_resized = cv2.resize(image, (target_size, target_size))
    
    # Estimate depth
    depth_map = depth_estimator.estimate_depth(image_resized, normalize=True)
    
    # Create RGBD tensor
    rgb_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
    rgb_tensor = (rgb_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
    
    depth_tensor = torch.from_numpy(depth_map).unsqueeze(0).float()
    
    rgbd_input = torch.cat([rgb_tensor, depth_tensor], dim=0).unsqueeze(0)
    rgbd_input = rgbd_input.to(device)
    
    # Restore
    with torch.no_grad():
        results = moe_system(rgbd_input, return_details=True)
    
    restored = results['restored'][0]
    damage_pred = results['damage_pred'][0].item()
    
    # Denormalize
    restored_np = restored.permute(1, 2, 0).cpu().numpy()
    restored_np = (restored_np + 1) * 127.5
    restored_np = np.clip(restored_np, 0, 255).astype(np.uint8)
    
    # Resize back to original size
    restored_np = cv2.resize(restored_np, (original_size[1], original_size[0]))
    
    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save restored image
        restored_bgr = cv2.cvtColor(restored_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), restored_bgr)
        
        # Save side-by-side comparison
        comparison_path = output_path.parent / f"{output_path.stem}_comparison.png"
        create_side_by_side(
            cv2.resize(image, (original_size[1], original_size[0])),
            restored_np,
            str(comparison_path)
        )
    
    damage_types = ['blur', 'noise', 'scratch']
    return restored_np, damage_types[damage_pred]


def main(args):
    print("Loading models...")
    
    # Load MoE system
    moe_system, device = load_model(args.config)
    
    # Load depth estimator
    depth_estimator = MiDaSDepthEstimator(device=device)
    
    print(f"Models loaded on {device}")
    
    # Process input
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        # Single image
        print(f"Processing: {input_path}")
        
        output_path = output_dir / f"{input_path.stem}_restored.png"
        restored, damage_type = restore_image(
            input_path, moe_system, depth_estimator, device, output_path
        )
        
        print(f"Detected damage: {damage_type}")
        print(f"Saved to: {output_path}")
        
    elif input_path.is_dir():
        # Batch processing
        image_files = list(input_path.glob("*.png")) + list(input_path.glob("*.jpg"))
        print(f"Found {len(image_files)} images")
        
        for image_path in tqdm(image_files, desc="Processing images"):
            output_path = output_dir / f"{image_path.stem}_restored.png"
            
            try:
                restored, damage_type = restore_image(
                    image_path, moe_system, depth_estimator, device, output_path
                )
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        print(f"All images saved to: {output_dir}")
    
    else:
        print(f"Error: {input_path} is not a valid file or directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Restore damaged images')
    parser.add_argument('--input', type=str, required=True,
                        help='Input image or directory')
    parser.add_argument('--output', type=str, default='outputs',
                        help='Output directory')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Config file path')
    
    args = parser.parse_args()
    main(args)

