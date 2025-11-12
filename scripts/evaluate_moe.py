"""
Evaluate complete MoE system on test set
"""

import torch
import yaml
from pathlib import Path
import argparse
from tqdm import tqdm
import numpy as np
import json

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.damage_classifier import DamageClassifier
from models.router import MoERouter
from models.rgbd_unet import RGBDUNet
from models.moe_system import DamageAwareMoE
from data.dataloader import create_mixed_dataloaders
from utils.metrics import compute_all_metrics, MetricsTracker
from utils.visualization import visualize_batch_results


def load_checkpoint(model, checkpoint_path, device):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def evaluate_moe(moe_system, dataloader, device, output_dir=None):
    """Evaluate MoE system"""
    moe_system.eval()
    
    # Metrics per damage type
    damage_types = ['blur', 'noise', 'scratch']
    metrics_per_type = {
        dtype: MetricsTracker(['psnr', 'ssim', 'lpips'])
        for dtype in damage_types
    }
    
    overall_metrics = MetricsTracker(['psnr', 'ssim', 'lpips'])
    
    # Routing accuracy
    correct_routing = 0
    total_samples = 0
    
    # Confusion matrix for routing
    routing_confusion = np.zeros((3, 3), dtype=np.int32)
    
    print("Evaluating MoE system...")
    pbar = tqdm(dataloader, desc="Evaluation")
    
    sample_count = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            inputs = batch['input'].to(device)
            targets = batch['target'].to(device)
            true_labels = batch['damage_type'].to(device)
            
            # Forward pass with details
            results = moe_system(inputs, return_details=True)
            restored = results['restored']
            damage_pred = results['damage_pred']
            routing_decision = results['routing_decision']
            
            # Compute metrics
            batch_metrics = compute_all_metrics(restored, targets, device=device)
            overall_metrics.update(batch_metrics, n=inputs.size(0))
            
            # Metrics per damage type
            for i, true_label in enumerate(true_labels):
                label_idx = true_label.item()
                dtype = damage_types[label_idx]
                
                # Compute metrics for this sample
                sample_metrics = compute_all_metrics(
                    restored[i:i+1], targets[i:i+1], device=device
                )
                metrics_per_type[dtype].update(sample_metrics, n=1)
                
                # Routing accuracy
                pred_label = routing_decision[i].item()
                if pred_label == label_idx:
                    correct_routing += 1
                
                routing_confusion[label_idx, pred_label] += 1
                total_samples += 1
            
            # Save visualizations for first batch
            if batch_idx == 0 and output_dir is not None:
                damaged_rgb = inputs[:, :3, :, :]
                depth = inputs[:, 3:4, :, :]
                
                save_path = Path(output_dir) / "evaluation_samples.png"
                visualize_batch_results(
                    damaged_rgb, restored, targets, depth,
                    num_samples=min(4, inputs.size(0)),
                    save_path=str(save_path)
                )
            
            # Update progress bar
            pbar.set_postfix({
                'psnr': f'{overall_metrics.meters["psnr"].avg:.2f}',
                'routing_acc': f'{correct_routing/total_samples:.4f}'
            })
            
            sample_count += inputs.size(0)
    
    # Compute routing accuracy
    routing_accuracy = correct_routing / total_samples
    
    # Print results
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    print("\nOverall Metrics:")
    overall_avg = overall_metrics.get_averages()
    print(f"  PSNR: {overall_avg['psnr']:.2f} dB")
    print(f"  SSIM: {overall_avg['ssim']:.4f}")
    if overall_avg['lpips'] is not None:
        print(f"  LPIPS: {overall_avg['lpips']:.4f}")
    
    print("\nMetrics per Damage Type:")
    for dtype in damage_types:
        metrics_avg = metrics_per_type[dtype].get_averages()
        print(f"\n  {dtype.upper()}:")
        print(f"    PSNR: {metrics_avg['psnr']:.2f} dB")
        print(f"    SSIM: {metrics_avg['ssim']:.4f}")
        if metrics_avg['lpips'] is not None:
            print(f"    LPIPS: {metrics_avg['lpips']:.4f}")
    
    print(f"\nRouting Accuracy: {routing_accuracy:.4f} ({correct_routing}/{total_samples})")
    
    print("\nRouting Confusion Matrix:")
    print("             Predicted")
    print("             Blur   Noise  Scratch")
    for i, dtype in enumerate(damage_types):
        print(f"  {dtype:7s}  {routing_confusion[i, 0]:5d}  {routing_confusion[i, 1]:5d}  {routing_confusion[i, 2]:5d}")
    
    print("="*80)
    
    # Save results to JSON
    if output_dir is not None:
        results_dict = {
            'overall_metrics': overall_avg,
            'per_type_metrics': {
                dtype: metrics_per_type[dtype].get_averages()
                for dtype in damage_types
            },
            'routing_accuracy': routing_accuracy,
            'routing_confusion_matrix': routing_confusion.tolist(),
            'total_samples': total_samples
        }
        
        results_path = Path(output_dir) / 'evaluation_results.json'
        with open(results_path, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"\nResults saved to {results_path}")
    
    return overall_avg, routing_accuracy


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test dataloader
    print("Creating test dataloader...")
    _, _, test_loader = create_mixed_dataloaders(
        data_dir=config['data']['root_dir'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        image_size=config['data']['image_size'],
        train_split=config['data']['train_split'],
        val_split=config['data']['val_split']
    )
    
    # Load models
    print("Loading models...")
    checkpoint_dir = Path(config['logging']['checkpoint_dir'])
    
    # Classifier
    classifier = DamageClassifier(num_classes=3)
    classifier = load_checkpoint(
        classifier,
        checkpoint_dir / 'damage_classifier_best.pth',
        device
    )
    classifier = classifier.to(device)
    
    # Router
    routing_mode = config['inference'].get('routing_mode', 'rule_based')
    router = MoERouter(
        feature_dim=512,
        num_experts=3,
        mode=routing_mode
    )
    router = router.to(device)
    
    # Experts
    experts = {}
    for damage_type in ['deblur', 'denoise', 'scratch']:
        expert = RGBDUNet(n_channels=4, n_classes=3)
        
        # Map damage type names
        checkpoint_name = damage_type
        if damage_type == 'deblur':
            checkpoint_name = 'blur'
        elif damage_type == 'denoise':
            checkpoint_name = 'noise'
        
        expert = load_checkpoint(
            expert,
            checkpoint_dir / f'{checkpoint_name}_expert_best.pth',
            device
        )
        experts[damage_type] = expert.to(device)
    
    # Create MoE system
    print("Creating MoE system...")
    moe_system = DamageAwareMoE(
        classifier=classifier,
        router=router,
        experts=experts,
        routing_mode='top1',
        expert_names=['deblur', 'denoise', 'scratch']
    )
    moe_system = moe_system.to(device)
    
    # Create output directory
    output_dir = Path(config['logging']['log_dir']) / 'evaluation'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Evaluate
    evaluate_moe(moe_system, test_loader, device, output_dir=output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate MoE System')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    
    args = parser.parse_args()
    main(args)

