"""
Evaluation metrics for image restoration
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Union
import lpips
from pytorch_msssim import ssim as pytorch_ssim


def compute_psnr(
    pred: Union[torch.Tensor, np.ndarray],
    target: Union[torch.Tensor, np.ndarray],
    max_val: float = 1.0
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR)
    
    Args:
        pred: Predicted image
        target: Target image
        max_val: Maximum pixel value (1.0 for normalized images)
        
    Returns:
        psnr: PSNR value in dB
    """
    # Convert to torch tensors
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred)
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target)
    
    # Compute MSE
    mse = F.mse_loss(pred, target)
    
    if mse == 0:
        return float('inf')
    
    # Compute PSNR
    psnr = 20 * torch.log10(torch.tensor(max_val) / torch.sqrt(mse))
    
    return psnr.item()


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0
) -> float:
    """
    Compute Structural Similarity Index (SSIM)
    
    Args:
        pred: Predicted image [B, C, H, W]
        target: Target image [B, C, H, W]
        data_range: Range of pixel values
        
    Returns:
        ssim: SSIM value (0 to 1)
    """
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    
    ssim_val = pytorch_ssim(pred, target, data_range=data_range, size_average=True)
    
    return ssim_val.item()


def compute_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    net: str = 'alex',
    device: str = 'cuda'
) -> float:
    """
    Compute Learned Perceptual Image Patch Similarity (LPIPS)
    
    Args:
        pred: Predicted image [B, C, H, W] or [C, H, W]
        target: Target image [B, C, H, W] or [C, H, W]
        net: Network to use ('alex', 'vgg', 'squeeze')
        device: Device to run on
        
    Returns:
        lpips_val: LPIPS distance (lower is better)
    """
    # Initialize LPIPS model
    lpips_model = lpips.LPIPS(net=net).to(device)
    
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
    if target.ndim == 3:
        target = target.unsqueeze(0)
    
    pred = pred.to(device)
    target = target.to(device)
    
    # Compute LPIPS
    with torch.no_grad():
        lpips_val = lpips_model(pred, target)
    
    return lpips_val.mean().item()


def compute_all_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    device: str = 'cuda'
) -> dict:
    """
    Compute all metrics (PSNR, SSIM, LPIPS)
    
    Args:
        pred: Predicted image [B, C, H, W]
        target: Target image [B, C, H, W]
        device: Device to run on
        
    Returns:
        metrics: Dictionary with all metrics
    """
    metrics = {}
    
    # Move to CPU for PSNR computation
    pred_cpu = pred.cpu()
    target_cpu = target.cpu()
    
    # Compute PSNR for each image in batch
    batch_size = pred.shape[0]
    psnr_values = []
    ssim_values = []
    
    for i in range(batch_size):
        psnr = compute_psnr(pred_cpu[i], target_cpu[i])
        psnr_values.append(psnr)
        
        ssim_val = compute_ssim(pred_cpu[i], target_cpu[i])
        ssim_values.append(ssim_val)
    
    metrics['psnr'] = np.mean(psnr_values)
    metrics['ssim'] = np.mean(ssim_values)
    
    # Compute LPIPS
    try:
        lpips_val = compute_lpips(pred, target, device=device)
        metrics['lpips'] = lpips_val
    except:
        metrics['lpips'] = None
    
    return metrics


class AverageMeter:
    """
    Computes and stores the average and current value
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """
    Tracks multiple metrics during training/evaluation
    """
    
    def __init__(self, metric_names: list):
        self.metric_names = metric_names
        self.meters = {name: AverageMeter() for name in metric_names}
    
    def update(self, metrics_dict: dict, n: int = 1):
        """Update metrics with new values"""
        for name, value in metrics_dict.items():
            if name in self.meters:
                self.meters[name].update(value, n)
    
    def get_averages(self) -> dict:
        """Get average values for all metrics"""
        return {name: meter.avg for name, meter in self.meters.items()}
    
    def reset(self):
        """Reset all meters"""
        for meter in self.meters.values():
            meter.reset()
    
    def __str__(self):
        """String representation of metrics"""
        avg_metrics = self.get_averages()
        return " | ".join([f"{name}: {val:.4f}" for name, val in avg_metrics.items()])


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create test tensors
    pred = torch.rand(2, 3, 256, 256)
    target = torch.rand(2, 3, 256, 256)
    
    # Test PSNR
    psnr = compute_psnr(pred, target)
    print(f"PSNR: {psnr:.2f} dB")
    
    # Test SSIM
    ssim = compute_ssim(pred, target)
    print(f"SSIM: {ssim:.4f}")
    
    # Test LPIPS
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        lpips_val = compute_lpips(pred, target, device=device)
        print(f"LPIPS: {lpips_val:.4f}")
    
    # Test all metrics
    metrics = compute_all_metrics(pred, target, device=device)
    print(f"All metrics: {metrics}")
    
    # Test metrics tracker
    tracker = MetricsTracker(['psnr', 'ssim', 'loss'])
    tracker.update({'psnr': 30.5, 'ssim': 0.95, 'loss': 0.05})
    tracker.update({'psnr': 31.2, 'ssim': 0.96, 'loss': 0.04})
    print(f"Tracker: {tracker}")
    print(f"Averages: {tracker.get_averages()}")

