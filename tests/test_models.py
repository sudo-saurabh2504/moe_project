"""
Test model architectures
"""

import torch
import pytest

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from models.rgbd_unet import RGBDUNet
from models.damage_classifier import DamageClassifier
from models.router import MoERouter
from models.moe_system import DamageAwareMoE
from models.depth_fusion import DepthAwareFusion, SimpleRGBDFusion


class TestModels:
    """Test all model architectures"""
    
    def test_rgbd_unet(self):
        """Test RGBD-UNet forward pass"""
        model = RGBDUNet(n_channels=4, n_classes=3)
        x = torch.randn(2, 4, 256, 256)
        output = model(x)
        
        assert output.shape == (2, 3, 256, 256), "Output shape mismatch"
        assert not torch.isnan(output).any(), "Output contains NaN"
    
    def test_damage_classifier(self):
        """Test damage classifier"""
        model = DamageClassifier(num_classes=3, pretrained=False)
        x = torch.randn(2, 4, 256, 256)
        
        # Test forward
        logits = model(x)
        assert logits.shape == (2, 3), "Logits shape mismatch"
        
        # Test with features
        logits, features = model(x, return_features=True)
        assert features.shape == (2, 512), "Features shape mismatch"
        
        # Test predict
        predictions = model.predict(x)
        assert predictions.shape == (2,), "Predictions shape mismatch"
    
    def test_router(self):
        """Test MoE router"""
        # Rule-based router
        router = MoERouter(feature_dim=512, num_experts=3, mode='rule_based')
        damage_logits = torch.randn(4, 3)
        
        weights, decisions = router(damage_logits)
        assert weights.shape == (4, 3), "Routing weights shape mismatch"
        assert decisions.shape == (4,), "Routing decisions shape mismatch"
        
        # Test top-k routing
        top_experts, top_weights = router.route_top_k(weights, k=2)
        assert top_experts.shape == (4, 2), "Top-k experts shape mismatch"
        assert top_weights.shape == (4, 2), "Top-k weights shape mismatch"
    
    def test_depth_fusion(self):
        """Test depth fusion modules"""
        x = torch.randn(2, 4, 256, 256)
        
        # DepthAwareFusion
        fusion1 = DepthAwareFusion()
        out1 = fusion1(x)
        assert out1.shape == (2, 64, 256, 256), "DepthAwareFusion output shape mismatch"
        
        # SimpleRGBDFusion
        fusion2 = SimpleRGBDFusion()
        out2 = fusion2(x)
        assert out2.shape == (2, 64, 256, 256), "SimpleRGBDFusion output shape mismatch"
    
    def test_moe_system(self):
        """Test complete MoE system"""
        classifier = DamageClassifier(num_classes=3, pretrained=False)
        router = MoERouter(feature_dim=512, num_experts=3, mode='rule_based')
        experts = {
            'deblur': RGBDUNet(n_channels=4, n_classes=3),
            'denoise': RGBDUNet(n_channels=4, n_classes=3),
            'scratch': RGBDUNet(n_channels=4, n_classes=3)
        }
        
        moe_system = DamageAwareMoE(
            classifier=classifier,
            router=router,
            experts=experts,
            routing_mode='top1'
        )
        
        x = torch.randn(4, 4, 256, 256)
        
        # Test simple forward
        output = moe_system(x)
        assert output.shape == (4, 3, 256, 256), "MoE output shape mismatch"
        
        # Test forward with details
        results = moe_system(x, return_details=True)
        assert 'restored' in results, "Missing 'restored' in results"
        assert 'damage_pred' in results, "Missing 'damage_pred' in results"
        assert 'routing_decision' in results, "Missing 'routing_decision' in results"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

