"""
Damage-Aware MoE System
Orchestrates the complete pipeline: classifier -> router -> experts
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional


class DamageAwareMoE(nn.Module):
    """
    Complete MoE system for damage-aware image restoration
    Pipeline: damaged_rgbd -> classifier -> router -> selected_expert -> restored_rgb
    """
    
    def __init__(
        self,
        classifier: nn.Module,
        router: nn.Module,
        experts: Dict[str, nn.Module],
        routing_mode: str = 'top1',
        expert_names: Optional[list] = None
    ):
        """
        Args:
            classifier: Damage classifier model
            router: MoE router model
            experts: Dictionary of expert models {'deblur': model, 'denoise': model, 'scratch': model}
            routing_mode: 'top1' (select single expert) or 'weighted' (weighted combination)
            expert_names: List of expert names in order ['deblur', 'denoise', 'scratch']
        """
        super(DamageAwareMoE, self).__init__()
        
        self.classifier = classifier
        self.router = router
        self.experts = nn.ModuleDict(experts)
        self.routing_mode = routing_mode
        
        if expert_names is None:
            self.expert_names = ['deblur', 'denoise', 'scratch']
        else:
            self.expert_names = expert_names
        
        # Map damage class to expert name
        self.class_to_expert = {i: name for i, name in enumerate(self.expert_names)}
    
    def forward(self, rgbd_input, return_details=False):
        """
        Forward pass through complete MoE pipeline
        
        Args:
            rgbd_input: Input RGBD tensor [B, 4, H, W]
            return_details: If True, return additional information
            
        Returns:
            If return_details=False: restored_rgb [B, 3, H, W]
            If return_details=True: dict with restored_rgb, damage_pred, routing_weights, etc.
        """
        batch_size = rgbd_input.shape[0]
        device = rgbd_input.device
        
        # Step 1: Classify damage type
        damage_logits, features = self.classifier(rgbd_input, return_features=True)
        damage_pred = torch.argmax(damage_logits, dim=1)
        
        # Step 2: Route to experts
        routing_weights, routing_decision = self.router(damage_logits, features)
        
        # Step 3: Apply experts
        if self.routing_mode == 'top1':
            # Top-1 routing: send each input to single expert
            restored_rgb = self._apply_top1_routing(
                rgbd_input, routing_decision
            )
        elif self.routing_mode == 'weighted':
            # Weighted routing: combine outputs from all experts
            restored_rgb = self._apply_weighted_routing(
                rgbd_input, routing_weights
            )
        else:
            raise ValueError(f"Unknown routing mode: {self.routing_mode}")
        
        if return_details:
            return {
                'restored': restored_rgb,
                'damage_pred': damage_pred,
                'damage_logits': damage_logits,
                'routing_weights': routing_weights,
                'routing_decision': routing_decision,
                'features': features
            }
        else:
            return restored_rgb
    
    def _apply_top1_routing(self, rgbd_input, routing_decision):
        """
        Apply top-1 routing: send each input to single expert
        """
        batch_size = rgbd_input.shape[0]
        device = rgbd_input.device
        
        # Initialize output
        restored_rgb = torch.zeros(
            batch_size, 3, rgbd_input.shape[2], rgbd_input.shape[3],
            device=device
        )
        
        # Group inputs by expert
        for expert_idx, expert_name in enumerate(self.expert_names):
            # Find inputs routed to this expert
            mask = (routing_decision == expert_idx)
            
            if mask.any():
                # Select inputs for this expert
                expert_inputs = rgbd_input[mask]
                
                # Apply expert
                expert_outputs = self.experts[expert_name](expert_inputs)
                
                # Store results
                restored_rgb[mask] = expert_outputs
        
        return restored_rgb
    
    def _apply_weighted_routing(self, rgbd_input, routing_weights):
        """
        Apply weighted routing: combine outputs from all experts
        """
        batch_size = rgbd_input.shape[0]
        device = rgbd_input.device
        
        # Initialize output
        restored_rgb = torch.zeros(
            batch_size, 3, rgbd_input.shape[2], rgbd_input.shape[3],
            device=device
        )
        
        # Apply each expert and weight outputs
        for expert_idx, expert_name in enumerate(self.expert_names):
            expert_output = self.experts[expert_name](rgbd_input)
            
            # Weight by routing weights
            weight = routing_weights[:, expert_idx].view(-1, 1, 1, 1)
            restored_rgb += weight * expert_output
        
        return restored_rgb
    
    def predict_damage_type(self, rgbd_input):
        """
        Predict damage type for input
        Returns: damage class indices and confidence
        """
        with torch.no_grad():
            damage_logits = self.classifier(rgbd_input)
            damage_probs = torch.softmax(damage_logits, dim=1)
            damage_pred = torch.argmax(damage_probs, dim=1)
        
        return damage_pred, damage_probs
    
    def restore_with_specific_expert(self, rgbd_input, expert_name):
        """
        Force restoration using specific expert (for debugging/comparison)
        """
        if expert_name not in self.experts:
            raise ValueError(f"Unknown expert: {expert_name}")
        
        with torch.no_grad():
            restored = self.experts[expert_name](rgbd_input)
        
        return restored
    
    def get_expert_outputs(self, rgbd_input):
        """
        Get outputs from all experts (for comparison/visualization)
        """
        outputs = {}
        with torch.no_grad():
            for expert_name, expert in self.experts.items():
                outputs[expert_name] = expert(rgbd_input)
        
        return outputs


class ParallelMoE(nn.Module):
    """
    Optimized MoE that processes batches by grouping inputs by expert
    More efficient for inference
    """
    
    def __init__(
        self,
        classifier: nn.Module,
        router: nn.Module,
        experts: Dict[str, nn.Module],
        expert_names: Optional[list] = None
    ):
        super(ParallelMoE, self).__init__()
        
        self.classifier = classifier
        self.router = router
        self.experts = nn.ModuleDict(experts)
        
        if expert_names is None:
            self.expert_names = ['deblur', 'denoise', 'scratch']
        else:
            self.expert_names = expert_names
    
    def forward(self, rgbd_input):
        """
        Forward pass with batched expert inference
        """
        batch_size = rgbd_input.shape[0]
        device = rgbd_input.device
        
        # Classify
        damage_logits, features = self.classifier(rgbd_input, return_features=True)
        
        # Route
        _, routing_decision = self.router(damage_logits, features)
        
        # Initialize output
        restored_rgb = torch.zeros(
            batch_size, 3, rgbd_input.shape[2], rgbd_input.shape[3],
            device=device
        )
        
        # Batch process each expert
        for expert_idx, expert_name in enumerate(self.expert_names):
            mask = (routing_decision == expert_idx)
            
            if mask.any():
                # Process all inputs for this expert in one batch
                expert_inputs = rgbd_input[mask]
                expert_outputs = self.experts[expert_name](expert_inputs)
                restored_rgb[mask] = expert_outputs
        
        return restored_rgb


if __name__ == "__main__":
    from damage_classifier import DamageClassifier
    from router import MoERouter
    from rgbd_unet import RGBDUNet
    
    # Create components
    classifier = DamageClassifier(num_classes=3)
    router = MoERouter(feature_dim=512, num_experts=3, mode='rule_based')
    
    experts = {
        'deblur': RGBDUNet(n_channels=4, n_classes=3),
        'denoise': RGBDUNet(n_channels=4, n_classes=3),
        'scratch': RGBDUNet(n_channels=4, n_classes=3)
    }
    
    # Create MoE system
    moe_system = DamageAwareMoE(
        classifier=classifier,
        router=router,
        experts=experts,
        routing_mode='top1'
    )
    
    # Test forward pass
    x = torch.randn(4, 4, 256, 256)
    
    # Simple forward
    output = moe_system(x)
    print(f"Output shape: {output.shape}")
    
    # Forward with details
    details = moe_system(x, return_details=True)
    print(f"Damage predictions: {details['damage_pred']}")
    print(f"Routing decisions: {details['routing_decision']}")
    print(f"Routing weights:\n{details['routing_weights']}")
    
    # Test specific expert
    deblur_output = moe_system.restore_with_specific_expert(x, 'deblur')
    print(f"Deblur expert output shape: {deblur_output.shape}")
    
    # Get all expert outputs
    all_outputs = moe_system.get_expert_outputs(x)
    print(f"All experts outputs: {list(all_outputs.keys())}")
    
    total_params = sum(p.numel() for p in moe_system.parameters()) / 1e6
    print(f"Total MoE system parameters: {total_params:.2f}M")

