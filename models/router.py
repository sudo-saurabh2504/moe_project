"""
Mixture of Experts Router
Routes inputs to appropriate expert based on damage classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoERouter(nn.Module):
    """
    Router for Mixture of Experts system
    Supports both rule-based and learnable routing
    """
    
    def __init__(self, feature_dim=512, num_experts=3, mode='rule_based'):
        """
        Args:
            feature_dim: Dimension of input features from classifier
            num_experts: Number of experts (3 for blur/noise/scratch)
            mode: 'rule_based' or 'learnable'
        """
        super(MoERouter, self).__init__()
        
        self.num_experts = num_experts
        self.mode = mode
        
        if mode == 'learnable':
            # 2-layer MLP for learnable routing
            self.router_mlp = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_experts)
            )
        
    def forward(self, damage_logits, features=None, temperature=1.0):
        """
        Args:
            damage_logits: Classification logits [B, num_experts]
            features: Feature vector from classifier [B, feature_dim] (for learnable mode)
            temperature: Temperature for softmax (higher = more uniform)
        Returns:
            routing_weights: Softmax weights over experts [B, num_experts]
            routing_decision: Hard decision (argmax) [B]
        """
        if self.mode == 'rule_based':
            # Simple rule-based routing: use damage classification directly
            routing_weights = F.softmax(damage_logits / temperature, dim=1)
            routing_decision = torch.argmax(damage_logits, dim=1)
            
        elif self.mode == 'learnable':
            # Learnable routing based on features
            if features is None:
                raise ValueError("Features required for learnable routing mode")
            
            routing_logits = self.router_mlp(features)
            routing_weights = F.softmax(routing_logits / temperature, dim=1)
            routing_decision = torch.argmax(routing_logits, dim=1)
        
        else:
            raise ValueError(f"Unknown routing mode: {self.mode}")
        
        return routing_weights, routing_decision
    
    def route_top_k(self, routing_weights, k=1):
        """
        Select top-k experts for each input
        Args:
            routing_weights: [B, num_experts]
            k: Number of experts to select
        Returns:
            selected_experts: [B, k] indices of selected experts
            selected_weights: [B, k] corresponding weights (renormalized)
        """
        topk_weights, topk_indices = torch.topk(routing_weights, k, dim=1)
        
        # Renormalize weights to sum to 1
        topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
        
        return topk_indices, topk_weights
    
    def compute_load_balancing_loss(self, routing_weights):
        """
        Compute load balancing loss to encourage equal expert utilization
        Args:
            routing_weights: [B, num_experts]
        Returns:
            loss: Load balancing loss (scalar)
        """
        # Average routing weight per expert across batch
        avg_weights = routing_weights.mean(dim=0)  # [num_experts]
        
        # Ideal uniform distribution
        target = torch.ones_like(avg_weights) / self.num_experts
        
        # L2 loss
        loss = F.mse_loss(avg_weights, target)
        
        return loss
    
    def compute_routing_entropy(self, routing_weights):
        """
        Compute entropy of routing decisions
        High entropy = uncertain routing, Low entropy = confident routing
        """
        # Avoid log(0)
        routing_weights = routing_weights + 1e-10
        
        # Entropy: -sum(p * log(p))
        entropy = -(routing_weights * torch.log(routing_weights)).sum(dim=1)
        
        return entropy.mean()


class TopKRouter(nn.Module):
    """
    Advanced router that can select top-k experts and combine their outputs
    """
    
    def __init__(self, feature_dim=512, num_experts=3, k=2):
        super(TopKRouter, self).__init__()
        
        self.num_experts = num_experts
        self.k = k
        
        # Learnable router
        self.router = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_experts)
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, feature_dim]
        Returns:
            expert_indices: [B, k] top-k expert indices
            expert_weights: [B, k] corresponding weights
        """
        logits = self.router(features)
        weights = F.softmax(logits, dim=1)
        
        # Select top-k
        topk_weights, topk_indices = torch.topk(weights, self.k, dim=1)
        
        # Renormalize
        topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
        
        return topk_indices, topk_weights


if __name__ == "__main__":
    # Test rule-based router
    print("Testing Rule-Based Router:")
    router_rb = MoERouter(feature_dim=512, num_experts=3, mode='rule_based')
    damage_logits = torch.randn(4, 3)
    weights, decisions = router_rb(damage_logits)
    print(f"Routing weights shape: {weights.shape}")
    print(f"Routing decisions: {decisions}")
    print(f"Example weights: {weights[0]}")
    
    # Test learnable router
    print("\nTesting Learnable Router:")
    router_l = MoERouter(feature_dim=512, num_experts=3, mode='learnable')
    features = torch.randn(4, 512)
    weights, decisions = router_l(damage_logits, features)
    print(f"Routing weights shape: {weights.shape}")
    print(f"Routing decisions: {decisions}")
    
    # Test top-k routing
    print("\nTesting Top-K Routing:")
    top_experts, top_weights = router_rb.route_top_k(weights, k=2)
    print(f"Top experts: {top_experts}")
    print(f"Top weights: {top_weights}")
    
    # Test load balancing loss
    lb_loss = router_rb.compute_load_balancing_loss(weights)
    print(f"Load balancing loss: {lb_loss.item()}")
    
    # Test entropy
    entropy = router_rb.compute_routing_entropy(weights)
    print(f"Routing entropy: {entropy.item()}")

