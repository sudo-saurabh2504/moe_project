"""
Damage Classifier: ResNet18-based classifier modified for RGBD input
Classifies damage into 3 types: blur, noise, scratch
"""

import torch
import torch.nn as nn
import torchvision.models as models


class DamageClassifier(nn.Module):
    """
    ResNet18-based classifier modified to accept RGBD input
    Outputs: damage class (0=blur, 1=noise, 2=scratch) and features for router
    """
    
    def __init__(self, num_classes=3, pretrained=True):
        super(DamageClassifier, self).__init__()
        
        # Load pretrained ResNet18
        resnet = models.resnet18(pretrained=pretrained)
        
        # Modify first conv layer to accept 4 channels (RGBD)
        original_conv1 = resnet.conv1
        self.conv1 = nn.Conv2d(
            4,  # RGBD input
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )
        
        # Initialize new conv1 weights
        with torch.no_grad():
            # Copy RGB weights
            self.conv1.weight[:, :3, :, :] = original_conv1.weight
            # Initialize depth channel with average of RGB weights
            self.conv1.weight[:, 3:4, :, :] = original_conv1.weight.mean(dim=1, keepdim=True)
        
        # Copy rest of ResNet18 layers
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        # Feature dimension from ResNet18 is 512
        self.feature_dim = 512
        
        # Classification head
        self.fc = nn.Linear(512, num_classes)
        
        # Optional: Auxiliary depth prediction head (helps utilize depth features)
        self.depth_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
    def forward(self, x, return_features=False):
        """
        Args:
            x: Input tensor of shape [B, 4, H, W] (RGBD)
            return_features: If True, return both logits and features
        Returns:
            If return_features=False: logits [B, num_classes]
            If return_features=True: (logits, features) where features is [B, 512]
        """
        # Forward through ResNet backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        features = torch.flatten(x, 1)  # [B, 512]
        
        # Classification logits
        logits = self.fc(features)
        
        if return_features:
            return logits, features
        else:
            return logits
    
    def predict(self, x):
        """
        Predict damage class
        Returns: predicted class indices [B]
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)
    
    def predict_with_confidence(self, x):
        """
        Predict damage class with confidence scores
        Returns: (predicted_class, confidence_scores)
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1)
        return predicted_class, probs


class DamageClassifierWithDepthHead(DamageClassifier):
    """
    Extended classifier that also predicts depth quality
    Useful for training with auxiliary depth prediction task
    """
    
    def forward(self, x, predict_depth=False):
        """
        Args:
            x: Input tensor of shape [B, 4, H, W] (RGBD)
            predict_depth: If True, also return depth prediction
        """
        # Forward through ResNet backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        features = torch.flatten(x, 1)
        
        # Classification
        logits = self.fc(features)
        
        if predict_depth:
            depth_pred = self.depth_head(features)
            return logits, depth_pred
        else:
            return logits


if __name__ == "__main__":
    # Test the classifier
    model = DamageClassifier(num_classes=3)
    x = torch.randn(2, 4, 256, 256)
    
    # Test normal forward
    logits = model(x)
    print(f"Logits shape: {logits.shape}")
    
    # Test with features
    logits, features = model(x, return_features=True)
    print(f"Features shape: {features.shape}")
    
    # Test prediction
    predicted = model.predict(x)
    print(f"Predicted classes: {predicted}")
    
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

