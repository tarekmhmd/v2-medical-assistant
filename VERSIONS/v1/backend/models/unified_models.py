"""
Unified Models - Architecture Definitions
=====================================
Contains model architectures for Skin and Lab analyzers:
- UNetClassifier: U-Net for skin lesion segmentation + classification
- MLPSegmenter: MLP for lab feature importance + classification

These definitions are extracted from the Colab notebooks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional


class UNetClassifier(nn.Module):
    """U-Net for skin lesion segmentation + classification.
    
    Architecture:
    - Encoder: 5 encoding blocks with MaxPool
    - Bottleneck: 1 bottleneck block
    - Decoder: 4 decoding blocks with upconv
    - Segmentation head: 1x1 conv for mask
    - Classification head: Global pool + FC layers (8 classes)
    
    Input: RGB image (B, 3, 256, 256)
    Output: (segmentation_mask (B, 1, 256, 256), class_logits (B, 8))
    """
    
    def __init__(self, in_channels=3, out_channels=1, num_classes=8, init_features=32):
        super(UNetClassifier, self).__init__()
        self.num_classes = num_classes
        features = init_features
        
        # Encoder
        self.encoder1 = self._block(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder2 = self._block(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder3 = self._block(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder4 = self._block(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = self._block(features * 8, features * 16)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = self._block((features * 8) * 2, features * 8)
        
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block((features * 4) * 2, features * 4)
        
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block((features * 2) * 2, features * 2)
        
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = self._block(features * 2, features)
        
        # Segmentation head
        self.seg_head = nn.Conv2d(features, out_channels, kernel_size=1)
        
        # Classification head (mask-guided)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.mask_downsample = nn.AdaptiveAvgPool2d(16)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(features * 16, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # Encoder
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))
        
        # Decoder (run FIRST so we have the mask for classification)
        dec4 = self.decoder4(torch.cat((self.upconv4(bottleneck), enc4), dim=1))
        dec3 = self.decoder3(torch.cat((self.upconv3(dec4), enc3), dim=1))
        dec2 = self.decoder2(torch.cat((self.upconv2(dec3), enc2), dim=1))
        dec1 = self.decoder1(torch.cat((self.upconv1(dec2), enc1), dim=1))
        
        # Segmentation mask (raw logits)
        mask = self.seg_head(dec1)
        
        # Classification with mask-guided pooling
        mask_probs = torch.sigmoid(mask)
        mask_weights = self.mask_downsample(mask_probs)
        mask_weights = mask_weights + 0.1  # background floor so we don't zero-out
        mask_weights = mask_weights / mask_weights.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        weighted_bottleneck = bottleneck * mask_weights
        class_features = self.global_pool(weighted_bottleneck)
        class_logits = self.classifier(class_features)
        
        return mask, class_logits
    
    @staticmethod
    def _block(in_channels, features):
        return nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
        )


class MLPSegmenter(nn.Module):
    """MLP for lab feature importance + classification.
    
    Architecture:
    - Shared feature extractor: MLP with BatchNorm + Dropout
    - Classification head: Linear
    - Importance encoder: Generates 8x8 feature importance heatmap
    
    Input: Lab features (B, 8)
    Output: (importance_map (B, 1, 8, 8), class_logits (B, 2))
    """
    
    def __init__(self, input_dim=8, num_classes=2, hidden_sizes=[128, 64, 32], dropout=0.3):
        super(MLPSegmenter, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Shared feature extractor
        layers = []
        prev_size = input_dim
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        
        self.shared_features = nn.Sequential(*layers)
        
        # Classification head
        self.classifier = nn.Linear(prev_size, num_classes)
        
        # Importance encoder (generates 8x8 heatmap)
        self.importance_encoder = nn.Sequential(
            nn.Linear(prev_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.shared_features(x)
        class_logits = self.classifier(features)
        importance_map = self.importance_encoder(features).view(-1, 1, 8, 8)
        return importance_map, class_logits
    
    def get_class_names(self):
        return ['Normal', 'Abnormal']


def create_model(model_type: str, **kwargs) -> nn.Module:
    """Factory function to create models.
    
    Args:
        model_type: 'unet' or 'mlp' for Skin or Lab analyzer
        **kwargs: Model-specific arguments
    
    Returns:
        Initialized model
    """
    if model_type.lower() in ['unet', 'skin', 'segmentation']:
        return UNetClassifier(
            in_channels=kwargs.get('in_channels', 3),
            out_channels=kwargs.get('out_channels', 1),
            num_classes=kwargs.get('num_classes', 8),
            init_features=kwargs.get('init_features', 32)
        )
    elif model_type.lower() in ['mlp', 'lab', 'importance']:
        return MLPSegmenter(
            input_dim=kwargs.get('input_dim', 8),
            num_classes=kwargs.get('num_classes', 2),
            hidden_sizes=kwargs.get('hidden_sizes', [128, 64, 32]),
            dropout=kwargs.get('dropout', 0.3)
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def save_checkpoint(model: nn.Module, path: str, metadata: Optional[Dict[str, Any]] = None):
    """Save model checkpoint with metadata.
    
    Args:
        model: PyTorch model
        path: Output path
        metadata: Optional metadata dict
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'metadata': metadata or {}
    }
    torch.save(checkpoint, path)
    print(f"Saved checkpoint to: {path}")


def load_checkpoint(path: str, model: Optional[nn.Module] = None) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        path: Checkpoint path
        model: Optional model to load state into
    
    Returns:
        Checkpoint dict
    """
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint