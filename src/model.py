"""
3D CNN Model for Intracranial Hemorrhage Detection

Architecture:
- ResNet18 encoder for per-slice feature extraction
- 1D temporal convolution to aggregate features across slices
- Fully connected classifier for hemorrhage probability
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CNN3DModel(nn.Module):
    """
    3D CNN for hemorrhage detection from CT volumes.
    
    Processes 16 sequential CT slices per patient, extracts features using ResNet18,
    and aggregates temporal information via 1D convolution.
    
    Args:
        num_slices (int): Number of slices per volume (default: 16)
        dropout (float): Dropout probability for regularization (default: 0.5)
    """
    
    def __init__(self, num_slices=16, dropout=0.5):
        super(CNN3DModel, self).__init__()
        self.num_slices = num_slices
        
        # ResNet18 encoder (pretrained on ImageNet)
        resnet = models.resnet18(pretrained=True)
        # Remove the final classification layer
        self.slice_encoder = nn.Sequential(*list(resnet.children())[:-1])
        
        # Temporal convolution to aggregate slice features
        # Input: (batch, 512 features, 16 slices)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.AdaptiveAvgPool1d(1)  # Global average pooling
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Output: hemorrhage probability [0, 1]
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, num_slices, 3, 224, 224)
        
        Returns:
            torch.Tensor: Hemorrhage probability of shape (batch, 1)
        """
        batch_size = x.size(0)
        
        # Process each slice through ResNet18 encoder
        # Reshape: (batch * num_slices, 3, 224, 224)
        x = x.view(batch_size * self.num_slices, 3, 224, 224)
        
        # Extract features: (batch * num_slices, 512, 1, 1)
        features = self.slice_encoder(x)
        
        # Reshape back: (batch, num_slices, 512)
        features = features.view(batch_size, self.num_slices, 512)
        
        # Prepare for temporal conv: (batch, 512, num_slices)
        features = features.permute(0, 2, 1)
        
        # Aggregate temporal information: (batch, 128, 1)
        temporal_features = self.temporal_conv(features)
        
        # Flatten: (batch, 128)
        temporal_features = temporal_features.squeeze(-1)
        
        # Classify: (batch, 1)
        output = self.classifier(temporal_features)
        
        return output.squeeze(-1)  # (batch,)


if __name__ == "__main__":
    # Test model architecture
    model = CNN3DModel(num_slices=16, dropout=0.5)
    
    # Create dummy input: 4 patients, 16 slices each
    dummy_input = torch.randn(4, 16, 3, 224, 224)
    
    print("Model Architecture:")
    print(model)
    print(f"\nInput shape: {dummy_input.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    print(f"Output probabilities: {output}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
