import torch
import torch.nn as nn
import timm

class ConvNeXtCTC(nn.Module):
    def __init__(self, num_classes, backbone_name="convnext_nano", pretrained=True):
        super(ConvNeXtCTC, self).__init__()
        
        # 1. Load ConvNeXt backbone from timm
        # num_classes=0 and global_pool="" preserves the spatial feature maps (H, W, Channels)
        self.backbone = timm.create_model(
            backbone_name, 
            pretrained=pretrained, 
            num_classes=0, 
            global_pool=""
        )
        
        # Get the feature dimension of the chosen backbone (e.g., 640 for convnext_nano)
        self.num_features = self.backbone.num_features
        
        # 2. Sequence Adapter & CTC Head
        # We pool along the height dimension and treat width as the time sequence dimension.
        self.fc = nn.Linear(self.num_features, num_classes)

    def forward(self, x):
        # Input shape: (Batch, Channels, Height, Width) e.g., (B, 3, 64, 256)
        features = self.backbone(x) 
        # ConvNeXt output shape: (Batch, Channels, Height_out, Width_out)
        
        # Average pool across the height dimension to collapse it to 1
        # Shape becomes: (Batch, Channels, 1, Width_out)
        features = features.mean(dim=2)
        
        # Permute to match PyTorch CTC Loss expectation: (Time/Width, Batch, Channels)
        # Here, "Time" is the horizontal sequence of the license plate from left to right.
        features = features.permute(2, 0, 1)
        
        # Project to vocabulary classes (+1 for CTC blank)
        # Shape: (Time, Batch, num_classes)
        logits = self.fc(features)
        
        return logits

if __name__ == "__main__":
    # Simulate a batch of 4 images: 3 channels, 64px height, 256px width
    dummy_input = torch.randn(4, 3, 64, 256)
    
    # 38 classes (e.g., 37 characters + 1 blank token)
    model = ConvNeXtCTC(num_classes=38, backbone_name="convnext_nano", pretrained=False)
    
    output = model(dummy_input)
    print(f"Output Logits Shape: {output.shape} (Time, Batch, Vocab_Size)")