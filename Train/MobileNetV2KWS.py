import torch
import torch.nn as nn
from torchvision import models

class MobileNetV2KWS(nn.Module):
    def __init__(self, num_classes=7, pretrained=True, freeze_features=False):
        super().__init__()

        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights)

        original_first_layer = self.backbone.features[0][0]

        new_first_layer = nn.Conv2d(
            in_channels=1,
            out_channels=original_first_layer.out_channels,
            kernel_size=original_first_layer.kernel_size,
            stride=original_first_layer.stride,
            padding=original_first_layer.padding,
            bias=False
        )

        if pretrained:
            with torch.no_grad():
                new_first_layer.weight[:] = original_first_layer.weight.sum(dim=1, keepdim=True)

        self.backbone.features[0][0] = new_first_layer

        if freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)