"""Model definitions shared by the training notebook and the Streamlit app.

All classifiers output ONE logit. Class index 0 = bird, 1 = drone,
so sigmoid(logit) is the probability of "drone".
"""
import torch.nn as nn
from torchvision import models as tvm

CLASS_NAMES = ["bird", "drone"]  # matches ImageFolder's alphabetical order
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MODEL_NAMES = ["custom_cnn", "resnet50", "mobilenet_v2", "efficientnet_b0"]


class ConvBlock(nn.Module):
    """Two 3x3 convs, each followed by BatchNorm + ReLU, then max-pool."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """Small CNN trained from scratch: 4 conv blocks -> GAP -> dense head."""

    def __init__(self, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name, pretrained=True, dropout=0.3):
    """Return a model that outputs a single logit.

    pretrained=True loads ImageNet weights (training).
    pretrained=False builds the bare architecture (loading our own checkpoint).
    """
    if name == "custom_cnn":
        return CustomCNN()

    if name == "resnet50":
        w = tvm.ResNet50_Weights.DEFAULT if pretrained else None
        m = tvm.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    elif name == "mobilenet_v2":
        w = tvm.MobileNet_V2_Weights.DEFAULT if pretrained else None
        m = tvm.mobilenet_v2(weights=w)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.last_channel, 1))
    elif name == "efficientnet_b0":
        w = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = tvm.efficientnet_b0(weights=w)
        m.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, 1)
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return m


def get_head(model, name):
    """The new classification layer(s) that stay trainable while the backbone is frozen."""
    return model.fc if name == "resnet50" else model.classifier


def set_backbone_trainable(model, name, trainable):
    """Freeze or unfreeze everything except the classification head."""
    head_params = {id(p) for p in get_head(model, name).parameters()}
    for p in model.parameters():
        if id(p) not in head_params:
            p.requires_grad = trainable
