"""Segmentation model definitions."""
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        channels = in_channels
        for feature in features:
            self.encoders.append(DoubleConv(channels, feature))
            self.pools.append(nn.MaxPool2d(2))
            channels = feature
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        channels = features[-1] * 2
        for feature in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(channels, feature, 2, 2))
            self.decoders.append(DoubleConv(feature * 2, feature))
            channels = feature
        self.head = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for encoder, pool in zip(self.encoders, self.pools):
            x = encoder(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([skip, x], dim=1))
        return self.head(x)


def build_model(name="unet"):
    name = name.lower()
    if name == "unet":
        return UNet()
    if name in {"deeplabv3", "deeplabv3_resnet50"}:
        try:
            from torchvision.models.segmentation import deeplabv3_resnet50
            from torchvision.models import ResNet50_Weights
        except Exception as exc:
            raise RuntimeError("DeepLabV3 requires a compatible torchvision installation") from exc
        model = deeplabv3_resnet50(
            weights=None, weights_backbone=None, num_classes=1
        )
        return _DeepLabLogits(model)
    raise ValueError(f"Unknown model '{name}'. Choose 'unet' or 'deeplabv3'.")


class _DeepLabLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["out"]
