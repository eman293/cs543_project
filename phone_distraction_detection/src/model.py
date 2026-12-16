"""ResNet backbone with a new classification head, plus freeze/unfreeze helpers."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet101": (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V2),
}


def build_model(arch: str = "resnet50", num_outputs: int = 10,
                dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    ctor, weights = ARCHS[arch]
    m = ctor(weights=weights if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_outputs))
    return m


def head_params(m):
    return list(m.fc.parameters())


def backbone_params(m):
    head = {id(p) for p in m.fc.parameters()}
    return [p for p in m.parameters() if id(p) not in head]


def set_trainable(m: nn.Module, stage: str, unfreeze: str = "layer34"):
    """stage 'head': only the fc head trains.
    stage 'finetune': head + layer3/layer4 ('layer34'), or everything ('all')."""
    for p in m.parameters():
        p.requires_grad = False
    for p in m.fc.parameters():
        p.requires_grad = True
    if stage == "finetune":
        blocks = [m] if unfreeze == "all" else [m.layer3, m.layer4]
        for b in blocks:
            for p in b.parameters():
                p.requires_grad = True


def freeze_bn_stats(m: nn.Module):
    """Keeps BatchNorm running stats fixed in frozen parts of the network. Call
    after model.train(), otherwise frozen layers still update their BN statistics."""
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
