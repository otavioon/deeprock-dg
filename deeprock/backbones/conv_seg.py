"""Pretrained CNN segmentation models (encoder + decoder) as DeepRock backbones.

The backbone is the whole segmentation network without its last classifier
layer, so the pretrained decoder is kept and the DeepRock prediction head
(e.g. ``linear``: a 1x1 convolution + bilinear upsampling) replaces the
classifier:

- ``upernet-convnext-{large,base,small,tiny}``: Hugging Face
  ``openmmlab/upernet-convnext-<size>`` (UPerNet on ConvNeXt, ADE20k).
  Features: the decode head's FPN bottleneck, 512 channels at 1/4 of the input.
  The input must be a multiple of 32 (``model_resolution=32``).
- ``deeplabv3-resnet{101,50}``: torchvision DeepLabV3 (COCO with VOC labels,
  ``weights="DEFAULT"``). Features: the DeepLabHead (ASPP + 3x3 conv) output
  before its last 1x1 convolution, 256 channels at 1/8 of the input. The
  auxiliary classifier is dropped.

``CONV_SEG_MODELS`` lists them. ``ConvSegBackbone`` only takes serializable
arguments, so it can be described in config.yaml.
"""

from typing import Dict, Any

import torch
import torch.nn.functional as F
from torch import nn

CONV_SEG_MODELS: Dict[str, Dict[str, Any]] = {
    "upernet-convnext-large": {"family": "upernet", "hub": "openmmlab/upernet-convnext-large", "stride": 32},
    "upernet-convnext-base": {"family": "upernet", "hub": "openmmlab/upernet-convnext-base", "stride": 32},
    "upernet-convnext-small": {"family": "upernet", "hub": "openmmlab/upernet-convnext-small", "stride": 32},
    "upernet-convnext-tiny": {"family": "upernet", "hub": "openmmlab/upernet-convnext-tiny", "stride": 32},
    "deeplabv3-resnet101": {"family": "deeplabv3", "fn": "deeplabv3_resnet101", "stride": 16},
    "deeplabv3-resnet50": {"family": "deeplabv3", "fn": "deeplabv3_resnet50", "stride": 16},
}


class SafeBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d that uses its running statistics when a training batch has
    a single value per channel (e.g. the 1x1 image-pooling branch of ASPP / the
    pyramid pooling module with batch size 1), where batch statistics are
    undefined. Otherwise identical to BatchNorm2d."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] * x.shape[2] * x.shape[3] == 1 and self.track_running_stats:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                                training=False, eps=self.eps)
        return super().forward(x)


def _safe_batchnorm(model: nn.Module) -> nn.Module:
    """Turn every BatchNorm2d of `model` into a SafeBatchNorm2d (same state)."""
    for module in model.modules():
        if type(module) is nn.BatchNorm2d:
            module.__class__ = SafeBatchNorm2d
    return model


def _build_upernet(hub: str, random_init: bool) -> nn.Module:
    from transformers import UperNetConfig, UperNetForSemanticSegmentation

    if random_init:
        model = UperNetForSemanticSegmentation(UperNetConfig.from_pretrained(hub))
    else:
        model = UperNetForSemanticSegmentation.from_pretrained(hub)
    model.decode_head.classifier = nn.Identity()  # FPN bottleneck features
    model.auxiliary_head = None
    model.config.use_auxiliary_head = False
    return model


def _build_deeplabv3(fn: str, random_init: bool) -> nn.Module:
    import torchvision.models.segmentation as seg

    if random_init:
        model = getattr(seg, fn)(weights=None, weights_backbone=None, aux_loss=False)
    else:
        model = getattr(seg, fn)(weights="DEFAULT")
    model.aux_classifier = None
    # ASPP + 3x3 conv + BN + ReLU (DeepLabHead without its last 1x1 conv)
    model.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
    return model


class ConvSegBackbone(nn.Module):
    """A pretrained CNN segmentation model without its classifier
    (see module docstring). ``forward(x)`` returns the decoder features
    (B, embed_dim, H / s, W / s).

    Parameters
    ----------
    model : str
        Key of CONV_SEG_MODELS.
    random_init : bool
        Same architecture, randomly initialized (no weights downloaded).
    """

    def __init__(self, model: str = "upernet-convnext-base", random_init: bool = False):
        super().__init__()
        if model not in CONV_SEG_MODELS:
            raise ValueError(f"Unknown model {model!r}. Available: {sorted(CONV_SEG_MODELS)}")
        cfg = CONV_SEG_MODELS[model]
        self.name = model
        self.family = cfg["family"]
        self.stride = cfg["stride"]
        if self.family == "upernet":
            self.model = _build_upernet(cfg["hub"], random_init)
            self.embed_dim = int(self.model.config.hidden_size)
        else:
            self.model = _build_deeplabv3(cfg["fn"], random_init)
            self.embed_dim = int(self.model.classifier[-3].out_channels)
        _safe_batchnorm(self.model)
        self.num_channels = 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.family == "upernet":
            features = self.model.backbone.forward_with_filtered_kwargs(x).feature_maps
            return self.model.decode_head(features)
        return self.model.classifier(self.model.backbone(x)["out"])
