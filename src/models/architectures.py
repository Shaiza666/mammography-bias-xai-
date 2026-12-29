"""Single-view and multi-view mammography classifiers with a shared backbone.

Models
------
* Model A: ``SingleViewModel`` on the CC view.
* Model B: ``SingleViewModel`` on the MLO view.
* Model C: ``MultiViewConcatModel`` - simple concatenation of CC and MLO features.
* Model D: ``MultiViewAttentionModel`` - learnable attention-based fusion of CC and MLO features;
  returns logits, fused penultimate features and normalised view attention weights.

Bias mitigation (Section 4) uses ``GradientReversalLayer`` and ``DensityAdversaryHead``.

Author: Shaiza Asghar
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

MODEL_VIEWS = {"A": "cc", "B": "mlo", "C": "both", "D": "both"}
MODEL_NAMES = {
    "A": "Single-view CC",
    "B": "Single-view MLO",
    "C": "Multi-view concat",
    "D": "Multi-view attention",
}


class Backbone(nn.Module):
    """Convolutional feature extractor (ResNet-50 or ConvNeXt-Tiny) returning a spatial feature map."""

    def __init__(self, name: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.name = name
        if name == "resnet50":
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            net = tvm.resnet50(weights=weights)
            self.features = nn.Sequential(*list(net.children())[:-2])
            self.out_dim = 2048
        elif name == "convnext_tiny":
            weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            net = tvm.convnext_tiny(weights=weights)
            self.features = net.features
            self.out_dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {name}")
        self.pool = nn.AdaptiveAvgPool2d(1)

    @property
    def cam_layer(self) -> nn.Module:
        """Last convolutional stage, used as the Grad-CAM target layer."""
        if self.name == "resnet50":
            return self.features[-1]
        return self.features[-1]

    def forward_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.forward_map(x)).flatten(1)


class SingleViewModel(nn.Module):
    """Models A (CC) and B (MLO)."""

    def __init__(self, view: str, backbone: str = "resnet50", pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        assert view in ("cc", "mlo")
        self.view = view
        self.backbone = Backbone(backbone, pretrained)
        d = self.backbone.out_dim
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, 1)
        self.feature_dim = d
        self.multiview = False

    def forward(self, cc: torch.Tensor, mlo: torch.Tensor, view_mask: Optional[torch.Tensor] = None) -> dict:
        x = cc if self.view == "cc" else mlo
        feats = self.backbone(x)
        logits = self.classifier(self.dropout(feats)).squeeze(1)
        return {"logits": logits, "features": feats, "attention": None}

    def cam_targets(self) -> dict:
        return {self.view: self.backbone.cam_layer}


class MultiViewConcatModel(nn.Module):
    """Model C: shared-weight backbone for both views, feature concatenation, fusion layer."""

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = Backbone(backbone, pretrained)
        d = self.backbone.out_dim
        self.fusion = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, 1)
        self.feature_dim = d
        self.multiview = True

    def forward(self, cc: torch.Tensor, mlo: torch.Tensor, view_mask: Optional[torch.Tensor] = None) -> dict:
        f_cc = self.backbone(cc)
        f_mlo = self.backbone(mlo)
        if view_mask is not None:
            f_cc = f_cc * view_mask[:, 0:1]
            f_mlo = f_mlo * view_mask[:, 1:2]
        fused = self.fusion(torch.cat([f_cc, f_mlo], dim=1))
        logits = self.classifier(self.dropout(fused)).squeeze(1)
        return {"logits": logits, "features": fused, "attention": None}

    def cam_targets(self) -> dict:
        return {"cc": self.backbone.cam_layer, "mlo": self.backbone.cam_layer}


class MultiViewAttentionModel(nn.Module):
    """Model D: learnable attention-based fusion.

    Attention weights alpha_v = softmax_v(w^T tanh(V f_v)) are computed per breast across the two
    views; the fused representation is alpha_cc * f_cc + alpha_mlo * f_mlo followed by a fusion
    layer. When a view is dropped (view_mask), its attention logit is set to -inf.
    """

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, dropout: float = 0.3,
                 attention_hidden: int = 128):
        super().__init__()
        self.backbone = Backbone(backbone, pretrained)
        d = self.backbone.out_dim
        self.att_proj = nn.Linear(d, attention_hidden)
        self.att_score = nn.Linear(attention_hidden, 1)
        self.fusion = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, 1)
        self.feature_dim = d
        self.multiview = True

    def _score(self, f: torch.Tensor) -> torch.Tensor:
        return self.att_score(torch.tanh(self.att_proj(f)))

    def forward(self, cc: torch.Tensor, mlo: torch.Tensor, view_mask: Optional[torch.Tensor] = None) -> dict:
        f_cc = self.backbone(cc)
        f_mlo = self.backbone(mlo)
        scores = torch.cat([self._score(f_cc), self._score(f_mlo)], dim=1)
        if view_mask is not None:
            scores = scores.masked_fill(view_mask <= 0, float("-inf"))
        alpha = torch.softmax(scores, dim=1)
        fused_raw = alpha[:, 0:1] * f_cc + alpha[:, 1:2] * f_mlo
        fused = self.fusion(fused_raw)
        logits = self.classifier(self.dropout(fused)).squeeze(1)
        return {"logits": logits, "features": fused, "attention": alpha}

    def cam_targets(self) -> dict:
        return {"cc": self.backbone.cam_layer, "mlo": self.backbone.cam_layer}


class GradientReversalFunction(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by -lambda in the backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = float(lambda_)

    def set_lambda(self, lambda_: float) -> None:
        self.lambda_ = float(lambda_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambda_)


class DensityAdversaryHead(nn.Module):
    """Density classifier attached through a GRL to suppress density information in the features."""

    def __init__(self, feature_dim: int, hidden: int = 128, lambda_: float = 0.1):
        super().__init__()
        self.grl = GradientReversalLayer(lambda_)
        self.net = nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                 nn.Linear(hidden, 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(self.grl(features))


def build_model(model_id: str, backbone: str = "resnet50", pretrained: bool = True, dropout: float = 0.3,
                attention_hidden: int = 128) -> nn.Module:
    model_id = model_id.upper()
    if model_id in ("A", "B"):
        return SingleViewModel(MODEL_VIEWS[model_id], backbone, pretrained, dropout)
    if model_id == "C":
        return MultiViewConcatModel(backbone, pretrained, dropout)
    if model_id == "D":
        return MultiViewAttentionModel(backbone, pretrained, dropout, attention_hidden)
    raise ValueError(f"Unknown model id {model_id}")
