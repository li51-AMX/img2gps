"""
model.py -- Img2GPS (Project A) submission model.

* ``Model()`` can be built with no arguments. It never downloads anything: backbones are created
  with ``weights=None`` and all parameters come from ``model.pth`` (a plain state_dict of
  ``Model.model``, keys ``members.<i>.backbone.*`` / ``members.<i>.head.*``).
* ``Model.model`` is a ``GeoEnsemble``: one ``GeoRegressor`` per entry of ``ARCHS`` whose outputs
  are averaged (a single-entry ``ARCHS`` is just one model). As the spec requires for ensembles, all
  sub-models live in this one class and their weights in one ``model.pth``.
* ``predict(batch)`` accepts the uint8 [3,224,224] tensors produced by ``preprocess.py`` (and, for
  convenience, float tensors that are already ImageNet-normalised, PIL images, numpy arrays or file
  paths) and returns one ``[lat, lon]`` pair in raw degrees per input.
* Rotated inputs: if ``ORIENT_ARCH`` is set, a small orientation classifier (``GeoEnsemble.orient``,
  keys ``orient.*``) first predicts whether each image was turned by 0/90/180/270 degrees and turns it
  back upright before the geolocation networks see it.
* Backbones: torchvision CNNs/Swin, or ``dinov2_vits14`` (a self-contained ViT-S/14 with the DINOv2
  layout, defined below because the backend has no timm; pretrained weights are only read when training).
* Retrieval (``RETRIEVAL_ARCH``): k-nearest-neighbour search over descriptors of our own labelled photos
  stored in ``model.pth``. The descriptor network is a frozen DINOv2 or a pretrained visual-place-
  recognition network (``VPRNet``: MegaLoc or BoQ, re-implemented below in plain PyTorch).

Target parameterisation
-----------------------
Instead of predicting latitude/longitude standardised separately (as the baseline does), the network
predicts a position in a local metric frame: metres east / north of a fixed campus reference point,
divided by ``SCALE_M``. Both axes then share a unit, so the training loss (Euclidean distance) matches
the leaderboard metric (mean Haversine distance). Over this ~400 m region the error of the
equirectangular approximation is negligible (well under 1 cm). The constants are hard-coded here, as
the spec requires.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models

# ----------------------------------------------------------------------------------------------- #
# Configuration (hard-coded for the submission)                                                    #
# ----------------------------------------------------------------------------------------------- #
ARCHS = ()
ORIENT_ARCH = 'mobilenet_v3_small'
# Retrieval branch: descriptors of our own photos (the "gallery") + their positions; the prediction is
# blended with the regression (RETRIEVAL_WEIGHT = 1: retrieval only). Descriptor network: a frozen
# DINOv2 ('dinov2_vitb14') or a pretrained visual-place-recognition network ('megaloc' / 'boq', see
# VPRNet). Sizes are fixed here so the buffers exist before loading.
RETRIEVAL_ARCH = 'boq'
N_GALLERY = 1482
RETRIEVAL_K = 5
RETRIEVAL_TAU = 0.01
RETRIEVAL_WEIGHT = 1.0
HEAD_DROPOUT = 0.1
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pth")
# Training only (never read by the submission): official DINOv2 weights.
DINOV2_DIR = Path(__file__).resolve().parents[1] / "data_download" / "pretrained"
DINOV2_CONFIGS = {"dinov2_vits14": (384, 12, 6), "dinov2_vitb14": (768, 12, 12), "dinov2_vitl14": (1024, 24, 16)}
# Pretrained place-recognition networks (DINOv2 ViT-B/14 backbone): pretrained file in DINOV2_DIR
# (training / gallery building only) and descriptor size. They were trained on 322x322 inputs, so the
# 224x224 input is upsampled to VPR_IMG inside VPRNet.
VPR_CONFIGS = {"megaloc": ("megaloc_vitb14.pth", 8448), "boq": ("boq_dinov2_12288.pth", 12288)}
VPR_IMG = 322

# Local metric frame: reference point near the centre of the 33rd-34th / Walnut-Spruce test region.
REF_LAT = 39.9518
REF_LON = -75.1915
SCALE_M = 100.0  # network outputs are in units of 100 m
EARTH_RADIUS_M = 6_371_000.0
M_PER_DEG_LAT = math.pi / 180.0 * EARTH_RADIUS_M
M_PER_DEG_LON = M_PER_DEG_LAT * math.cos(math.radians(REF_LAT))

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def latlon_to_xy(latlon: torch.Tensor) -> torch.Tensor:
    """[..., 2] (lat, lon) degrees -> [..., 2] (east, north) in units of SCALE_M metres."""
    latlon = latlon.double()
    x = (latlon[..., 1] - REF_LON) * M_PER_DEG_LON / SCALE_M
    y = (latlon[..., 0] - REF_LAT) * M_PER_DEG_LAT / SCALE_M
    return torch.stack([x, y], dim=-1)


def xy_to_latlon(xy: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`latlon_to_xy`."""
    xy = xy.double()
    lat = REF_LAT + xy[..., 1] * SCALE_M / M_PER_DEG_LAT
    lon = REF_LON + xy[..., 0] * SCALE_M / M_PER_DEG_LON
    return torch.stack([lat, lon], dim=-1)


# ----------------------------------------------------------------------------------------------- #
# Network                                                                                          #
# ----------------------------------------------------------------------------------------------- #
_TV_WEIGHTS = {
    "resnet18": "ResNet18_Weights",
    "resnet34": "ResNet34_Weights",
    "resnet50": "ResNet50_Weights",
    "efficientnet_b0": "EfficientNet_B0_Weights",
    "efficientnet_b2": "EfficientNet_B2_Weights",
    "efficientnet_v2_s": "EfficientNet_V2_S_Weights",
    "convnext_tiny": "ConvNeXt_Tiny_Weights",
    "convnext_small": "ConvNeXt_Small_Weights",
    "regnet_y_1_6gf": "RegNet_Y_1_6GF_Weights",
    "regnet_y_3_2gf": "RegNet_Y_3_2GF_Weights",
    "swin_t": "Swin_T_Weights",
}


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class _LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, heads)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Mlp(dim, 4 * dim)
        self.ls2 = _LayerScale(dim)
        self.drop_path = drop_path

    def _dp(self, x: torch.Tensor) -> torch.Tensor:  # stochastic depth, training only
        if not self.training or self.drop_path == 0.0:
            return x
        keep = 1.0 - self.drop_path
        return x * x.new_empty(x.shape[0], 1, 1).bernoulli_(keep).div_(keep)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self._dp(self.ls1(self.attn(self.norm1(x))))
        return x + self._dp(self.ls2(self.mlp(self.norm2(x))))


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoViT(nn.Module):
    """ViT with the DINOv2 parameter layout (patch 14, LayerScale), fixed 224x224 input (16x16 patches).
    Feature = [CLS token, mean of patch tokens] after the final LayerNorm (as in DINOv2's linear probe)."""

    def __init__(self, dim: int = 384, depth: int = 12, heads: int = 6, patch: int = 14, img: int = 224,
                 drop_path: float = 0.0) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed(dim, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (img // patch) ** 2 + 1, dim))
        self.blocks = nn.ModuleList([_Block(dim, heads, drop_path * i / max(1, depth - 1)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.out_dim = 2 * dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return torch.cat([x[:, 0], x[:, 1:].mean(1)], -1)

    def load_dinov2(self, path: Union[str, Path]) -> None:
        """Load official DINOv2 weights (trained at 518 px): resize the 37x37 position grid to 16x16."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd.pop("mask_token", None)
        pe = sd["pos_embed"]
        g0, g = int(math.sqrt(pe.shape[1] - 1)), int(math.sqrt(self.pos_embed.shape[1] - 1))
        grid = pe[:, 1:].reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False)
        sd["pos_embed"] = torch.cat([pe[:, :1], grid.permute(0, 2, 3, 1).reshape(1, g * g, -1)], 1)
        self.load_state_dict(sd, strict=True)


# -- visual place recognition (VPR) descriptors ------------------------------------------------- #
# Re-implemented from the authors' MIT-licensed code (no timm / torch.hub on the backend); the
# pretrained weights in model.pth are theirs, used frozen:
#   MegaLoc  (Berton & Masone 2025, github.com/gmberton/MegaLoc, MIT License, Copyright (c) 2024
#            Gabriele Berton, Carlo Masone): DINOv2 ViT-B/14 + optimal-transport (SALAD-style) aggregation
#            + linear projection to 8448-d. The aggregation code follows MegaLoc's FeatureAggregator.
#   BoQ      (Ali-bey et al., CVPR 2024, github.com/amaralibey/Bag-of-Queries, MIT License, Copyright (c)
#            2024 Amar Ali-bey): DINOv2 ViT-B/14 patch tokens + Bag-of-Queries aggregation, 12288-d.
# Outputs are L2-normalised global descriptors.

def _interp_pos_embed(pe: torch.Tensor, g: int) -> torch.Tensor:
    """DINOv2's own position-grid interpolation (bicubic, scale factor with offset 0.1, no antialias)."""
    n = pe.shape[1] - 1
    m, dim = int(math.sqrt(n)), pe.shape[-1]
    if m == g:
        return pe
    s = float(g + 0.1) / m
    grid = F.interpolate(pe[:, 1:].float().reshape(1, m, m, dim).permute(0, 3, 1, 2), scale_factor=(s, s),
                         mode="bicubic", antialias=False)
    return torch.cat([pe[:, :1].float(), grid.permute(0, 2, 3, 1).reshape(1, g * g, dim)], 1)


class _ViTTokens(nn.Module):
    """DINOv2 ViT-B/14 at a fixed input size; returns (patch map [B,C,g,g], CLS token [B,C])."""

    def __init__(self, img: int, final_norm: bool, dim: int = 768, depth: int = 12, heads: int = 12) -> None:
        super().__init__()
        self.g = img // 14
        self.patch_embed = _PatchEmbed(dim, 14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.g * self.g + 1, dim))
        self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.final_norm = final_norm

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        if self.final_norm:
            x = self.norm(x)
        return x[:, 1:].transpose(1, 2).reshape(B, -1, self.g, self.g).contiguous(), x[:, 0]


def _sinkhorn_log(S: torch.Tensor, dust_bin: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Log-domain Sinkhorn with a dustbin row (SALAD's optimal-transport assignment)."""
    B, m, n = S.shape
    S_aug = torch.cat([S, dust_bin.to(S.dtype).expand(B, 1, n)], 1)
    norm = -math.log(n + m)
    log_a = torch.full((m + 1,), norm, device=S.device, dtype=S.dtype)
    log_a[-1] = log_a[-1] + math.log(n - m)
    log_b = torch.full((n,), norm, device=S.device, dtype=S.dtype)
    log_a, log_b = log_a.expand(B, -1), log_b.expand(B, -1)
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(iters):
        u = log_a - torch.logsumexp(S_aug + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(S_aug + u.unsqueeze(2), dim=1)
    return S_aug + u.unsqueeze(2) + v.unsqueeze(1) - norm


class SaladAgg(nn.Module):
    def __init__(self, c: int = 768, clusters: int = 64, cdim: int = 256, tdim: int = 256, mlp: int = 512) -> None:
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(c, mlp), nn.ReLU(), nn.Linear(mlp, tdim))
        self.cluster_features = nn.Sequential(nn.Conv2d(c, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, cdim, 1))
        self.score = nn.Sequential(nn.Conv2d(c, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, clusters, 1))
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    def forward(self, f: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.cluster_features(f).flatten(2)                                       # [B, d, n]
        p = torch.exp(_sinkhorn_log(self.score(f).flatten(2), self.dust_bin))[:, :-1]  # [B, k, n]
        loc = F.normalize(torch.einsum("bdn,bkn->bdk", x, p), dim=1).flatten(1)
        return F.normalize(torch.cat([F.normalize(self.token_features(t), dim=-1), loc], -1), dim=-1)


class _BoQBlock(nn.Module):
    def __init__(self, d: int, nq: int, nheads: int) -> None:
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=d, nhead=nheads, dim_feedforward=4 * d, batch_first=True,
                                                  dropout=0.0)
        self.queries = nn.Parameter(torch.zeros(1, nq, d))
        self.self_attn = nn.MultiheadAttention(d, num_heads=nheads, batch_first=True)
        self.norm_q = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, num_heads=nheads, batch_first=True)
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(x)
        q = self.queries.repeat(x.shape[0], 1, 1)
        q = self.norm_q(q + self.self_attn(q, q, q, need_weights=False)[0])
        return x, self.norm_out(self.cross_attn(q, x, x, need_weights=False)[0])


class BoQAgg(nn.Module):
    def __init__(self, c: int = 768, proj: int = 384, nq: int = 64, layers: int = 2, row: int = 32) -> None:
        super().__init__()
        self.proj_c = nn.Conv2d(c, proj, 3, padding=1)
        self.norm_input = nn.LayerNorm(proj)
        self.boqs = nn.ModuleList([_BoQBlock(proj, nq, proj // 64) for _ in range(layers)])
        self.fc = nn.Linear(layers * nq, row)

    def forward(self, f: torch.Tensor, t: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm_input(self.proj_c(f).flatten(2).permute(0, 2, 1))
        outs = []
        for blk in self.boqs:
            x, o = blk(x)
            outs.append(o)
        return F.normalize(self.fc(torch.cat(outs, 1).permute(0, 2, 1)).flatten(1), dim=-1)


class VPRNet(nn.Module):
    """Frozen place-recognition descriptor ('megaloc' or 'boq'); ImageNet-normalised input of any size
    (resized to VPR_IMG). Returns L2-normalised descriptors [B, VPR_CONFIGS[kind][1]]."""

    def __init__(self, kind: str, img: int = VPR_IMG) -> None:
        super().__init__()
        if kind not in VPR_CONFIGS:
            raise ValueError(kind)
        self.kind, self.img = kind, img
        self.backbone = _ViTTokens(img, final_norm=kind == "megaloc")
        self.agg = SaladAgg(cdim=256) if kind == "megaloc" else BoQAgg()
        self.linear = nn.Linear(64 * 256 + 256, 8448) if kind == "megaloc" else None
        self.out_dim = VPR_CONFIGS[kind][1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.img or x.shape[-2] != self.img:
            x = F.interpolate(x, size=(self.img, self.img), mode="bilinear", align_corners=False,
                              antialias=x.shape[-1] > self.img)
        d = self.agg(*self.backbone(x))
        return F.normalize(self.linear(d), dim=-1) if self.linear is not None else d

    def load_pretrained(self, path: Union[str, Path]) -> None:
        """Pretrained file (our key layout, position grid at 37x37) -> resize the grid to this input size."""
        sd = {k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        sd["backbone.pos_embed"] = _interp_pos_embed(sd["backbone.pos_embed"], self.backbone.g)
        self.load_state_dict(sd, strict=True)


def build_backbone(arch: str, pretrained: bool = False, drop_path: float = 0.0) -> Tuple[nn.Module, int]:
    """Backbone with its classification layer removed. Returns (module, feature_dim)."""
    if arch in VPR_CONFIGS:
        net = VPRNet(arch)
        if pretrained:
            net.load_pretrained(DINOV2_DIR / VPR_CONFIGS[arch][0])
        return net, net.out_dim
    if arch in DINOV2_CONFIGS:
        dim, depth, heads = DINOV2_CONFIGS[arch]
        net = DinoViT(dim=dim, depth=depth, heads=heads, drop_path=drop_path)
        if pretrained:
            net.load_dinov2(DINOV2_DIR / f"{arch}_pretrain.pth")
        return net, net.out_dim
    if arch not in _TV_WEIGHTS:
        raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(_TV_WEIGHTS)}")
    weights = getattr(models, _TV_WEIGHTS[arch]).DEFAULT if pretrained else None
    net = getattr(models, arch)(weights=weights)

    if arch.startswith(("resnet", "regnet")):
        dim = net.fc.in_features
        net.fc = nn.Identity()
    elif arch.startswith("efficientnet"):
        dim = net.classifier[-1].in_features
        net.classifier = nn.Identity()
    elif arch.startswith("convnext"):
        dim = net.classifier[-1].in_features
        net.classifier[-1] = nn.Identity()  # keep the LayerNorm2d + Flatten
    elif arch.startswith("swin"):
        dim = net.head.in_features
        net.head = nn.Identity()
    else:  # pragma: no cover
        raise ValueError(arch)
    return net, dim


class GeoRegressor(nn.Module):
    """Backbone -> dropout -> linear(2). Outputs (east, north) / SCALE_M relative to the reference point."""

    def __init__(self, arch: str = "convnext_tiny", pretrained: bool = False, dropout: float = HEAD_DROPOUT,
                 drop_path: float = 0.0) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(arch, pretrained, drop_path)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class OrientNet(nn.Module):
    """4-way classifier: how many quarter turns (torch.rot90 on dims H,W) the input was rotated by."""

    def __init__(self, arch: str = "mobilenet_v3_small", pretrained: bool = False) -> None:
        super().__init__()
        if arch != "mobilenet_v3_small":
            raise ValueError(arch)
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 4)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def unrotate(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Undo k[i] quarter turns of image i in a [N,C,H,W] batch (square images)."""
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], -r, dims=(2, 3))
    return out


class Retrieval(nn.Module):
    """k-nearest-neighbour geolocation: cosine similarity between the frozen descriptor (DINOv2 or VPRNet)
    of the input and the stored descriptors of our labelled photos; output = softmax(sim / tau)-weighted
    mean of the top-k neighbours' positions, in the same (east, north) / SCALE_M frame as the regressors."""

    def __init__(self, arch: str, n_gallery: int, k: int = RETRIEVAL_K, tau: float = RETRIEVAL_TAU) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(arch, pretrained=False)
        self.k, self.tau = k, tau
        self.register_buffer("gallery_feats", torch.zeros(n_gallery, dim))
        self.register_buffer("gallery_xy", torch.zeros(n_gallery, 2))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x).float(), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sim = self.embed(x) @ self.gallery_feats.float().T
        top, idx = sim.topk(min(self.k, sim.shape[1]), dim=1)
        w = torch.softmax(top / self.tau, dim=1)
        return (w.unsqueeze(-1) * self.gallery_xy.float()[idx]).sum(1)


class GeoEnsemble(nn.Module):
    """Average of several GeoRegressors (averaging in the metric frame == averaging lat/lon), optionally
    preceded by an orientation classifier that turns rotated inputs upright and blended with a
    retrieval (nearest-neighbour) prediction."""

    def __init__(self, archs: Sequence[str] = ARCHS, pretrained: bool = False,
                 orient_arch: Optional[str] = ORIENT_ARCH, retrieval_arch: Optional[str] = RETRIEVAL_ARCH,
                 n_gallery: int = N_GALLERY) -> None:
        super().__init__()
        self.members = nn.ModuleList([GeoRegressor(a, pretrained=pretrained) for a in archs])
        self.orient = OrientNet(orient_arch) if orient_arch else None
        self.retrieval = Retrieval(retrieval_arch, n_gallery) if retrieval_arch else None

    def upright(self, x: torch.Tensor) -> torch.Tensor:
        if self.orient is None:
            return x
        return unrotate(x, self.orient(x).argmax(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.retrieval is None:
            return torch.stack([m(x).float() for m in self.members]).mean(0)
        ret = self.retrieval(x)
        if len(self.members) == 0 or RETRIEVAL_WEIGHT >= 1.0:
            return ret
        reg = torch.stack([m(x).float() for m in self.members]).mean(0)
        return (1 - RETRIEVAL_WEIGHT) * reg + RETRIEVAL_WEIGHT * ret


# ----------------------------------------------------------------------------------------------- #
# Submission wrapper                                                                               #
# ----------------------------------------------------------------------------------------------- #
class Model(nn.Module):
    def __init__(self, weights_path: Optional[Union[str, Path]] = None,
                 device: Optional[Union[str, torch.device]] = None,
                 archs: Sequence[str] = ARCHS, pretrained_backbone: bool = False) -> None:
        super().__init__()
        self.archs = tuple(archs)
        self.device = self._resolve_device(device)
        self.model = GeoEnsemble(self.archs, pretrained=pretrained_backbone)
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.to(self.device)
        self._load_weights(weights_path)
        self.eval()

    @staticmethod
    def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _load_weights(self, weights_path: Optional[Union[str, Path]]) -> None:
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if not path.exists():
            return  # the evaluator passes a sentinel path and loads the checkpoint itself
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {}
        for key, value in state.items():
            for prefix in ("module.", "model."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned[key] = value
        self.model.load_state_dict(cleaned, strict=True)

    # -- input handling ------------------------------------------------------------------------ #
    @staticmethod
    def _to_uint8_chw(sample: Any) -> torch.Tensor:
        if isinstance(sample, (str, Path)):
            from PIL import ImageOps

            with Image.open(sample) as im:
                sample = ImageOps.exif_transpose(im).convert("RGB")
        if isinstance(sample, Image.Image):
            sample = np.asarray(sample.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR), dtype=np.uint8)
        if isinstance(sample, np.ndarray):
            arr = sample
            if arr.ndim == 3 and arr.shape[-1] == 3:  # HWC -> CHW
                arr = arr.transpose(2, 0, 1)
            sample = torch.from_numpy(np.ascontiguousarray(arr))
        if isinstance(sample, dict):
            for key in ("image", "input", "pixel_values"):
                if key in sample:
                    return Model._to_uint8_chw(sample[key])
        if isinstance(sample, (tuple, list)) and sample:
            return Model._to_uint8_chw(sample[0])
        if not isinstance(sample, torch.Tensor):
            raise TypeError(f"Unsupported sample type: {type(sample)}")
        return sample

    def _batch_to_input(self, batch: Iterable[Any]) -> torch.Tensor:
        items = [self._to_uint8_chw(s) for s in batch]
        x = torch.stack(items) if not (len(items) == 1 and items[0].dim() == 4) else items[0]
        x = x.to(self.device)
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
            x = (x - self.img_mean) / self.img_std
        else:  # float input is assumed to be ImageNet-normalised already (baseline convention)
            x = x.float()
        if x.shape[-2:] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
            x = F.interpolate(x, size=(IMAGE_SIZE[1], IMAGE_SIZE[0]), mode="bilinear", align_corners=False)
        return x

    # -- inference ----------------------------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised float input -> (east, north)/SCALE_M."""
        return self.model(x)

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        batch = list(batch)
        if not batch:
            return []
        x = self._batch_to_input(batch)
        with torch.inference_mode():
            xy = self.model(self.model.upright(x)).float().cpu()
        return xy_to_latlon(xy).tolist()


def get_model() -> Model:
    return Model()
