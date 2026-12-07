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
ARCHS = ('convnext_tiny',)
HEAD_DROPOUT = 0.1
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pth")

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


def build_backbone(arch: str, pretrained: bool = False) -> Tuple[nn.Module, int]:
    """torchvision backbone with its classification layer removed. Returns (module, feature_dim)."""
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

    def __init__(self, arch: str = ARCHS[0], pretrained: bool = False, dropout: float = HEAD_DROPOUT) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(arch, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class GeoEnsemble(nn.Module):
    """Average of several GeoRegressors (averaging in the metric frame == averaging lat/lon)."""

    def __init__(self, archs: Sequence[str] = ARCHS, pretrained: bool = False) -> None:
        super().__init__()
        self.members = nn.ModuleList([GeoRegressor(a, pretrained=pretrained) for a in archs])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([m(x) for m in self.members]).mean(0)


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
            xy = self.model(x).float().cpu()
        return xy_to_latlon(xy).tolist()


def get_model() -> Model:
    return Model()
