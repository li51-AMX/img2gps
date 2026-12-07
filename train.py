#!/usr/bin/env python3
"""
Train / evaluate an Img2GPS regressor.

Image decoding (``preprocess.load_image`` / ``image_to_tensor``) and the network (``model.GeoRegressor``)
are imported from ``submission/`` so training and leaderboard inference share exactly the same code.

Each run writes ``experiments/<name>/`` (config.json, history.json, metrics.json, model.pth) and
appends one row to ``experiments/results.csv``.

Examples
--------
# reproduce the course baseline recipe on our split
python -I train.py --name B1_baseline_recipe --preset baseline
# our recipe
python -I train.py --name E5_convnext_tiny --arch convnext_tiny --epochs 25 --aug strong
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, PROJECT_ROOT, add_submission_to_path, distance_summary  # noqa: E402

add_submission_to_path()
import model as M  # noqa: E402  (submission/model.py)
import preprocess as PP  # noqa: E402  (submission/preprocess.py)

EXP_DIR = PROJECT_ROOT / "experiments"
MEAN = torch.tensor(M.IMAGENET_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(M.IMAGENET_STD).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------------------------- #
# Targets                                                                                          #
# ----------------------------------------------------------------------------------------------- #
class MetricCodec:
    """Submission frame: (east, north) metres from a fixed reference / SCALE_M (shared unit on both axes)."""
    name = "metric"

    def encode(self, latlon: torch.Tensor) -> torch.Tensor:
        return M.latlon_to_xy(latlon).float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return M.xy_to_latlon(z)


class LatLonStdCodec:
    """Baseline frame: latitude and longitude standardised separately with training-set mean/std."""
    name = "latlon_std"

    def __init__(self, latlon: np.ndarray) -> None:
        self.mean = torch.tensor(latlon.mean(0), dtype=torch.float64)
        self.std = torch.tensor(np.clip(latlon.std(0), 1e-6, None), dtype=torch.float64)

    def encode(self, latlon: torch.Tensor) -> torch.Tensor:
        return ((latlon.double() - self.mean) / self.std).float()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z.double() * self.std + self.mean


def make_loss(name: str):
    if name == "mse":
        return lambda out, z: F.mse_loss(out, z)
    if name == "l1":
        return lambda out, z: F.l1_loss(out, z)
    if name == "huber":
        return lambda out, z: F.smooth_l1_loss(out, z, beta=0.1)
    if name == "dist":  # mean Euclidean distance == mean metres / SCALE_M in the metric frame
        return lambda out, z: torch.sqrt(((out - z) ** 2).sum(-1) + 1e-8).mean()
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------- #
# Data                                                                                             #
# ----------------------------------------------------------------------------------------------- #
class AspectRandomResizedCrop:
    """RandomResizedCrop whose aspect-ratio range is centred on the image's own aspect ratio, so the
    crop is squashed to 224x224 with the same distortion the test-time full-image resize applies."""

    def __init__(self, size=(224, 224), scale=(0.5, 1.0), ratio_jitter=(0.8, 1.25)) -> None:
        self.size, self.scale, self.ratio_jitter = size, scale, ratio_jitter

    def __call__(self, img: Image.Image) -> Image.Image:
        a = img.width / img.height
        i, j, h, w = T.RandomResizedCrop.get_params(
            img, scale=self.scale, ratio=(a * self.ratio_jitter[0], a * self.ratio_jitter[1]))
        return img.resize(self.size, Image.BILINEAR, box=(j, i, j + w, i + h))  # crop + antialiased resize


class RandomErasingU8:
    """Occlusion augmentation (people, cars, poles) on a uint8 CHW tensor: random box of random noise."""

    def __init__(self, p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3)) -> None:
        self.p, self.scale, self.ratio = p, scale, ratio

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return t
        _, H, W = t.shape
        for _ in range(10):
            area = H * W * random.uniform(*self.scale)
            r = math.exp(random.uniform(math.log(self.ratio[0]), math.log(self.ratio[1])))
            h, w = int(round(math.sqrt(area * r))), int(round(math.sqrt(area / r)))
            if h < H and w < W:
                i, j = random.randint(0, H - h), random.randint(0, W - w)
                t = t.clone()
                t[:, i:i + h, j:j + w] = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
                return t
        return t


class TrainTransform:
    """PIL (upright, ~378x504) -> uint8 [3,224,224]. No horizontal flips: a mirrored street is a different place."""

    def __init__(self, level: str) -> None:
        self.level = level
        if level == "none":
            return
        strong = level == "strong"
        self.crop = AspectRandomResizedCrop(scale=(0.5, 1.0) if strong else (0.7, 1.0))
        self.color = T.ColorJitter(brightness=0.4 if strong else 0.25, contrast=0.4 if strong else 0.25,
                                   saturation=0.4 if strong else 0.2, hue=0.04 if strong else 0.02)
        self.gray = T.RandomGrayscale(p=0.05) if strong else None
        self.blur = T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2) if strong else None
        self.erase = RandomErasingU8(p=0.25) if strong else None
        self.max_rot = 6.0 if strong else 0.0

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if self.level == "none":
            return PP.image_to_tensor(img)
        if self.max_rot:
            img = img.rotate(random.uniform(-self.max_rot, self.max_rot), resample=Image.BILINEAR,
                             fillcolor=(124, 116, 104))
        img = self.crop(img)
        img = self.color(img)
        if self.gray is not None:
            img = self.gray(img)
        if self.blur is not None:
            img = self.blur(img)
        t = PP.image_to_tensor(img)
        if self.erase is not None:
            t = self.erase(t)
        return t


class GeoDataset(Dataset):
    def __init__(self, paths: List[Path], latlon: np.ndarray, transform, exif_transpose: bool) -> None:
        self.paths, self.latlon, self.transform, self.exif = paths, latlon, transform, exif_transpose

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = PP.load_image(self.paths[i], exif_transpose=self.exif)
        return self.transform(img), torch.from_numpy(self.latlon[i])


def point_median_labels(csv_path: Path, labels: np.ndarray) -> np.ndarray:
    """Replace each label by the median GPS of its capture point (column ``group``): the photos of one
    point were taken from the same spot, so their GPS differences are pure noise."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    if "group" not in df.columns:
        return labels
    lab = pd.DataFrame(labels, columns=["lat", "lon"])
    g = df["group"].to_numpy()
    med = lab.groupby(g).transform("median").to_numpy()
    return np.where((g >= 0)[:, None], med, labels)


def read_csvs(spec: str, point_median: bool = False) -> Tuple[List[Path], np.ndarray]:
    """Comma-separated CSVs; ``name.csv*k`` repeats that table k times (up-weights it)."""
    paths, labels = [], []
    for part in spec.split(","):
        part, _, rep = part.partition("*")
        p = Path(part)
        if not p.is_absolute() and not p.exists():
            p = DATA_DIR / part
        ps, ls = PP.read_table(p)
        if point_median:
            ls = point_median_labels(p, ls)
        for _ in range(int(rep or 1)):
            paths += ps
            labels.append(ls)
    return paths, np.concatenate(labels, 0)


def to_input(x_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    x = x_u8.to(device, non_blocking=True).float().div_(255.0)
    return (x - MEAN.to(device)) / STD.to(device)


# ----------------------------------------------------------------------------------------------- #
# Train / eval                                                                                     #
# ----------------------------------------------------------------------------------------------- #
@torch.no_grad()
def predict_latlon(net: nn.Module, loader: DataLoader, codec, device) -> Tuple[np.ndarray, np.ndarray]:
    net.eval()
    preds, trues = [], []
    for x, latlon in loader:
        with amp_ctx(device):
            z = net(to_input(x, device)).float().cpu()
        preds.append(codec.decode(z).numpy())
        trues.append(latlon.numpy())
    return np.concatenate(preds), np.concatenate(trues)


AMP = {"on": False}


def amp_ctx(device: torch.device):
    """bf16 autocast on MPS/CUDA when --amp is set (no grad scaler needed for bf16)."""
    if AMP["on"] and device.type in ("mps", "cuda"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


PRESETS = {
    # Course baseline recipe (tested baseline/train.py + project spec): ResNet-18, full fine-tuning, lat/lon
    # standardised separately, MSE, Adam lr 1e-3, StepLR, 2 epochs, no augmentation, EXIF orientation ignored.
    "baseline": dict(arch="resnet18", target="latlon_std", loss="mse", optimizer="adam", lr=1e-3,
                     head_lr_mult=1.0, weight_decay=0.0, sched="step", step_size=5, gamma=0.1, epochs=2,
                     batch_size=32, aug="none", exif_transpose=False, dropout=0.0, warmup_epochs=0,
                     clip=0.0),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None,
                    help="start from a preset; explicitly passed flags override it")
    ap.add_argument("--train-csv", default="train.csv")
    ap.add_argument("--val-csv", default="val.csv", help="'' to skip validation")
    ap.add_argument("--test-csv", default="", help="evaluate once at the end (use only for final comparisons)")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--target", choices=["metric", "latlon_std"], default="metric")
    ap.add_argument("--loss", choices=["mse", "l1", "huber", "dist"], default="dist")
    ap.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    ap.add_argument("--lr", type=float, default=3e-4, help="backbone learning rate")
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--sched", choices=["cosine", "step"], default="cosine")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--step-size", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--aug", choices=["none", "light", "strong"], default="strong")
    ap.add_argument("--exif-transpose", dest="exif_transpose", action="store_true")
    ap.add_argument("--no-exif-transpose", dest="exif_transpose", action="store_false")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-train", type=int, default=0, help="debug: use only N training images")
    ap.add_argument("--no-save", dest="save", action="store_false")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on MPS/CUDA")
    ap.add_argument("--save-every-epoch", action="store_true", help="checkpoint model.pth after every epoch")
    ap.add_argument("--log-every", type=int, default=0, help="print running loss every N steps (0 = off)")
    ap.add_argument("--point-median", action="store_true",
                    help="train on the median GPS of each capture point instead of each photo's own GPS")
    ap.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth (dinov2 backbones)")
    ap.add_argument("--llrd", type=float, default=1.0,
                    help="layer-wise lr decay for ViT backbones (1 = off; e.g. 0.75)")
    ap.add_argument("--max-rot", type=float, default=None, help="override the strong-aug rotation range (deg)")
    ap.add_argument("--notes", default="")
    ap.set_defaults(exif_transpose=True, save=True)

    args = ap.parse_args()
    if args.preset:
        explicit = {a.lstrip("-").split("=")[0].replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
        for k, v in PRESETS[args.preset].items():
            if k not in explicit and not (k == "exif_transpose" and "no_exif_transpose" in explicit):
                setattr(args, k, v)
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    AMP["on"] = args.amp
    out_dir = EXP_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_paths, tr_latlon = read_csvs(args.train_csv, point_median=args.point_median)
    if args.limit_train:
        idx = np.random.default_rng(args.seed).permutation(len(tr_paths))[: args.limit_train]
        tr_paths, tr_latlon = [tr_paths[i] for i in idx], tr_latlon[idx]
    codec = MetricCodec() if args.target == "metric" else LatLonStdCodec(tr_latlon)

    dl_kw = dict(num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=False)
    train_tf = TrainTransform(args.aug)
    if args.max_rot is not None and args.aug != "none":
        train_tf.max_rot = args.max_rot
    train_loader = DataLoader(GeoDataset(tr_paths, tr_latlon, train_tf, args.exif_transpose),
                              batch_size=args.batch_size, shuffle=True, drop_last=len(tr_paths) > args.batch_size,
                              **dl_kw)
    eval_tf = TrainTransform("none")

    def eval_loader(spec: str) -> Optional[DataLoader]:
        if not spec:
            return None
        ps, ls = read_csvs(spec)
        return DataLoader(GeoDataset(ps, ls, eval_tf, args.exif_transpose), batch_size=64, shuffle=False, **dl_kw)

    val_loader = eval_loader(args.val_csv)

    net = M.GeoRegressor(arch=args.arch, pretrained=True, dropout=args.dropout, drop_path=args.drop_path).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    head_params = list(net.head.parameters())
    head_ids = {id(p) for p in head_params}
    if args.llrd < 1.0 and hasattr(net.backbone, "blocks"):
        depth = len(net.backbone.blocks)

        def layer_id(name: str) -> int:
            if name.startswith("blocks."):
                return int(name.split(".")[1]) + 1
            if name.startswith("norm."):
                return depth + 1
            return 0  # patch_embed, cls_token, pos_embed

        by_layer: Dict[int, list] = {}
        for n, p in net.backbone.named_parameters():
            by_layer.setdefault(layer_id(n), []).append(p)
        groups = [{"params": ps, "lr": args.lr * args.llrd ** (depth + 1 - lid)} for lid, ps in sorted(by_layer.items())]
        groups.append({"params": head_params, "lr": args.lr * args.head_lr_mult})
    else:
        groups = [
            {"params": [p for p in net.parameters() if id(p) not in head_ids], "lr": args.lr},
            {"params": head_params, "lr": args.lr * args.head_lr_mult},
        ]
    opt_cls = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = opt_cls(groups, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(args.warmup_epochs * steps_per_epoch)

    def lr_factor(step: int) -> float:
        if args.sched == "step":
            return args.gamma ** ((step // steps_per_epoch) // args.step_size)
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    criterion = make_loss(args.loss)

    config = {**vars(args), "device": str(device), "n_train": len(tr_paths), "n_params": n_params,
              "codec": codec.name}
    if isinstance(codec, LatLonStdCodec):
        config["latlon_mean"] = codec.mean.tolist()
        config["latlon_std"] = codec.std.tolist()
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"[{args.name}] {args.arch} ({n_params / 1e6:.1f}M params) on {device}; "
          f"{len(tr_paths)} train imgs, {steps_per_epoch} steps/epoch")

    history = []
    best = {"mean_m": float("inf")}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        te = time.time()
        run_loss, n_seen = 0.0, 0
        for x, latlon in train_loader:
            x = to_input(x, device)
            z = codec.encode(latlon).to(device)
            with amp_ctx(device):
                out = net(x)
            loss = criterion(out.float(), z)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            optimizer.step()
            scheduler.step()
            run_loss += loss.item() * len(x)
            n_seen += len(x)
            if args.log_every and (n_seen // len(x)) % args.log_every == 0:
                print(f"    step {n_seen // len(x)}/{steps_per_epoch} loss {run_loss / n_seen:.4f} "
                      f"({time.time() - te:.0f}s)", flush=True)
        rec = {"epoch": epoch, "train_loss": run_loss / max(1, n_seen),
               "lr": optimizer.param_groups[0]["lr"], "epoch_s": time.time() - te}
        if val_loader is not None:
            pred, true = predict_latlon(net, val_loader, codec, device)
            vm = distance_summary(pred, true)
            rec.update({f"val_{k}": v for k, v in vm.items() if k != "n"})
            if vm["mean_m"] < best["mean_m"]:
                best = {"epoch": epoch, **vm}
        history.append(rec)
        msg = f"  ep {epoch:2d}/{args.epochs} loss {rec['train_loss']:.4f}  ({rec['epoch_s']:.0f}s)"
        if val_loader is not None:
            msg += f"  val mean {rec['val_mean_m']:.1f} m  median {rec['val_median_m']:.1f} m  p90 {rec['val_p90_m']:.1f} m"
        print(msg, flush=True)
        if args.save and args.save_every_epoch:
            torch.save(net.state_dict(), out_dir / "model.pth")
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    train_s = time.time() - t0
    metrics: Dict = {"train_time_s": train_s, "best_val": best}
    if val_loader is not None:
        pred, true = predict_latlon(net, val_loader, codec, device)
        metrics["val"] = distance_summary(pred, true)
        np.save(out_dir / "val_pred.npy", pred)
    if args.test_csv:
        pred, true = predict_latlon(net, eval_loader(args.test_csv), codec, device)
        metrics["test"] = distance_summary(pred, true)
        np.save(out_dir / "test_pred.npy", pred)
        print(f"  TEST mean {metrics['test']['mean_m']:.1f} m  median {metrics['test']['median_m']:.1f} m")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if args.save:
        torch.save(net.state_dict(), out_dir / "model.pth")

    row = {
        "name": args.name, "arch": args.arch, "target": codec.name, "loss": args.loss, "aug": args.aug,
        "exif_transpose": args.exif_transpose, "optimizer": args.optimizer, "lr": args.lr,
        "sched": args.sched, "epochs": args.epochs, "batch_size": args.batch_size, "train": args.train_csv,
        "n_train": len(tr_paths), "params_M": round(n_params / 1e6, 2), "train_min": round(train_s / 60, 1),
        "val_mean_m": round(metrics.get("val", {}).get("mean_m", float("nan")), 2),
        "val_median_m": round(metrics.get("val", {}).get("median_m", float("nan")), 2),
        "val_p90_m": round(metrics.get("val", {}).get("p90_m", float("nan")), 2),
        "best_val_mean_m": round(best.get("mean_m", float("nan")), 2), "best_epoch": best.get("epoch", ""),
        "test_mean_m": round(metrics.get("test", {}).get("mean_m", float("nan")), 2),
        "test_median_m": round(metrics.get("test", {}).get("median_m", float("nan")), 2),
        "notes": args.notes,
    }
    results = EXP_DIR / "results.csv"
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[{args.name}] done in {train_s / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
