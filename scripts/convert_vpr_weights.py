#!/usr/bin/env python3
"""
Convert the authors' released place-recognition weights into our key layout (submission/model.py VPRNet),
stored as float16 in data_download/pretrained/ (read only when building galleries / packaging).

Download first (both MIT-licensed):
    MegaLoc: https://huggingface.co/gberton/MegaLoc/resolve/main/model.safetensors
    BoQ:     https://github.com/amaralibey/Bag-of-Queries/releases/download/v1.0/dinov2_12288.pth
then
    python -I scripts/convert_vpr_weights.py --megaloc <model.safetensors> --boq <dinov2_12288.pth>

Only tensors are read (safetensors parsed by hand; torch.load with weights_only=True); no downloaded code
is run. Each converted file is checked by loading it into VPRNet with strict=True.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("subm_model", ROOT / "submission" / "model.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def read_safetensors(path: Path) -> dict:
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    out = {}
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
        base = 8 + n
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            fh.seek(base + start)
            arr = np.frombuffer(fh.read(end - start), dtype=dtypes[meta["dtype"]]).copy()
            out[key] = torch.from_numpy(arr.reshape(meta["shape"]))
    return out


def rename(sd: dict, rules: list) -> dict:
    out = {}
    for key, value in sd.items():
        for old, new in rules:
            if key.startswith(old):
                if new is not None:
                    out[new + key[len(old):]] = value
                break
        else:
            raise KeyError(f"unexpected key {key}")
    return out


def save(kind: str, sd: dict) -> None:
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
    net = M.VPRNet(kind)
    probe = dict(sd)
    probe["backbone.pos_embed"] = M._interp_pos_embed(sd["backbone.pos_embed"], net.backbone.g)
    net.load_state_dict({k: v.float() for k, v in probe.items()}, strict=True)  # layout check
    path = M.DINOV2_DIR / M.VPR_CONFIGS[kind][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, path)
    print(f"{kind}: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f}M parameters -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--megaloc", type=Path, help="MegaLoc model.safetensors")
    ap.add_argument("--boq", type=Path, help="BoQ dinov2_12288.pth")
    args = ap.parse_args()
    if args.megaloc:
        save("megaloc", rename(read_safetensors(args.megaloc),
                               [("backbone.mask_token", None), ("backbone.", "backbone."),
                                ("aggregator.agg.", "agg."), ("aggregator.linear.", "linear.")]))
    if args.boq:
        sd = torch.load(args.boq, map_location="cpu", weights_only=True)
        save("boq", rename(sd, [("backbone.dino.mask_token", None), ("backbone.dino.", "backbone."),
                                ("aggregator.", "agg.")]))


if __name__ == "__main__":
    main()
