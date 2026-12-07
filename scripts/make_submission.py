#!/usr/bin/env python3
"""
Assemble a leaderboard submission folder from trained runs.

  python -I scripts/make_submission.py --runs F1_convnext_tiny_all --out submission
  python -I scripts/make_submission.py --runs F1_convnext_tiny_all F2_efficientnet_v2_s_all \
      --out submission_ensemble

Writes <out>/model.py (ARCHS pinned to the runs' architectures), <out>/preprocess.py and <out>/model.pth
(state_dict of Model.model: members.<i>.backbone.* / members.<i>.head.*), then checks that the course
evaluator's own checkpoint loader fills every parameter.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
TEMPLATE = ROOT / "submission"


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="regression runs (none: retrieval only)")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--fp16", action="store_true", help="store weights as float16 (half the size)")
    ap.add_argument("--orient", default=None, help="orientation-classifier run (scripts/train_orient.py)")
    ap.add_argument("--retrieval", default=None,
                    help="gallery run (scripts/build_gallery.py); comma-separated runs = descriptor ensemble")
    ap.add_argument("--retrieval-k", type=int, default=10, help="neighbours averaged by the retrieval branch")
    ap.add_argument("--retrieval-tau", type=float, default=0.02, help="softmax temperature over their similarities")
    ap.add_argument("--retrieval-weight", type=float, default=0.5,
                    help="share of the retrieval prediction (1 = retrieval only; forced to 1 without --runs)")
    args = ap.parse_args()
    if not args.runs:
        assert args.retrieval, "need --runs and/or --retrieval"
        args.retrieval_weight = 1.0

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    archs, state = [], {}
    for i, run in enumerate(args.runs):
        cfg = json.loads((EXP / run / "config.json").read_text())
        assert cfg["codec"] == "metric", f"{run} was not trained with the submission's metric target"
        archs.append(cfg["arch"])
        sd = torch.load(EXP / run / "model.pth", map_location="cpu")
        for k, v in sd.items():
            state[f"members.{i}.{k}"] = v.half() if (args.fp16 and v.is_floating_point()) else v

    orient_arch = None
    if args.orient:
        orient_arch = json.loads((EXP / args.orient / "config.json").read_text())["orient_arch"]
        for k, v in torch.load(EXP / args.orient / "model.pth", map_location="cpu").items():
            state[f"orient.{k}"] = v.half() if (args.fp16 and v.is_floating_point()) else v

    retrieval_arch, n_gallery = None, 0
    if args.retrieval:
        runs = args.retrieval.split(",")          # several gallery runs (same photos) -> descriptor ensemble
        tm = _import(TEMPLATE / "model.py", "template_model")
        archs_r, xy0 = [], None
        for i, run in enumerate(runs):
            gcfg = json.loads((EXP / run / "config.json").read_text())
            archs_r.append(gcfg["arch"])
            n_gallery = gcfg["n"]
            backbone, _ = tm.build_backbone(gcfg["arch"], pretrained=True)  # DINOv2 / VPR pretrained weights
            gal = torch.load(EXP / run / "gallery.pt", map_location="cpu")
            prefix = "retrieval.backbone." if len(runs) == 1 else f"retrieval.backbones.{i}."
            for k, v in backbone.state_dict().items():
                state[prefix + k] = v.half()  # build_gallery.py used the same fp16 rounding
            state["retrieval.gallery_feats" + ("" if len(runs) == 1 else f"_{i}")] = gal["gallery_feats"].half()
            if xy0 is None:
                xy0 = gal["gallery_xy"].float()
            assert torch.equal(xy0, gal["gallery_xy"].float()), "ensemble galleries must hold the same photos"
        state["retrieval.gallery_xy"] = xy0
        retrieval_arch = "+".join(archs_r)

    src = (TEMPLATE / "model.py").read_text()
    src, n = re.subn(r"^ARCHS = \(.*\)$", f"ARCHS = {tuple(archs)!r}", src, count=1, flags=re.M)
    assert n == 1, "ARCHS line not found in submission/model.py"
    src, n = re.subn(r"^ORIENT_ARCH = .*$", f"ORIENT_ARCH = {orient_arch!r}", src, count=1, flags=re.M)
    assert n == 1, "ORIENT_ARCH line not found in submission/model.py"
    src, n = re.subn(r"^RETRIEVAL_ARCH = .*$", f"RETRIEVAL_ARCH = {retrieval_arch!r}", src, count=1, flags=re.M)
    assert n == 1, "RETRIEVAL_ARCH line not found in submission/model.py"
    src, n = re.subn(r"^N_GALLERY = .*$", f"N_GALLERY = {n_gallery}", src, count=1, flags=re.M)
    assert n == 1, "N_GALLERY line not found in submission/model.py"
    for name, val in (("RETRIEVAL_K", args.retrieval_k), ("RETRIEVAL_TAU", args.retrieval_tau),
                      ("RETRIEVAL_WEIGHT", args.retrieval_weight)):
        src, n = re.subn(rf"^{name} = .*$", f"{name} = {val!r}", src, count=1, flags=re.M)
        assert n == 1, f"{name} line not found in submission/model.py"
    (out / "model.py").write_text(src)
    if out.resolve() != TEMPLATE.resolve():
        shutil.copy(TEMPLATE / "preprocess.py", out / "preprocess.py")
    torch.save(state, out / "model.pth")

    # verify with the course evaluator's loader
    ev = _import(ROOT / "Proj A Template 2" / "eval_project_a.py", "course_eval")
    mod = _import(out / "model.py", "student_model_check")
    model = ev._instantiate_model(mod, weights_path_override="__no_weights__.pth")
    n_loaded = ev._load_state_into_target(model.model, ev._normalize_state_dict_keys(state))
    n_expected = len(model.model.state_dict())
    assert n_loaded == n_expected, f"evaluator loaded {n_loaded}/{n_expected} tensors"
    size_mb = (out / "model.pth").stat().st_size / 1e6
    print(f"{out}: ARCHS={tuple(archs)}, ORIENT_ARCH={orient_arch!r}, RETRIEVAL_ARCH={retrieval_arch!r} (gallery {n_gallery}, "
          f"k={args.retrieval_k}, tau={args.retrieval_tau}, weight={args.retrieval_weight}), {n_loaded}/{n_expected} tensors loaded by the course loader, "
          f"model.pth {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
