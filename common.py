"""Shared helpers for training / analysis scripts (not part of the submission)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
DATA_DIR = PROJECT_ROOT / "data"

EARTH_RADIUS_M = 6_371_000.0


def add_submission_to_path() -> None:
    if str(SUBMISSION_DIR) not in sys.path:
        sys.path.insert(0, str(SUBMISSION_DIR))


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorised Haversine distance in metres (same formula as the leaderboard)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def distance_summary(pred_latlon: np.ndarray, true_latlon: np.ndarray) -> Dict[str, float]:
    pred = np.asarray(pred_latlon, dtype=np.float64)
    true = np.asarray(true_latlon, dtype=np.float64)
    d = haversine_m(true[:, 0], true[:, 1], pred[:, 0], pred[:, 1])
    return {
        "n": int(len(d)),
        "mean_m": float(d.mean()),
        "median_m": float(np.median(d)),
        "p75_m": float(np.percentile(d, 75)),
        "p90_m": float(np.percentile(d, 90)),
        "max_m": float(d.max()),
        "within_10m": float((d <= 10).mean()),
        "within_25m": float((d <= 25).mean()),
        "within_50m": float((d <= 50).mean()),
        "mae_deg": float(np.abs(pred - true).mean()),
        "rmse_deg": float(np.sqrt(((pred - true) ** 2).mean())),
    }


def local_xy_m(lat, lon, ref_lat: float, ref_lon: float):
    """Equirectangular projection to metres east/north of a reference point."""
    k = np.pi / 180.0 * EARTH_RADIUS_M
    x = (np.asarray(lon, dtype=np.float64) - ref_lon) * k * np.cos(np.radians(ref_lat))
    y = (np.asarray(lat, dtype=np.float64) - ref_lat) * k
    return x, y
