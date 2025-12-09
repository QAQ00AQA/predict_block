"""Utility helpers for caching dataset statistics and scalers."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Tuple



CACHE_DIR = Path("dm/.cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STATS_FILE = CACHE_DIR / "dataset_stats.json"
SCALER_FILE = CACHE_DIR / "scalers.pkl"


def load_stats() -> Dict[str, Any]:
    if STATS_FILE.is_file():
        return json.loads(STATS_FILE.read_text())
    return {}


def save_stats(stats: Dict[str, Any]) -> None:
    STATS_FILE.write_text(json.dumps(stats))


def load_scalers() -> Dict[str, Any]:
    if SCALER_FILE.is_file():
        with SCALER_FILE.open("rb") as fh:
            return pickle.load(fh)
    return {}


def save_scalers(scalers: Dict[str, Any]) -> None:
    with SCALER_FILE.open("wb") as fh:
        pickle.dump(scalers, fh)

