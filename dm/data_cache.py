"""Shared cache for model bundles and dataset stats."""
from __future__ import annotations

from typing import Any, Dict

from dm.cache_utils import load_scalers, load_stats

MODEL_CACHE: Dict[str, object] = {}
STATS_CACHE: Dict[str, Dict[str, Any]] = load_stats()
SCALER_CACHE: Dict[str, object] = load_scalers()

