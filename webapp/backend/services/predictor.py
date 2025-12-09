"""封装 `dm.predict_missing_properties` 的预测服务，供 FastAPI 调用。"""
from __future__ import annotations

import threading
from typing import Dict, Iterable, List, Sequence

from dm import predict_missing_properties as pmp

DEFAULT_PROPERTIES = [
    "alpha",
    "mu",
    "gap",
    "homo",
    "lumo",
    "BP",
    "FP",
    "MP",
]


PROP_CACHE: Dict[str, tuple] = {}

class PredictionService:
    """线程安全的预测工具类，复用 `dm.predict_missing_properties` 的逻辑。"""

    def __init__(self, properties: Sequence[str] | None = None) -> None:
        self.properties = list(properties or DEFAULT_PROPERTIES)
        # 预先读取所有已实测的属性，便于接口返回“实测/预测”来源。
        _, measured_values = pmp.read_measured_sets()
        self._measured_values: Dict[str, Dict[str, float]] = measured_values
        self._model_cache = PROP_CACHE
        self._lock = threading.Lock()
        # 后台启动时提前加载所有模型，避免首次请求时出现长时间等待
        self._preload_models()


    def available_properties(self) -> List[str]:
        return list(self.properties)

    def _predict_for_property(self, prop: str, smiles: List[str]) -> Dict[str, float]:
        measured_map = self._measured_values.get(prop, {})
        bundle = self._model_cache.get(prop)
        if bundle is None:
            bundle = pmp.load_model_and_scaler(pmp.PROP_TO_RUN[prop])
            self._model_cache[prop] = bundle
        return pmp.predict_property(prop, smiles, measured_map, model_bundle=bundle)

    def predict_many(
        self,
        smiles_list: Iterable[str],
        properties: Sequence[str] | None = None,
    ) -> List[Dict[str, Dict[str, float | str | None]]]:
        smiles = self._normalize_smiles(smiles_list)
        if not smiles:
            return []
        props = [p for p in (properties or self.properties) if p in DEFAULT_PROPERTIES]
        if not props:
            props = self.properties
        prop_results: Dict[str, Dict[str, float]] = {}
        with self._lock:  # 确保多线程下模型加载和缓存访问安全
            for prop in props:
                prop_results[prop] = self._predict_for_property(prop, smiles)
        results: List[Dict[str, Dict[str, float | str | None]]] = []
        for smi in smiles:
            entry: Dict[str, Dict[str, float | str | None]] = {"smiles": smi, "properties": {}}
            for prop in props:
                measured_map = self._measured_values.get(prop, {})
                value = prop_results[prop].get(smi)
                source = "missing"
                if value is not None:
                    source = "measured" if smi in measured_map else "predicted"
                entry["properties"][prop] = {"value": value, "source": source}
            results.append(entry)
        return results

    def _preload_models(self) -> None:
        for prop in self.properties:
            if prop in self._model_cache:
                continue
            try:
                bundle = pmp.load_model_and_scaler(pmp.PROP_TO_RUN[prop])
                self._model_cache[prop] = bundle
            except Exception as exc:
                print(f"[PredictionService] Failed to preload {prop}: {exc}")

    @staticmethod
    def _normalize_smiles(smiles: Iterable[str]) -> List[str]:
        """去除空/重复 SMILES，保持原始顺序。"""
        uniq: List[str] = []
        seen = set()
        for raw in smiles:
            smi = (raw or "").strip()
            if not smi or smi in seen:
                continue
            seen.add(smi)
            uniq.append(smi)
        return uniq

