"""聚类浏览相关工具，供 FastAPI 端点调用。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Sequence

import math

import numpy as np
import pandas as pd

# 使用绝对路径
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent.parent.parent
CLUSTER_FILE = _PROJECT_ROOT / "dm" / "kmeans_clusters_with_template2_plus_generated.csv"
PROP_COLUMNS = ["alpha", "mu", "homo", "lumo", "BP", "FP", "MP"]
DEFAULT_SCOPE = "cluster"


@dataclass
class ClusterEntry:
    smiles: str
    cluster: int | None
    source: str | None
    name: str | None
    distance: float | None
    props: Dict[str, float | None]


class ClusterExplorer:
    def __init__(self, csv_path: str | Path | None = None) -> None:
        path = Path(csv_path) if csv_path else CLUSTER_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Cluster file not found: {path}")
        # 读取聚类数据，并缓存属性向量，便于后续距离计算。
        self._data = pd.read_csv(path)
        self._vectors = (
            self._data[PROP_COLUMNS]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=float, copy=True)
        )
        self._index_by_cluster: Dict[int, List[int]] = {}
        self._index_by_smiles: Dict[str, List[int]] = {}
        self._template_indices: List[int] = []
        self._build_indexes()

    def list_templates(self, limit: int | None = None, search: str | None = None) -> List[ClusterEntry]:
        """列出模板分子，可按名称/SMILES 模糊搜索。"""
        mask = self._data["source"].astype(str).str.lower().eq("template2")
        idxs = [i for i in self._data.index[mask]]
        if search:
            text = search.lower()
            idxs = [i for i in idxs if text in str(self._data.at[i, "Name"]).lower() or text in str(self._data.at[i, "SMILES"]).lower()]
        if limit is not None:
            idxs = idxs[:limit]
        return [self._build_entry(i, None) for i in idxs]

    def neighbors_for_centers(
        self,
        centers: Sequence[str],
        top_k: int = 10,
        scope: Literal["cluster", "global"] = DEFAULT_SCOPE,
        include_center: bool = False,
    ) -> Dict[str, List[ClusterEntry]]:
        """批量查询中心分子的 top-k 近邻。"""
        out: Dict[str, List[ClusterEntry]] = {}
        for smi in centers:
            out[smi] = self._neighbors_single(smi, top_k, scope, include_center)
        return out

    def _neighbors_single(
        self,
        smiles: str,
        top_k: int,
        scope: Literal["cluster", "global"],
        include_center: bool,
    ) -> List[ClusterEntry]:
        idx = self._select_index(smiles)
        if idx is None:
            return []
        candidates = self._candidate_indices(idx, scope)
        # 为每个候选分子计算与中心的距离
        scored: List[tuple[float, int]] = []
        for cid in candidates:
            dist = self._distance(idx, cid)
            if math.isinf(dist) or (not include_center and cid == idx):
                continue
            scored.append((dist, cid))
        scored.sort(key=lambda item: item[0])  # 距离越小越相近
        trimmed = scored[:top_k]
        return [self._build_entry(ci, dist) for dist, ci in trimmed]

    def _candidate_indices(self, idx: int, scope: Literal["cluster", "global"]) -> List[int]:
        if scope == "cluster":
            cluster_val = self._data.at[idx, "cluster"]
            if pd.notna(cluster_val):
                return list(self._index_by_cluster.get(int(cluster_val), []))
        return list(range(len(self._data)))

    def _distance(self, idx_a: int, idx_b: int) -> float:
        """按当前可用属性计算欧氏距离，缺失值自动跳过。"""
        vec_a = self._vectors[idx_a]
        vec_b = self._vectors[idx_b]
        mask = (~np.isnan(vec_a)) & (~np.isnan(vec_b))
        if not mask.any():
            return math.inf
        diff = vec_a[mask] - vec_b[mask]
        return float(np.linalg.norm(diff))

    def _select_index(self, smiles: str) -> int | None:
        normalized = (smiles or "").strip()
        if not normalized:
            return None
        indices = self._index_by_smiles.get(normalized)
        if not indices:
            return None
        for idx in indices:
            source = str(self._data.at[idx, "source"]).lower()
            if source == "template2":
                return idx
        return indices[0]

    def _build_indexes(self) -> None:
        for idx, row in self._data.iterrows():
            smiles = str(row.get("SMILES", "")).strip()
            cluster_val = row.get("cluster")
            if pd.notna(cluster_val):
                cid = int(cluster_val)
                self._index_by_cluster.setdefault(cid, []).append(idx)
            if smiles:
                self._index_by_smiles.setdefault(smiles, []).append(idx)
            if str(row.get("source")).lower() == "template2":
                self._template_indices.append(idx)

    def _build_entry(self, idx: int, distance: float | None) -> ClusterEntry:
        row = self._data.loc[idx]
        props = {col: self._safe_float(row.get(col)) for col in PROP_COLUMNS}
        cluster_val = row.get("cluster")

        # 安全获取字符串字段，将 nan 转换为 None
        name_val = row.get("Name")
        source_val = row.get("source")

        return ClusterEntry(
            smiles=str(row.get("SMILES", "")),
            cluster=int(cluster_val) if pd.notna(cluster_val) else None,
            source=str(source_val) if pd.notna(source_val) else None,
            name=str(name_val) if pd.notna(name_val) else None,
            distance=distance,
            props=props,
        )

    @staticmethod
    def _safe_float(value) -> float | None:
        try:
            if value is None or (isinstance(value, float) and math.isnan(value)):
                return None
            return float(value)
        except Exception:
            return None

