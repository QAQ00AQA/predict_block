"""后端通用的 Pydantic 数据模型。"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    smiles: List[str] = Field(default_factory=list)
    properties: Optional[List[str]] = None

    @field_validator("smiles", mode="before")
    def _strip_smiles(cls, values: List[str]) -> List[str]:
        return [(value or "").strip() for value in values]


class PropertyValue(BaseModel):
    value: Optional[float] = None
    source: Literal["predicted", "measured", "missing"] = "missing"


class PredictResponseEntry(BaseModel):
    smiles: str
    properties: Dict[str, PropertyValue]
    image: Optional[str] = None  # Base64 编码的分子结构图像


class PredictResponse(BaseModel):
    molecules: List[PredictResponseEntry]


class ClusterQuery(BaseModel):
    centers: List[str]
    top_k: int = 10
    scope: Literal["cluster", "global"] = "cluster"
    include_center: bool = False


class ClusterEntryModel(BaseModel):
    smiles: str
    cluster: Optional[int] = None
    source: Optional[str] = None
    name: Optional[str] = None
    distance: Optional[float] = None
    props: Dict[str, Optional[float]]


class ClusterResponse(BaseModel):
    centers: Dict[str, List[ClusterEntryModel]]

