"""数据模型导出模块，兼容脚本/包执行。"""
from __future__ import annotations

try:  # 包内导入
    from . import schemas as _schemas
except ImportError:  # 直接执行时退回同目录导入
    import schemas as _schemas  # type: ignore

ClusterQuery = _schemas.ClusterQuery
ClusterResponse = _schemas.ClusterResponse
ClusterEntryModel = _schemas.ClusterEntryModel
PredictRequest = _schemas.PredictRequest
PredictResponse = _schemas.PredictResponse
PredictResponseEntry = _schemas.PredictResponseEntry
PropertyValue = _schemas.PropertyValue

