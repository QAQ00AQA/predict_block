"""预测 + 聚类浏览接口的 FastAPI 实现。"""
from __future__ import annotations

import base64
import io
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from webapp.backend.services.cluster_loader import ClusterExplorer
from webapp.backend.services.predictor import PredictionService
from webapp.backend.types import (
    ClusterQuery,
    ClusterResponse,
    PredictRequest,
    PredictResponse,
)

# RDKit for molecule image generation
try:
    from rdkit import Chem
    from rdkit.Chem import Draw
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

app = FastAPI(title="PredictBlock")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_predictor() -> PredictionService:
    if not hasattr(app.state, "predictor"):
        # 首次访问时延迟初始化，避免无谓的模型加载
        app.state.predictor = PredictionService()
    return app.state.predictor


def _get_cluster_explorer() -> ClusterExplorer:
    if not hasattr(app.state, "clusters"):
        # 聚类数据体积较大，按需加载
        app.state.clusters = ClusterExplorer()
    return app.state.clusters


def generate_molecule_image(smiles: str, size: tuple = (300, 300)) -> bytes | None:
    """使用 RDKit 生成分子结构图像（PNG 格式）"""
    if not RDKIT_AVAILABLE:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        img = Draw.MolToImage(mol, size=size)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "rdkit": RDKIT_AVAILABLE}


@app.post("/api/predict", response_model=PredictResponse)
def predict(
    payload: PredictRequest,
    predictor: Annotated[PredictionService, Depends(_get_predictor)],
) -> PredictResponse:
    smiles = [s for s in payload.smiles if s]
    if not smiles:
        raise HTTPException(status_code=400, detail="smiles list is empty")
    results = predictor.predict_many(smiles, payload.properties)

    # 为每个分子生成图像 (base64 编码)
    for mol_result in results:
        smi = mol_result.get("smiles", "")
        img_data = generate_molecule_image(smi, size=(250, 250))
        if img_data:
            mol_result["image"] = base64.b64encode(img_data).decode("utf-8")
        else:
            mol_result["image"] = None

    return PredictResponse(molecules=results)


@app.get("/api/molecule/image")
def get_molecule_image(
    smiles: Annotated[str, Query(max_length=500)],
    size: Annotated[int, Query(ge=100, le=500)] = 300,
) -> Response:
    """获取单个分子的结构图像"""
    if not RDKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="RDKit not available")

    img_data = generate_molecule_image(smiles, size=(size, size))
    if img_data is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES or failed to generate image")

    return Response(content=img_data, media_type="image/png")


@app.get("/api/templates", response_model=ClusterResponse)
def list_templates(
    explorer: Annotated[ClusterExplorer, Depends(_get_cluster_explorer)],
    limit: Annotated[int | None, Query(ge=1, le=200)] = 50,
    search: Annotated[str | None, Query(max_length=128)] = None,
) -> ClusterResponse:
    entries = explorer.list_templates(limit=limit, search=search)
    models = [
        dict(
            smiles=e.smiles,
            cluster=e.cluster,
            source=e.source,
            name=e.name,
            distance=e.distance,
            props=e.props,
        )
        for e in entries
    ]
    return ClusterResponse(centers={"templates": models})


@app.post("/api/clusters", response_model=ClusterResponse)
def cluster_neighbors(
    payload: ClusterQuery,
    explorer: Annotated[ClusterExplorer, Depends(_get_cluster_explorer)],
) -> ClusterResponse:
    centers = [s for s in payload.centers if s]
    if not centers:
        raise HTTPException(status_code=400, detail="centers list is empty")
    neighbors = explorer.neighbors_for_centers(
        centers,
        top_k=payload.top_k,
        scope=payload.scope,
        include_center=payload.include_center,
    )
    serialized = {
        center: [
            dict(
                smiles=entry.smiles,
                cluster=entry.cluster,
                source=entry.source,
                name=entry.name,
                distance=entry.distance,
                props=entry.props,
            )
            for entry in entries
        ]
        for center, entries in neighbors.items()
    }
    return ClusterResponse(centers=serialized)

