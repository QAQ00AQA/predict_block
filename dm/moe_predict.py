# -*- coding: utf-8 -*-
"""
使用已训练的 MoE 模型对 dm/molecules_template_2.csv 进行推理（alpha, mu, gap, BP, FP, MP）。
推理细节与训练/验证严格对齐：
- 使用训练数据集的全局最大边/节点数 + 1，并做 8 的倍数对齐作为固定 num_max_items；
- 若训练 precision=bf16，则在前向中使用 bf16 autocast；
- 反标准化前强制转 float32 以兼容 sklearn。
输出与 dm/predict_template2.py 一致的 JSON 结构（molecules 列表，包含六个属性列）。
"""
from __future__ import annotations
import os, json, argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch_geometric.loader import DataLoader as GeoLoader
import pandas as pd

# 项目内导入
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from esa.models import Estimator, nearest_multiple_of_8
from esa.config import load_config_file, config_to_moe_defaults
from dm.predict_missing_properties import (
    build_dataset_from_smiles,
    _load_metadata_cache,
    _save_metadata_cache,
    _extract_metadata_from_dataset,
)

# MoE 结构（与训练脚本一致的最小推理版）
class MoEMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int, num_experts: int = 8, top_k: int = 2, dropout: float = 0.0):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.num_experts = num_experts
        self.top_k = max(1, min(top_k, num_experts))
        self.router = nn.Linear(in_dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim))
            for _ in range(num_experts)
        ])
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        orig = x.shape
        x_flat = x.reshape(-1, x.shape[-1])
        probs = F.softmax(self.router(x_flat), dim=-1)
        topv, topi = torch.topk(probs, k=self.top_k, dim=-1)
        topv = topv / (topv.sum(dim=-1, keepdim=True) + 1e-9)
        all_out = torch.stack([exp(x_flat) for exp in self.experts], dim=1)  # [N,E,C]
        gathered = all_out.gather(1, topi.unsqueeze(-1).expand(-1, -1, self.out_dim))
        out = (gathered * topv.unsqueeze(-1)).sum(dim=1)
        return out.reshape(*orig[:-1], self.out_dim)

def replace_mab_mlps_with_moe(model: nn.Module, num_experts: int, top_k: int, hidden_dim: int, dropout: float) -> int:
    replaced = 0
    for m in model.modules():
        if hasattr(m, "idx") and getattr(m, "idx") == 1 and hasattr(m, "mlp") and hasattr(m, "dim_out"):
            m.mlp = MoEMLP(in_dim=m.dim_out, out_dim=m.dim_out, hidden_dim=hidden_dim,
                           num_experts=num_experts, top_k=top_k, dropout=dropout)
            replaced += 1
    return replaced

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MoE 配置文件映射（按属性）
MOE_CONFIGS = {
    "alpha": ROOT/"configs"/"qm9_alpha_moe.yaml",
    "mu":    ROOT/"configs"/"qm9_mu_moe.yaml",
    "gap":   ROOT/"configs"/"qm9_gap_moe.yaml",
    "BP":    ROOT/"configs"/"bp_prediction_moe.yaml",
    "FP":    ROOT/"configs"/"fp_prediction_moe.yaml",
    "MP":    ROOT/"configs"/"mp_prediction_moe.yaml",
}

def load_moe_model_and_scaler(prop: str):
    # 读取 MoE 配置
    moe_cfg = load_config_file(str(MOE_CONFIGS[prop]))
    dfl = config_to_moe_defaults(moe_cfg)
    # 训练输出目录与 MoE 最优 ckpt
    out_path = Path(dfl.get("out_path", ROOT/"runs_moe"/f"{('qm9_'+prop if prop in ['alpha','mu','gap'] else prop).lower()}_moe"))
    best_ckpt_txt = out_path/"best_ckpt_path.txt"
    if not best_ckpt_txt.is_file():
        raise FileNotFoundError(f"[MoE] best_ckpt_path.txt not found: {best_ckpt_txt}")
    moe_ckpt_path = best_ckpt_txt.read_text().strip()
    # baseline 配置用于重建结构与 scaler
    baseline_cfg_json = dfl.get("baseline_config_json")
    if not baseline_cfg_json or not os.path.isfile(baseline_cfg_json):
        base_dir = f"qm9_{prop}" if prop in ["alpha","mu","gap"] else prop
        baseline_cfg_json = str(ROOT/"runs_ori"/f"{base_dir.lower()}_baseline"/"baseline_config.json")
    cfg = json.load(open(baseline_cfg_json, "r", encoding="utf-8"))

    # 确定 baseline run_dir，用于加载或保存缓存
    baseline_run_dir = Path(baseline_cfg_json).parent

    # 尝试从缓存加载元数据（与 predict_missing_properties 共享缓存）
    metadata = _load_metadata_cache(baseline_run_dir)
    if metadata is None:
        # 缓存不存在，从数据集提取
        metadata = _extract_metadata_from_dataset(cfg)
        _save_metadata_cache(baseline_run_dir, metadata)

    num_features = metadata["num_features"]
    edge_dim = metadata["edge_dim"]
    tr_max_edge = metadata["train_global_max_edge"]
    tr_max_node = metadata["train_global_max_node"]
    scaler = metadata["scaler"]

    # 构建与 baseline 一致的 Estimator，再替换 MAB-MLP 为 MoE-MLP
    model = Estimator(
        task_type="regression", num_features=num_features, graph_dim=cfg["graph_dim"], edge_dim=edge_dim,
        batch_size=cfg.get("batch_size", 128), lr=cfg.get("lr", 1e-4), linear_output_size=1, scaler=scaler,
        monitor_loss_name=cfg.get("monitor", "Validation RMSE"), xformers_or_torch_attn=cfg.get("xformers_or_torch_attn","torch"),
        hidden_dims=cfg["hidden_dims"], num_heads=cfg["num_heads"], sab_dropout=cfg.get("sab_dropout",0.0), mab_dropout=cfg.get("mab_dropout",0.0),
        pma_dropout=cfg.get("pma_dropout",0.0), apply_attention_on=cfg.get("apply_attention_on","edge"), layer_types=cfg["layer_types"],
        use_mlps=cfg.get("use_mlps", True), set_max_items=4096 if cfg.get("apply_attention_on","edge")=="edge" else 2048,
        regression_loss_fn=cfg.get("regression_loss_fn", cfg.get("regression_loss","mse")), early_stopping_patience=cfg.get("early_stopping_patience",30),
        optimiser_weight_decay=cfg.get("optimiser_weight_decay", cfg.get("weight_decay",1e-3)), mlp_hidden_size=cfg.get("mlp_hidden_size",128),
        mlp_type=cfg.get("mlp_type","gated_mlp"), attn_residual_dropout=cfg.get("attn_residual_dropout",0.0), norm_type=cfg.get("norm_type","LN"),
        use_bfloat16=(str(cfg.get("precision","bf16")).lower() in ("bf16","bfloat16")), num_mlp_layers=cfg.get("mlp_layers",2),
        pre_or_post=cfg.get("pre_or_post","pre"), pma_residual_dropout=cfg.get("pma_residual_dropout",0.0), use_mlp_ln=True,
        mlp_dropout=cfg.get("mlp_dropout",0.0), posenc=cfg.get("pe_types", []), output_save_dir=None, is_node_task=False,
    ).to(DEVICE)
    # 将 MAB-MLP 替换为 MoE-MLP（超参来自 MoE 配置）
    num_experts = int(dfl.get("moe_num_experts", 8))
    top_k = int(dfl.get("moe_top_k", 2))
    hidden_dim = int(cfg.get("mlp_hidden_size", 128))
    dropout = float(cfg.get("mlp_dropout", 0.0))
    replace_mab_mlps_with_moe(model, num_experts=num_experts, top_k=top_k, hidden_dim=hidden_dim, dropout=dropout)
    # 确保新替换的子模块也在同一设备上
    model.to(DEVICE)
    # 加载 MoE checkpoint
    state = torch.load(moe_ckpt_path, map_location=DEVICE)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()
    return model, cfg, tr_max_edge, tr_max_node

def predict_property(prop: str, smiles: List[str]) -> Dict[str, float]:
    model, cfg, tr_max_edge, tr_max_node = load_moe_model_and_scaler(prop)
    # 构建数据（Chemprop 风格），并写入全局 max（仅用于回退）
    max_Z = 9 if cfg.get("dataset") == "QM9" else 53
    ds = build_dataset_from_smiles(smiles, one_hot=cfg.get("one_hot", True), max_atomic_number=max_Z)
    if not ds:
        return {}
    loader = GeoLoader(ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(DEVICE.type=="cuda"))
    # 固定 num_max_items：训练期全局 max + 1，再 8 倍数对齐
    if cfg.get("apply_attention_on","edge") == "edge":
        base = int(tr_max_edge)
    else:
        base = int(tr_max_node)
    fixed_num_max = nearest_multiple_of_8(base + 1) if base > 0 else None
    # AMP
    use_autocast = (DEVICE.type=="cuda") and (str(cfg.get("precision","bf16")).lower() in ("bf16","bfloat16"))
    amp_dtype = torch.bfloat16
    preds: Dict[str, float] = {}
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(DEVICE)
            if fixed_num_max is not None:
                num_max = fixed_num_max
            else:
                # 回退：按 batch 统计并对齐（理论上不会触发）
                tmp = batch.max_edge_global if cfg.get("apply_attention_on","edge")=="edge" else batch.max_node_global
                num_max = nearest_multiple_of_8(int(torch.max(tmp).item()) + 1)
            if use_autocast:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    y = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, num_max, batch)
            else:
                y = model(batch.x, batch.edge_index, batch.batch, batch.edge_attr, num_max, batch)
            # 反标准化
            if model.scaler is not None:
                y_np = y.detach().to(torch.float32).cpu().reshape(-1,1).numpy()
                inv = model.scaler.inverse_transform(y_np).flatten()
                y = torch.from_numpy(inv)
            else:
                y = y.detach().to(torch.float32).cpu().flatten()
            # 收集
            for i, smi in enumerate(batch.smiles):
                s = smi if isinstance(smi,str) else smi.decode() if isinstance(smi,bytes) else str(smi)
                if s not in preds:
                    preds[s] = float(y[i].item())
    return preds

def read_smiles(csv_path: Path) -> List[str]:
    df = pd.read_csv(csv_path)
    col = next((c for c in ("SMILES","smiles","Smiles") if c in df.columns), None)
    if not col:
        raise ValueError("模板 CSV 缺少 SMILES 列")
    vals = df[col].astype(str).dropna().tolist()
    return list(dict.fromkeys(vals))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=str, default=str(ROOT/"dm"/"molecules_template_2.csv"))
    ap.add_argument("--json-out", type=str, default=str(ROOT/"dm"/"predict_moe.json"))
    args = ap.parse_args()

    smiles = read_smiles(Path(args.template))
    props = ["alpha","mu","gap","BP","FP","MP"]
    results: Dict[str, Dict[str, float]] = {p: predict_property(p, smiles) for p in props}

    payload = {"molecules": []}
    for smi in smiles:
        payload["molecules"].append({
            "smiles": smi,
            "alpha": results["alpha"].get(smi),
            "mu":    results["mu"].get(smi),
            "gap":   results["gap"].get(smi),
            "BP":    results["BP"].get(smi),
            "FP":    results["FP"].get(smi),
            "MP":    results["MP"].get(smi),
        })
    outp = Path(args.json_out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with outp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[MoE] Saved predictions to: {outp}")

if __name__ == "__main__":
    main()

