import os, json, torch, pandas as pd, pickle
from pathlib import Path

from tqdm import tqdm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoLoader

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as GeoLoader

# 让脚本无论从哪里运行都能找到本仓库内的模块
import sys
from pathlib import Path as _PathForSys
sys.path.append(str(_PathForSys(__file__).resolve().parents[1]))

# Project imports
from esa.models import Estimator, nearest_multiple_of_8
from data_loading.data_loading import get_dataset_train_val_test, get_max_node_edge_global
from data_loading.transforms import (
    ChempropFeatures,
    AddMaxEdge,
    AddMaxNode,
    AddMaxEdgeGlobal,
    AddMaxNodeGlobal,
    FormatSingleLabel,
)

# ===== 数据集元数据缓存 =====
# 缓存文件名常量
METADATA_CACHE_FILE = "inference_metadata_cache.pkl"

def _get_metadata_cache_path(run_dir: Path) -> Path:
    """获取元数据缓存文件路径"""
    return run_dir / METADATA_CACHE_FILE

def _save_metadata_cache(run_dir: Path, metadata: dict) -> None:
    """保存元数据缓存到磁盘"""
    cache_path = _get_metadata_cache_path(run_dir)
    with open(cache_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"[Cache] Saved metadata cache to {cache_path}")

def _load_metadata_cache(run_dir: Path) -> dict | None:
    """从磁盘加载元数据缓存，如果不存在或加载失败返回 None"""
    cache_path = _get_metadata_cache_path(run_dir)
    if not cache_path.is_file():
        return None
    try:
        with open(cache_path, 'rb') as f:
            metadata = pickle.load(f)
        print(f"[Cache] Loaded metadata from cache: {cache_path}")
        return metadata
    except Exception as e:
        print(f"[Cache] Failed to load cache {cache_path}: {e}")
        return None

def cache_key(run_dir: Path) -> str:
    return str(run_dir.resolve())

# RDKit for molecular identity de-duplication
from rdkit import Chem
from rdkit.Chem import inchi

def _mol_identity_key(smiles: str) -> str | None:
    """Return a robust identity key for a SMILES using RDKit (InChIKey if possible).
    Falls back to canonical SMILES if InChIKey is unavailable; returns None on parse fail.
    """
    try:
        s = str(smiles).strip()
        if not s:
            return None
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        # InChIKey is more robust than canonical SMILES (handles ordering)
        try:
            key = inchi.MolToInchiKey(mol)
            if key:
                return key
        except Exception:
            pass
        # Fallback to canonical SMILES
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None

def deduplicate_smiles_by_mol(smiles_list):
    """Keep only the first occurrence of molecules that are identical by RDKit identity.
    Preserves the original order in smiles_list. Entries failing RDKit parsing are
    treated as unique (keyed by their raw string).
    """
    seen = set()
    out = []
    for s in smiles_list:
        s_str = str(s).strip()
        key = _mol_identity_key(s_str)
        key = key or f"RAW::{s_str}"
        if key in seen:
            continue
        seen.add(key)
        out.append(s_str)
    return out


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 固定推理批大小（代码内设置，不使用 config 的 batch_size，也不读环境变量）
INFER_BS_FIXED = 16  # 显存紧张可改成 32/16/8；显存充裕可增大

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_ori"
RUNS2=ROOT / "runs_ori_clean"
DATA_BPMPFP = ROOT / "datasets" / "bp_mp_fp"

PROP_TO_RUN = {
    "MP": RUNS2 / "mp_baseline",
    "BP": RUNS2 / "bp_baseline",
    "FP": RUNS2 / "fp_baseline",
    "alpha": RUNS / "qm9_alpha_baseline",
    "mu": RUNS / "qm9_mu_baseline",
    "gap": RUNS / "qm9_gap_baseline",
    "homo": RUNS / "qm9_homo_baseline",
    "lumo": RUNS / "qm9_lumo_baseline",
}
CSV_COLS = {"MP": (DATA_BPMPFP/"MP_clean.csv", "MeltingPoint"),
            "BP": (DATA_BPMPFP/"BP_clean.csv", "BoilingPoint"),
            "FP": (DATA_BPMPFP/"FP_clean.csv", "FlashPoint")}

def _read_bpmpfp_sets():
    smiles_sets = {}
    values = {}
    for prop, (path, col) in CSV_COLS.items():
        if path.is_file():
            df = pd.read_csv(path)
            df = df.dropna(subset=["SMILES"])  # keep NaN targets to unify set
            smiles_sets[prop] = set(df["SMILES"].astype(str).tolist())
            if col in df.columns:
                vmap = df.dropna(subset=[col]).set_index("SMILES")[col].to_dict()
            else:
                vmap = {}
            values[prop] = vmap
        else:
            smiles_sets[prop], values[prop] = set(), {}
    return smiles_sets, values

def _read_qm9_sets():
    """
    收集 QM9 数据集的“实测/真值”与 SMILES。包含 alpha, mu, gap, homo, lumo。
    注意：这里不做任何特征与变换，只读取已处理的数据文件，避免 Transform 报错。
    """
    from data_loading.pyg_molecular_datasets.qm9 import QM9 as CustomQM9
    from data_loading.data_loading import QM9_TARGETS

    qm9_dir = str(ROOT / "datasets" / "QM9")
    dataset = CustomQM9(root=qm9_dir)

    qm9_props = ["alpha", "mu", "gap", "homo", "lumo"]
    smiles_sets = {p: set() for p in qm9_props}
    values = {p: {} for p in qm9_props}

    for data in dataset:
        smi = str(data.smiles)
        # data.y 形状通常为 [1, 19] 或 [19]
        y_vec = data.y
        if y_vec.ndim == 2:
            y_vec = y_vec.squeeze(0)
        for p in qm9_props:
            tid = QM9_TARGETS.index(p)
            yv = float(y_vec[tid].item())
            smiles_sets[p].add(smi)
            values[p][smi] = yv

    return smiles_sets, values

# 已测量值的缓存路径
MEASURED_VALUES_CACHE = ROOT / "dm" / "measured_values_cache.pkl"

def read_measured_sets():
    """读取已测量的属性值，优先使用缓存以避免每次都遍历数据集。"""
    # 尝试从缓存加载
    if MEASURED_VALUES_CACHE.is_file():
        try:
            with open(MEASURED_VALUES_CACHE, 'rb') as f:
                cache = pickle.load(f)
            print(f"[Cache] Loaded measured values from cache: {MEASURED_VALUES_CACHE}")
            return cache["union"], cache["values"]
        except Exception as e:
            print(f"[Cache] Failed to load measured values cache: {e}")

    # 缓存不存在，从数据集读取
    print("[Cache] Building measured values cache (this may take a while)...")
    bp_sets, bp_vals = _read_bpmpfp_sets()
    qm9_sets, qm9_vals = _read_qm9_sets()
    # Union of all smiles across BP/MP/FP and QM9 props
    union = set()
    for s in list(bp_sets.values()) + list(qm9_sets.values()):
        union |= s
    # Merge maps
    values = {}
    values.update({k: bp_vals.get(k, {}) for k in ["MP","BP","FP"]})
    values.update({k: qm9_vals.get(k, {}) for k in ["alpha","mu","gap","homo","lumo"]})

    # 保存缓存
    try:
        with open(MEASURED_VALUES_CACHE, 'wb') as f:
            pickle.dump({"union": union, "values": values}, f)
        print(f"[Cache] Saved measured values cache to {MEASURED_VALUES_CACHE}")
    except Exception as e:
        print(f"[Cache] Failed to save measured values cache: {e}")

    return union, values

def build_dataset_from_smiles(smiles_list, one_hot=True, max_atomic_number=53):
    pre = [AddMaxEdge(), AddMaxNode()]
    feat = ChempropFeatures(one_hot=one_hot, max_atomic_number=max_atomic_number)
    ds = []
    for smi in smiles_list:
        d = Data(smiles=str(smi), y=torch.tensor(0.0))
        d = feat(d)
        if d is None:
            continue
        for t in pre:
            d = t(d)
            if d is None:
                break
        if d is not None:
            d = FormatSingleLabel()(d)
            ds.append(d)
    if not ds:
        return []
    max_edge, max_node = get_max_node_edge_global(ds)
    g = [AddMaxEdgeGlobal(max_edge), AddMaxNodeGlobal(max_node)]

    ds = [g[0](g[1](d)) for d in ds]
    return ds


def _extract_metadata_from_dataset(cfg: dict) -> dict:
    """
    从数据集中提取推理所需的元数据（特征维度、scaler、全局最大边/节点数）。
    这个函数只在缓存不存在时调用，会加载整个数据集。
    """
    print(f"[Cache] Extracting metadata from dataset (this may take a while)...")
    train, _, _, _, _, scaler = get_dataset_train_val_test(
        dataset=cfg["dataset"],
        dataset_dir=cfg["dataset_download_dir"],
        one_hot=cfg.get("one_hot", True),
        target_name=cfg.get("target_name"),
        pe_types=cfg.get("pe_types", []),
    )
    sample = train[0]
    metadata = {
        "num_features": sample.x.shape[-1],
        "edge_dim": sample.edge_attr.shape[-1] if getattr(sample, "edge_attr", None) is not None else None,
        "train_global_max_edge": int(getattr(sample, "max_edge_global", 0)),
        "train_global_max_node": int(getattr(sample, "max_node_global", 0)),
        "scaler": scaler,
    }
    return metadata

def load_model_and_scaler(run_dir: Path, force_regenerate_cache: bool = False):
    """
    加载模型和 scaler，优先使用缓存的元数据以避免重复加载数据集。

    Args:
        run_dir: 模型运行目录的路径
        force_regenerate_cache: 如果为 True，强制重新生成缓存

    Returns:
        (model, cfg, train_global_max_edge, train_global_max_node)
    """
    cfg = json.load(open(run_dir/"baseline_config.json", "r"))
    ckpt = (run_dir/"best_ckpt_path.txt").read_text().strip()

    # 尝试从缓存加载元数据
    metadata = None
    if not force_regenerate_cache:
        metadata = _load_metadata_cache(run_dir)

    # 如果缓存不存在或加载失败，从数据集提取并保存缓存
    if metadata is None:
        metadata = _extract_metadata_from_dataset(cfg)
        _save_metadata_cache(run_dir, metadata)

    num_features = metadata["num_features"]
    edge_dim = metadata["edge_dim"]
    train_global_max_edge = metadata["train_global_max_edge"]
    train_global_max_node = metadata["train_global_max_node"]
    scaler = metadata["scaler"]

    # Match training script behaviour: a large fixed cap for set size depending on attention location
    set_max_items = 4096 if cfg.get("apply_attention_on","edge")=="edge" else 2048
    args = dict(
        task_type="regression",
        num_features=num_features,
        graph_dim=cfg["graph_dim"],
        edge_dim=edge_dim,
        batch_size=cfg.get("batch_size", 128),
        lr=cfg.get("lr", 1e-4),
        linear_output_size=1,
        scaler=scaler,
        monitor_loss_name=cfg.get("monitor", "val_loss"),
        xformers_or_torch_attn=cfg.get("xformers_or_torch_attn", "torch"),
        hidden_dims=cfg["hidden_dims"],
        num_heads=cfg["num_heads"],
        sab_dropout=cfg.get("sab_dropout", 0.0),
        mab_dropout=cfg.get("mab_dropout", 0.0),
        pma_dropout=cfg.get("pma_dropout", 0.0),
        apply_attention_on=cfg.get("apply_attention_on", "edge"),
        layer_types=cfg["layer_types"],
        use_mlps=cfg.get("use_mlps", True),
        set_max_items=int(set_max_items),
        regression_loss_fn=cfg.get("regression_loss_fn", "mse"),
        early_stopping_patience=cfg.get("early_stopping_patience", 30),
        optimiser_weight_decay=cfg.get("optimiser_weight_decay", 1e-3),
        mlp_hidden_size=cfg.get("mlp_hidden_size", 128),
        mlp_type=cfg.get("mlp_type", "gated_mlp"),
        attn_residual_dropout=cfg.get("attn_residual_dropout", 0.0),
        norm_type=cfg.get("norm_type", "LN"),
        triu_attn_mask=False,
        output_save_dir=None,
        use_bfloat16=(cfg.get("precision", "bf16") in ["bf16", True]),
        is_node_task=False,
        train_mask=None, val_mask=None, test_mask=None,
        posenc=cfg.get("pe_types", []),
        num_mlp_layers=cfg.get("mlp_layers", 2),
        pre_or_post=cfg.get("pre_or_post", "pre"),
        pma_residual_dropout=cfg.get("pma_residual_dropout", 0.0),
        use_mlp_ln=(cfg.get("use_mlp_ln", "yes")=="yes"),
        mlp_dropout=cfg.get("mlp_dropout", 0.0),
    )
    model = Estimator(**args).to(DEVICE)
    state = torch.load(ckpt, map_location=DEVICE)
    key = "state_dict" if isinstance(state, dict) and "state_dict" in state else None
    sd = state[key] if key else state
    model.load_state_dict(sd, strict=False)
    model.eval()
    # Return training-time global max to be used as a fixed num_max_items during inference (for QM9)
    return model, cfg, train_global_max_edge, train_global_max_node

def predict_property(prop_name: str, smiles_list, measured_map, model_bundle=None):
    """仅对缺失该属性的分子做预测，大幅减少计算量，并提高推理 batch 大小。"""
    run_dir = PROP_TO_RUN[prop_name]
    if model_bundle is None:
        model_bundle = load_model_and_scaler(run_dir)
    model, cfg, tr_max_edge, tr_max_node = model_bundle

    # 只预测缺失该属性的 SMILES，已实测的直接复用
    targets = [s for s in smiles_list if s not in measured_map]
    if len(targets) == 0:
        return dict(measured_map)

    # RDKit 去重：保留首次出现的“同一分子”，减少重复计算
    targets_dedup = deduplicate_smiles_by_mol(targets)
    if len(targets_dedup) < len(targets):
        print(f"[{prop_name}] RDKit dedup: {len(targets)} -> {len(targets_dedup)} (kept first occurrences)")
    targets = targets_dedup

    max_Z = 9 if cfg.get("dataset") == "QM9" else 53
    ds = build_dataset_from_smiles(targets, one_hot=cfg.get("one_hot", True), max_atomic_number=max_Z)
    if not ds:
        return dict(measured_map)

    # 推理批大小：GPU 上尽量大，CPU 上适当增大
    # 使用代码内固定批大小（不读 config，不读环境变量）
    infer_bs = int(INFER_BS_FIXED)
    print(f"[{prop_name}] Using infer_bs={infer_bs} (fixed), targets={len(targets)}, device={DEVICE}")

    loader = GeoLoader(ds, batch_size=infer_bs, shuffle=False,
                       num_workers=0, pin_memory=(DEVICE == "cuda"))

    preds = {}
    # Use AMP only if the run used bf16 in training; otherwise, stick to full precision
    use_autocast = (DEVICE == "cuda") and (str(cfg.get("precision", "bf16")).lower() in ("bf16", "bfloat16"))
    amp_dtype = torch.bfloat16

    # Fixed num_max_items per validation/inference run, matching training-time behaviour
    if cfg.get("apply_attention_on", "edge") == "edge":
        base = int(tr_max_edge) if tr_max_edge and tr_max_edge > 0 else 0
    else:
        base = int(tr_max_node) if tr_max_node and tr_max_node > 0 else 0
    fixed_num_max = nearest_multiple_of_8(base + 1) if base > 0 else None

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Predict {prop_name}"):
            batch = batch.to(DEVICE)
            # Determine num_max_items matching training behaviour:
            # Prefer training-time global max (dataset-level) but ensure it is not smaller than current batch need
            tmp = batch.max_edge_global if cfg.get("apply_attention_on","edge")=="edge" else batch.max_node_global
            cur = int(torch.max(tmp).item()) + 1
            cur = nearest_multiple_of_8(cur)
            if fixed_num_max is not None:
                num_max = max(fixed_num_max, cur)
            else:
                num_max = cur
            # 直接 forward，避免计算 loss 的额外开销
            if use_autocast:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    yhat = model.forward(batch.x, batch.edge_index, batch.batch,
                                         edge_attr=batch.edge_attr, num_max_items=num_max, batch=batch)
            else:
                yhat = model.forward(batch.x, batch.edge_index, batch.batch,
                                     edge_attr=batch.edge_attr, num_max_items=num_max, batch=batch)
            # Inverse scale — make sure dtype is float32 before passing to sklearn
            if model.scaler is not None:
                y_np = yhat.detach().to(torch.float32).cpu().reshape(-1, 1).numpy()
                inv = model.scaler.inverse_transform(y_np)
                yhat = torch.from_numpy(inv).flatten()
            else:
                yhat = yhat.detach().to(torch.float32).cpu().flatten()
            # Map back to smiles order inside the batch
            for i, smi in enumerate(batch.smiles):
                smi_str = smi if isinstance(smi, str) else smi.decode() if isinstance(smi, bytes) else str(smi)
                if smi_str not in preds:
                    preds[smi_str] = float(yhat[i].item())

    # 合并实测与预测
    out = dict(measured_map)
    for smi in targets:
        if smi in preds:
            out[smi] = preds[smi]
    return out

def main():
    # 1) 收集 QM9 分子 + 其 alpha/mu/gap 实测
    qm9_sets, qm9_vals = _read_qm9_sets()
    qm9_smiles = set()
    for s in qm9_sets.values():
        qm9_smiles |= s

    # 2) 收集 BP/FP/MP 分子 + 各自实测
    bp_sets, bp_vals = _read_bpmpfp_sets()
    bp_smiles = bp_sets.get("BP", set())
    fp_smiles = bp_sets.get("FP", set())
    mp_smiles = bp_sets.get("MP", set())

    # 初始化属性字典（优先放入实测值）
    alpha_map = dict(qm9_vals.get("alpha", {}))
    mu_map    = dict(qm9_vals.get("mu", {}))
    gap_map   = dict(qm9_vals.get("gap", {}))
    homo_map  = dict(qm9_vals.get("homo", {}))
    lumo_map  = dict(qm9_vals.get("lumo", {}))
    BP_map    = dict(bp_vals.get("BP", {}))
    FP_map    = dict(bp_vals.get("FP", {}))
    MP_map    = dict(bp_vals.get("MP", {}))

    # —— 流程 1：QM9 分子，用 BP/FP/MP 模型预测 ——
    print(f"Step 1/4: Predict BP/FP/MP for {len(qm9_smiles)} QM9 molecules...")
    BP_qm9 = predict_property("BP", list(qm9_smiles), BP_map)
    FP_qm9 = predict_property("FP", list(qm9_smiles), FP_map)
    MP_qm9 = predict_property("MP", list(qm9_smiles), MP_map)
    BP_map.update({k: v for k, v in BP_qm9.items() if k in qm9_smiles})
    FP_map.update({k: v for k, v in FP_qm9.items() if k in qm9_smiles})
    MP_map.update({k: v for k, v in MP_qm9.items() if k in qm9_smiles})

    # —— 流程 2：BP 分子，用 alpha/mu/gap/homo/lumo/FP/MP 预测 ——
    print(f"Step 2/4: Predict alpha/mu/gap/homo/lumo/FP/MP for {len(bp_smiles)} BP molecules...")
    alpha_bp = predict_property("alpha", list(bp_smiles), alpha_map)
    mu_bp    = predict_property("mu",    list(bp_smiles), mu_map)
    gap_bp   = predict_property("gap",   list(bp_smiles), gap_map)
    homo_bp  = predict_property("homo",  list(bp_smiles), homo_map)
    lumo_bp  = predict_property("lumo",  list(bp_smiles), lumo_map)
    FP_bp    = predict_property("FP",    list(bp_smiles), FP_map)
    MP_bp    = predict_property("MP",    list(bp_smiles), MP_map)
    alpha_map.update({k: v for k, v in alpha_bp.items() if k in bp_smiles})
    mu_map.update({k: v for k, v in mu_bp.items() if k in bp_smiles})
    gap_map.update({k: v for k, v in gap_bp.items() if k in bp_smiles})
    homo_map.update({k: v for k, v in homo_bp.items() if k in bp_smiles})
    lumo_map.update({k: v for k, v in lumo_bp.items() if k in bp_smiles})
    FP_map.update({k: v for k, v in FP_bp.items() if k in bp_smiles})
    MP_map.update({k: v for k, v in MP_bp.items() if k in bp_smiles})

    # —— 流程 3：FP 分子，用 alpha/mu/gap/homo/lumo/BP/MP 预测 ——
    print(f"Step 3/4: Predict alpha/mu/gap/homo/lumo/BP/MP for {len(fp_smiles)} FP molecules...")
    alpha_fp = predict_property("alpha", list(fp_smiles), alpha_map)
    mu_fp    = predict_property("mu",    list(fp_smiles), mu_map)
    gap_fp   = predict_property("gap",   list(fp_smiles), gap_map)
    homo_fp  = predict_property("homo",  list(fp_smiles), homo_map)
    lumo_fp  = predict_property("lumo",  list(fp_smiles), lumo_map)
    BP_fp    = predict_property("BP",    list(fp_smiles), BP_map)
    MP_fp    = predict_property("MP",    list(fp_smiles), MP_map)
    alpha_map.update({k: v for k, v in alpha_fp.items() if k in fp_smiles})
    mu_map.update({k: v for k, v in mu_fp.items() if k in fp_smiles})
    gap_map.update({k: v for k, v in gap_fp.items() if k in fp_smiles})
    homo_map.update({k: v for k, v in homo_fp.items() if k in fp_smiles})
    lumo_map.update({k: v for k, v in lumo_fp.items() if k in fp_smiles})
    BP_map.update({k: v for k, v in BP_fp.items() if k in fp_smiles})
    MP_map.update({k: v for k, v in MP_fp.items() if k in fp_smiles})

    # —— 流程 4：MP 分子，用 alpha/mu/gap/homo/lumo/BP/FP 预测 ——
    print(f"Step 4/4: Predict alpha/mu/gap/homo/lumo/BP/FP for {len(mp_smiles)} MP molecules...")
    alpha_mp = predict_property("alpha", list(mp_smiles), alpha_map)
    mu_mp    = predict_property("mu",    list(mp_smiles), mu_map)
    gap_mp   = predict_property("gap",   list(mp_smiles), gap_map)
    homo_mp  = predict_property("homo",  list(mp_smiles), homo_map)
    lumo_mp  = predict_property("lumo",  list(mp_smiles), lumo_map)
    BP_mp    = predict_property("BP",    list(mp_smiles), BP_map)
    FP_mp    = predict_property("FP",    list(mp_smiles), FP_map)
    alpha_map.update({k: v for k, v in alpha_mp.items() if k in mp_smiles})
    mu_map.update({k: v for k, v in mu_mp.items() if k in mp_smiles})
    gap_map.update({k: v for k, v in gap_mp.items() if k in mp_smiles})
    homo_map.update({k: v for k, v in homo_mp.items() if k in mp_smiles})
    lumo_map.update({k: v for k, v in lumo_mp.items() if k in mp_smiles})
    BP_map.update({k: v for k, v in BP_mp.items() if k in mp_smiles})
    FP_map.update({k: v for k, v in FP_mp.items() if k in mp_smiles})

    # 汇总所有分子并导出
    all_smiles = sorted(list(qm9_smiles | bp_smiles | fp_smiles | mp_smiles))
    df = pd.DataFrame({
        "SMILES": all_smiles,
        "alpha": [alpha_map.get(s) for s in all_smiles],
        "mu":    [mu_map.get(s) for s in all_smiles],
        "gap":   [gap_map.get(s) for s in all_smiles],
        "homo":  [homo_map.get(s) for s in all_smiles],
        "lumo":  [lumo_map.get(s) for s in all_smiles],
        "BP":    [BP_map.get(s) for s in all_smiles],
        "FP":    [FP_map.get(s) for s in all_smiles],
        "MP":    [MP_map.get(s) for s in all_smiles],
    })

    out_path = ROOT/"dm"/"predictions_all_properties.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")
    print("中文提示：结果已保存到上述路径（SMILES, alpha, mu, gap, homo, lumo, BP, FP, MP 列）。")

if __name__ == "__main__":
    main()

