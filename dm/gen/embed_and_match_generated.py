# -*- coding: utf-8 -*-
"""
将 dm/gen/generated_smiles_neutral.txt 中生成分子批量预测 7 个性质（alpha, mu, homo, lumo, BP, FP, MP），
把生成分子嵌入 dm/kmeans_clusters_with_template2.csv，并找出每个模板分子最近的 Top-K 生成分子。

用法示例：
  python dm/gen/embed_and_match_generated.py \
    --smiles dm/gen/generated_smiles_neutral.txt \
    --combined dm/kmeans_clusters_with_template2.csv \
    --template dm/molecules_template_2.csv \
    --out-combined dm/kmeans_clusters_with_template2_plus_generated.csv \
    --out-neighbors dm/gen/template_to_topk_generated.csv \
    --topk 10 --scaler minmax

依赖：pandas, numpy, scikit-learn；模型需已训练并位于 runs_ori 目录下（与 predict_missing_properties 脚本一致）。
"""
from __future__ import annotations
import os, sys, argparse
import pandas as pd
import numpy as np
from pathlib import Path

# 让脚本能导入仓库内模块
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from dm.predict_missing_properties import predict_property  # 复用统一预测
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neighbors import NearestNeighbors

PROP_COLS = ["alpha", "mu", "homo", "lumo", "BP", "FP", "MP"]


def read_smiles_list(txt_path: str) -> list[str]:
    lines = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for s in f:
            s = s.strip()
            if s:
                lines.append(s)
    # 去重保持顺序
    return list(dict.fromkeys(lines))


def predict_for_smiles(smiles: list[str]) -> pd.DataFrame:
    """对给定 SMILES 列表预测性质（alpha, mu, homo, lumo, BP, FP, MP）。返回含 SMILES + 7 列的 DataFrame。"""
    out = {"SMILES": smiles}
    for prop in PROP_COLS:
        m = predict_property(prop, smiles, measured_map={})
        out[prop] = [m.get(s, np.nan) for s in smiles]
    df = pd.DataFrame(out).dropna(subset=PROP_COLS)
    return df


def load_combined(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到合并 CSV：{path}")
    df = pd.read_csv(path, low_memory=False)
    if "SMILES" not in df.columns:
        raise ValueError("合并 CSV 缺少 SMILES 列")
    # 兜底所需列
    for c in PROP_COLS:
        if c not in df.columns:
            df[c] = np.nan
    if "source" not in df.columns:
        df["source"] = "existing"
    if "cluster" not in df.columns:
        df["cluster"] = -1
    return df


def merge_generated_to_combined(df_comb: pd.DataFrame, df_gen: pd.DataFrame) -> pd.DataFrame:
    df_gen = df_gen.copy()
    df_gen["source"] = "generated"
    df_gen["cluster"] = -1
    # 仅追加不存在于合并表中的 SMILES
    exist = set(df_comb["SMILES"].astype(str))
    df_gen = df_gen[~df_gen["SMILES"].astype(str).isin(exist)].reset_index(drop=True)
    merged = pd.concat([df_comb, df_gen], ignore_index=True)
    return merged


def find_topk_generated_for_templates(df_all: pd.DataFrame, template_csv: str, scaler: str, topk: int) -> pd.DataFrame:
    """在属性空间（alpha, mu, homo, lumo, BP, FP, MP）中，对每个模板分子找 Top-K 生成分子。返回长表。"""
    # 模板集
    tdf = pd.read_csv(template_csv)
    smiles_col = next((c for c in ["SMILES", "smiles", "Smiles"] if c in tdf.columns), None)
    if smiles_col is None:
        raise ValueError("模板 CSV 缺少 SMILES 列")
    name_col = next((c for c in ["Name", "name", "Molecule", "molecule", "Title", "title", "molecule_id", "ID", "id"] if c in tdf.columns), None)
    T = pd.DataFrame({
        "SMILES": tdf[smiles_col].astype(str),
        "Name": tdf[name_col].astype(str) if name_col is not None else tdf[smiles_col].astype(str),
    }).dropna(subset=["SMILES"]).drop_duplicates("SMILES")

    # 仅保留属性齐全的样本（alpha, mu, homo, lumo, BP, FP, MP）
    D = df_all.dropna(subset=PROP_COLS).copy()
    D["SMILES"] = D["SMILES"].astype(str)

    # 划分模板/生成子集
    gen = D[D["source"].astype(str).eq("generated")].reset_index(drop=True)
    if len(gen) == 0:
        raise ValueError("没有可用的生成分子（source=generated）")
    # 模板必须能在 D 中找到（属性齐全）
    tpl = D[D["SMILES"].isin(set(T["SMILES"]))].copy()
    if len(tpl) == 0:
        raise ValueError("在合并表中找不到模板分子所需属性（alpha, mu, homo, lumo, BP, FP, MP），请先补齐或检查 SMILES 一致性")

    X_all = D[PROP_COLS].values
    Scaler = MinMaxScaler if scaler == "minmax" else StandardScaler
    s = Scaler().fit(X_all)
    X_gen = s.transform(gen[PROP_COLS].values)

    # 为每个模板计算到生成集合的近邻
    nbrs = NearestNeighbors(n_neighbors=min(topk, len(gen)), metric="euclidean")
    nbrs.fit(X_gen)

    recs = []
    for _, row in tpl.iterrows():
        x = row[PROP_COLS].values.reshape(1, -1)
        x = s.transform(x)
        d, idx = nbrs.kneighbors(x, return_distance=True)
        idx = idx[0].tolist(); d = d[0].tolist()
        for rnk, (j, dist) in enumerate(zip(idx, d), 1):
            g = gen.iloc[j]
            recs.append({
                "template_name": row.get("Name", row["SMILES"]),
                "template_smiles": row["SMILES"],
                "rank": rnk,
                "gen_smiles": g["SMILES"],
                **{p: g[p] for p in PROP_COLS},
                "distance": float(dist),
            })
    return pd.DataFrame(recs)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Embed generated molecules and match nearest to templates")
    ap.add_argument("--smiles", type=str, default=str(ROOT/"dm/gen/generated_smiles_neutral.txt"))
    ap.add_argument("--combined", type=str, default=str(ROOT/"dm/kmeans_clusters_with_template2.csv"))
    ap.add_argument("--template", type=str, default=str(ROOT/"dm/molecules_template_2.csv"))
    ap.add_argument("--out-combined", type=str, default=str(ROOT/"dm/kmeans_clusters_with_template2_plus_generated.csv"))
    ap.add_argument("--out-neighbors", type=str, default=str(ROOT/"dm/gen/template_to_topk_generated.csv"))
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--scaler", type=str, choices=["minmax", "standard"], default="minmax")
    return ap.parse_args()


def main():
    args = parse_args()
    smiles = read_smiles_list(args.smiles)
    if len(smiles) == 0:
        raise ValueError("生成 SMILES 列表为空")
    print(f"读取生成分子：{len(smiles)} 条（去重后）")

    df_pred = predict_for_smiles(smiles)
    print(f"成功预测：{len(df_pred)} 条（属性齐全）")

    df_comb = load_combined(args.combined)
    merged = merge_generated_to_combined(df_comb, df_pred)
    Path(os.path.dirname(args.out_combined)).mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out_combined, index=False)
    print(f"已写出合并 CSV（含生成分子）：{args.out_combined}；总行数={len(merged)}")

    df_topk = find_topk_generated_for_templates(merged, args.template, args.scaler, args.topk)
    Path(os.path.dirname(args.out_neighbors)).mkdir(parents=True, exist_ok=True)
    df_topk.to_csv(args.out_neighbors, index=False)
    print(f"已写出每个模板最近的 Top-{args.topk} 生成分子：{args.out_neighbors}")


if __name__ == "__main__":
    main()

