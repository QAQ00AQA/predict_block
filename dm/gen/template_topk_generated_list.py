# -*- coding: utf-8 -*-
"""
读取合并表 kmeans_clusters_with_template2_plus_generated.csv，
对每个 template2 分子，在属性空间（alpha, mu, homo, lumo, BP, FP, MP）上
寻找最近的 Top-K 生成分子（source=generated），并输出聚合后的 3 列 CSV：
  1) template_name  模板分子名称（若无，则回退为其 SMILES）
  2) template_smiles 模板分子 SMILES
  3) topk_generated_smiles  该模板 Top-K 内所有“生成分子”的 SMILES，以分号分隔；若没有则留空

用法示例：
  python dm/gen/template_topk_generated_list.py \
    --combined dm/kmeans_clusters_with_template2_plus_generated.csv \
    --template dm/molecules_template_2.csv \
    --out dm/gen/template_topk_generated_list.csv \
    --topk 10 --scaler minmax
"""
from __future__ import annotations
import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neighbors import NearestNeighbors

PROP = ["alpha", "mu", "homo", "lumo", "BP", "FP", "MP"]


def read_combined(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到合并表：{path}")
    df = pd.read_csv(path, low_memory=False)
    if "SMILES" not in df.columns:
        raise ValueError("合并表缺少 SMILES 列")
    for c in PROP:
        if c not in df.columns:
            df[c] = np.nan
    if "Name" not in df.columns:
        df["Name"] = df["SMILES"]
    if "source" not in df.columns:
        df["source"] = "existing"
    # 清洗（不在此处丢弃缺失，避免模板因缺少 homo/lumo 被提前过滤）
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    df["Name"] = df["Name"].astype(str).str.strip()
    return df.reset_index(drop=True)


def read_template(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到模板 CSV：{path}")
    tdf = pd.read_csv(path)
    smi_col = next((c for c in ("SMILES", "smiles", "Smiles") if c in tdf.columns), None)
    if smi_col is None:
        raise ValueError("模板 CSV 缺少 SMILES 列")
    name_candidates = ("template_name","molecule_id","Name","name","Molecule","molecule","Title","title","ID","id")
    name_col = next((c for c in name_candidates if c in tdf.columns), None)
    out = pd.DataFrame({"SMILES": tdf[smi_col].astype(str).str.strip()})
    if name_col is not None:
        name = tdf[name_col].astype(str).str.strip()
        # 把 'nan'/'NaN'/空/None 等都回退为 SMILES
        name = name.replace({"nan": np.nan, "NaN": np.nan, "NAN": np.nan, "None": np.nan, "NULL": np.nan, "null": np.nan, "": np.nan})
        out["Name"] = name.fillna(out["SMILES"])
    else:
        out["Name"] = out["SMILES"]
    return out.dropna(subset=["SMILES"]).drop_duplicates("SMILES").reset_index(drop=True)


def aggregate_topk_generated(df_all: pd.DataFrame, templates: pd.DataFrame, topk: int, scaler: str) -> pd.DataFrame:
    # 剔除：模板分子在合并表中若出现多条，仅保留 source=="template2" 的那一条
    templ_set = set(templates["SMILES"].astype(str))
    if len(templ_set) > 0 and "source" in df_all.columns:
        src_series = df_all.get("source", "existing").astype(str)
        is_templ_smiles = df_all["SMILES"].astype(str).isin(templ_set)
        keep_mask = (~is_templ_smiles) | (src_series.eq("template2"))
        removed = int((~keep_mask).sum())
        if removed > 0:
            print(f"[Info] Remove {removed} duplicate rows for template SMILES (keep source=template2 only)")
        df_all = df_all.loc[keep_mask].reset_index(drop=True)

    # 仅保留 6 维完整样本
    D = df_all.dropna(subset=PROP).copy()
    D["SMILES"] = D["SMILES"].astype(str)

    # 模板必须在 D 中出现（属性齐全）；若 D 中同一 SMILES 有重复，只取第一条以避免重复输出
    TPL = D[D["SMILES"].isin(set(templates["SMILES"]))].drop_duplicates("SMILES", keep="first").copy()

    # 归一化器
    Scaler = MinMaxScaler if scaler == "minmax" else StandardScaler
    s = Scaler().fit(D[PROP].values)

    # 最近邻在“全部样本”上检索，然后从前 k 个里筛出 generated
    X_all = s.transform(D[PROP].values)
    k_eff = min(topk + 1, len(D))  # +1 便于排除自身
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(X_all)

    records = []
    for _, row in TPL.iterrows():
        x = s.transform(row[PROP].values.reshape(1, -1))
        _, idx = nn.kneighbors(x, return_distance=True)
        idx = idx[0].tolist()
        # 排除自身（同 SMILES 的第一条）
        neigh_idx = []
        for j in idx:
            if D.iloc[j]["SMILES"] == row["SMILES"]:
                continue
            neigh_idx.append(j)
            if len(neigh_idx) >= topk:
                break
        # 在这 topk 个邻居中，筛出 source==generated 的分子
        gen_list = [D.iloc[j]["SMILES"] for j in neigh_idx if str(D.iloc[j]["source"]) == "generated"]
        agg = ";".join(gen_list) if len(gen_list) > 0 else ""
        records.append({
            "template_name": row.get("Name", row["SMILES"]),
            "template_smiles": row["SMILES"],
            "topk_generated_smiles": agg,
        })

    # 对于不在 D 中的模板（可能缺属性），也要输出空行
    missing = set(templates["SMILES"]) - set(TPL["SMILES"]) if len(TPL) != len(templates) else set()
    for smi in missing:
        name = templates.loc[templates["SMILES"].eq(smi), "Name"].iloc[0]
        records.append({
            "template_name": name,
            "template_smiles": smi,
            "topk_generated_smiles": "",
        })

    out_df = pd.DataFrame(records)
    # 按模板出现顺序排序
    order = {s:i for i,s in enumerate(templates["SMILES"].tolist())}
    out_df.sort_values(by=["template_smiles"], key=lambda s: s.map(order), inplace=True)
    out_df.reset_index(drop=True, inplace=True)
    return out_df


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Aggregate template -> topK generated smiles")
    ap.add_argument("--combined", type=str, default=os.path.join("dm","kmeans_clusters_with_template2_plus_generated.csv"))
    ap.add_argument("--template", type=str, default=os.path.join("dm","molecules_template_2.csv"))
    ap.add_argument("--out", type=str, default=os.path.join("dm","gen","template_topk_generated_list.csv"))
    ap.add_argument("--topk", type=int, default=150)
    ap.add_argument("--scaler", type=str, choices=["minmax","standard"], default="minmax")
    return ap.parse_args()


def main():
    args = parse_args()
    df = read_combined(args.combined)
    tpl = read_template(args.template)
    out = aggregate_topk_generated(df, tpl, topk=args.topk, scaler=args.scaler)
    Path(os.path.dirname(args.out)).mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"已写出：{args.out}；共 {len(out)} 行")


if __name__ == "__main__":
    main()

