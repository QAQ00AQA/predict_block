# -*- coding: utf-8 -*-
"""根据 knn_top10_neighbors.csv 为指定中心分子导出邻居列表，并确保邻居与中心分子不是同一分子。

导出列名：molecule_id,smiles
  例如：EC_n1,<第 1 名邻居 SMILES>
         EC_n2,<第 2 名邻居 SMILES>
"""
from __future__ import annotations
import argparse
import os
import pandas as pd
from rdkit import Chem


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Export neighbors for selected template")
    ap.add_argument("--knn-csv", type=str, default=os.path.join("dm", "plots", "knn_neighbors.csv"))
    ap.add_argument("--template", type=str, default=os.path.join("dm", "molecules_template_2.csv"),
                    help="模板分子列表（用于排除所有模板分子，包括中心自身）")
    ap.add_argument("--center", type=str,
                    help="中心分子名称（来自 knn_top10_neighbors.csv 的 center_name 列）。可多次指定。"
                    " 若不指定则交互式选择。")
    ap.add_argument("--output", type=str, default=os.path.join("dm", "plots", "ori_top30_neighbors_EC1.csv"))
    ap.add_argument("--topk", type=int, default=30, help="导出的邻居数量（默认 10）")
    return ap.parse_args()


def choose_center_interactively(options: list[str]) -> str:
    print("请选择中心分子：")
    for idx, name in enumerate(options, start=1):
        print(f"  {idx}. {name}")
    while True:
        try:
            sel = int(input("输入编号: "))
            if 1 <= sel <= len(options):
                return options[sel - 1]
        except Exception:
            pass
        print("无效输入，请重新选择。")


def canonical_smiles(smi: str) -> str | None:
    if not smi or not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def load_template_smiles(template_csv: str) -> set[str]:
    smiles_set = set()
    if not template_csv or not os.path.isfile(template_csv):
        return smiles_set
    tdf = pd.read_csv(template_csv)
    smi_col = None
    for col in ("SMILES", "smiles", "Smiles"):
        if col in tdf.columns:
            smi_col = col
            break
    if smi_col is None:
        return smiles_set
    for smi in tdf[smi_col].dropna().astype(str):
        can = canonical_smiles(smi.strip())
        if can:
            smiles_set.add(can)
    return smiles_set


def export_neighbors(knn_csv: str, centers: list[str], output: str, topk: int, template_csv: str):
    if not os.path.isfile(knn_csv):
        raise FileNotFoundError(f"找不到 knn CSV：{knn_csv}")
    df = pd.read_csv(knn_csv)
    if "center_name" not in df.columns:
        raise ValueError("knn CSV 缺少 center_name 列")
    neighbor_cols = [c for c in df.columns if c.startswith("neighbor_")]
    if not neighbor_cols:
        raise ValueError("knn CSV 缺少 neighbor_* 列")
    neighbor_cols = neighbor_cols[:topk]

    template_smiles = load_template_smiles(template_csv)

    records = []
    for center in centers:
        row = df[df["center_name"].astype(str) == center]
        if row.empty:
            print(f"警告：未找到中心 {center}，跳过。")
            continue
        row = row.iloc[0]
        center_smi = str(row.get("center_smiles", "") or row.get("center_smiles"))
        center_canonical = canonical_smiles(center_smi)
        if not center_canonical:
            print(f"中心 {center} 的 SMILES 解析失败，跳过该中心。")
            continue
        for idx, col in enumerate(neighbor_cols, start=1):
            smiles = row[col]
            if isinstance(smiles, float) and pd.isna(smiles):
                continue
            neigh_smiles = str(smiles)
            neigh_canonical = canonical_smiles(neigh_smiles)
            if not neigh_canonical:
                print(f"邻居 SMILES 解析失败：{neigh_smiles}，跳过。")
                continue
            if neigh_canonical == center_canonical:
                print(f"跳过与中心重复的邻居：{center} -> {neigh_smiles}")
                continue
            if neigh_canonical in template_smiles:
                print(f"跳过模板分子邻居：{center} -> {neigh_smiles}")
                continue
            records.append({"molecule_id": f"{center}_n{idx}", "smiles": neigh_smiles})

    if not records:
        print("没有可导出的邻居。")
        return

    os.makedirs(os.path.dirname(output), exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False)
    print(f"已写出：{output} (共 {len(records)} 行)")


def main():
    args = parse_args()
    centers = []
    if args.center:
        centers = [c.strip() for c in args.center.split(",") if c.strip()]
    else:
        df = pd.read_csv(args.knn_csv)
        candidates = df["center_name"].astype(str).tolist()
        chosen = choose_center_interactively(candidates)
        centers = [chosen]
    export_neighbors(args.knn_csv, centers, args.output, args.topk, args.template)


if __name__ == "__main__":
    main()

