# -*- coding: utf-8 -*-
"""检查指定 SMILES 是否存在于 knn_neighbors CSV（默认 dm/plots/knn_neighbors.csv）中。
比较时使用 RDKit 的 canonical SMILES，以避免字符串差异导致的误判。

用法示例：
  python dm/tools/check_smiles_in_knn.py --smiles "C1COC(=O)O1"
  python dm/tools/check_smiles_in_knn.py --smiles-file my_smiles.txt --knn-csv dm/plots/knn_neighbors.csv

smiles-file 为可选，每行一个 SMILES，优先使用命令行 --smiles；可同时指定两者。
"""
from __future__ import annotations
import argparse
import os
from typing import Dict, List
import pandas as pd
from rdkit import Chem


def canonical_smiles(smi: str) -> str | None:
    if not smi or not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Check SMILES existence in knn_neighbors.csv")
    ap.add_argument("--knn-csv", type=str, default=os.path.join("dm", "plots", "knn_neighbors.csv"),
                    help="包含 center 和 neighbor SMILES 的 CSV")
    ap.add_argument("--smiles", type=str,default='C1C(COC(=O)O1)O', help="要查询的单个 SMILES")
    ap.add_argument("--smiles-file", type=str, help="包含多个 SMILES 的文本文件，每行一个")
    return ap.parse_args()


def load_knn_smiles(knn_csv: str) -> Dict[str, List[str]]:
    if not os.path.isfile(knn_csv):
        raise FileNotFoundError(f"找不到 knn CSV：{knn_csv}")
    df = pd.read_csv(knn_csv)
    mapping: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        center = str(row.get("center_name", ""))
        center_cal = canonical_smiles(str(row.get("center_smiles", "")))
        if center_cal:
            mapping.setdefault(center_cal, []).append(f"center:{center}")
        for col in row.index:
            if col.lower().startswith("neighbor_") and "smiles" in col.lower():
                smi = row[col]
                if isinstance(smi, float) and pd.isna(smi):
                    continue
                can = canonical_smiles(str(smi))
                if can:
                    mapping.setdefault(can, []).append(f"{center}:{col}")
    return mapping


def load_query_smiles(args: argparse.Namespace) -> list[str]:
    smi_list = []
    if args.smiles:
        smi_list.append(args.smiles.strip())
    if args.smiles_file:
        if not os.path.isfile(args.smiles_file):
            raise FileNotFoundError(f"找不到 SMILES 文件：{args.smiles_file}")
        with open(args.smiles_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    smi_list.append(line)
    if not smi_list:
        raise ValueError("请使用 --smiles 或 --smiles-file 提供至少一个 SMILES")
    return smi_list


def main():
    args = parse_args()
    target_smiles = load_query_smiles(args)
    knn_smiles = load_knn_smiles(args.knn_csv)

    for smi in target_smiles:
        can = canonical_smiles(smi)
        if not can:
            print(f"输入 SMILES 无法解析：{smi}")
            continue
        matches = knn_smiles.get(can)
        if matches:
            print(f"✔ 找到：{smi} (canonical={can}) -> {matches}")
        else:
            print(f"✘ 未找到：{smi} (canonical={can})")


if __name__ == "__main__":
    main()

