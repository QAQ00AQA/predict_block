# -*- coding: utf-8 -*-
"""将 dm/gen/template_topk_generated_list.csv 的 topk 生成 SMILES 转换成
molecule_id/smiles 的扁平列表（类似 selected_neighbors.csv）。

默认只取前 10 个生成分子，可通过 --k 调整。
"""
from __future__ import annotations
import argparse
import os
import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Flatten template_topk_generated_list")
    ap.add_argument("--input", type=str, default=os.path.join("dm", "gen", "template_topk_generated_list.csv"))
    ap.add_argument("--output", type=str, default=os.path.join("dm", "plots", "gen_neighbors.csv"))
    ap.add_argument("--k", type=int, default=10, help="保留前 k 个生成分子（默认 10）")
    ap.add_argument("--delimiter", type=str, default=";", help="topk_generated_smiles 中的分隔符")
    return ap.parse_args()


def flatten_topk(df: pd.DataFrame, topk: int, delimiter: str) -> pd.DataFrame:
    records = []
    for _, row in df.iterrows():
        name = str(row.get("template_name", "")).strip()
        smi_list = str(row.get("topk_generated_smiles", "")).strip()
        if not smi_list:
            continue
        smiles = [s.strip() for s in smi_list.split(delimiter) if s.strip()]
        for idx, smi in enumerate(smiles[:topk], start=1):
            records.append({
                "molecule_id": f"{name}_near_gen{idx}",
                "smiles": smi
            })
    df_flat = pd.DataFrame(records)
    if not df_flat.empty:
        df_flat = df_flat[~df_flat["smiles"].astype(str).str.lower().isin(["nan", "none", "", "null"])]
        df_flat = df_flat.dropna(subset=["smiles"]).reset_index(drop=True)
    return df_flat


def main():
    args = parse_args()
    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"找不到输入 CSV：{args.input}")
    df = pd.read_csv(args.input)
    out_df = flatten_topk(df, args.k, args.delimiter)
    if out_df.empty:
        print("未生成任何记录。请检查输入文件或 topk 设置。")
        return
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"已写出：{args.output}（共 {len(out_df)} 行）")


if __name__ == "__main__":
    main()

