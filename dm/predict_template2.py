# -*- coding: utf-8 -*-
"""
读取 dm/molecules_template_2.csv（需含 SMILES 列），使用已训练模型预测 8 个性质：
alpha, mu, gap, homo, lumo, BP, FP, MP，并输出 JSON 到 dm/predict.json。
不修改你在 dm/gjf_files_2 下的真实值 JSON。

用法：
    python dm/predict_template2.py --template dm/molecules_template_2.csv --json-out dm/predict.json
"""
from __future__ import annotations
import os
import json
import argparse
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# 确保能导入本仓库模块
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# 复用已有的单属性预测函数
from dm.predict_missing_properties import predict_property

PROP_COLS = ["alpha", "mu", "gap", "homo", "lumo", "BP", "FP", "MP"]
DEFAULT_TEMPLATE = os.path.join(os.path.dirname(__file__), "molecules_template_2.csv")
DEFAULT_JSON_OUT = os.path.join(os.path.dirname(__file__), "predict.json")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=str, default=DEFAULT_TEMPLATE, help="输入 CSV，需含 SMILES 列")
    ap.add_argument("--json-out", type=str, default=DEFAULT_JSON_OUT, help="预测 JSON 输出路径（默认 dm/predict.json）")
    return ap.parse_args()


def read_smiles(csv_path: str) -> list[str]:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"找不到模板文件：{csv_path}")
    df = pd.read_csv(csv_path)
    for cand in ("SMILES", "smiles", "Smiles"):
        if cand in df.columns:
            col = cand
            break
    else:
        raise ValueError("模板文件缺少 SMILES 列")
    smiles = df[col].astype(str).dropna().tolist()
    # 去重保持顺序
    smiles = list(dict.fromkeys(smiles))
    return smiles


def predict_all(smiles: list[str]) -> pd.DataFrame:
    out = {"SMILES": smiles}
    for prop in PROP_COLS:
        m = predict_property(prop, smiles, measured_map={})
        out[prop] = [m.get(s, np.nan) for s in smiles]
    return pd.DataFrame(out)


def write_json(json_path: str, df_props: pd.DataFrame):
    data = {
        "molecules": [
            {
                "smiles": r["SMILES"],
                "alpha": r.get("alpha", None),
                "mu": r.get("mu", None),
                "gap": r.get("gap", None),
                "homo": r.get("homo", None),
                "lumo": r.get("lumo", None),
                "BP": r.get("BP", None),
                "FP": r.get("FP", None),
                "MP": r.get("MP", None),
            }
            for _, r in df_props.iterrows()
        ]
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已保存预测 JSON 到：{json_path}（{len(df_props)} 条）")


def main():
    args = parse_args()
    smiles = read_smiles(args.template)
    print(f"读取到 {len(smiles)} 个 SMILES（去重后）。开始预测 6 个性质…")
    df_pred = predict_all(smiles)
    write_json(args.json_out, df_pred)


if __name__ == "__main__":
    main()

