# -*- coding: utf-8 -*-
"""
在 dm 目录下的 KMeans 聚类脚本：
- 从 dm/predictions_all_properties.csv 读取所有分子的七个性质（alpha, mu, homo, lumo, BP, FP, MP）
- 对每个性质做归一化（默认 MinMax 到 [0,1]；可选 standard z-score）
- 在七维空间（七个性质）上进行 KMeans 聚类
- 将聚类标签追加到数据中并保存到 dm/kmeans_clusters.csv

用法示例：
    python dm/kmeans_clusters.py --k 10
    python dm/kmeans_clusters.py --input dm/predictions_all_properties.csv --output dm/kmeans_clusters.csv --k 8 --scaler minmax

注意：本脚本默认会丢弃包含空值的行（可用 --keep-na 保留并用列均值填充）。
"""
from __future__ import annotations
import os
import argparse
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer

# 默认输入/输出路径
DEFAULT_INPUT = os.path.join(os.path.dirname(__file__), "predictions_all_properties.csv")
DEFAULT_OUTPUT = os.path.join(os.path.dirname(__file__), "kmeans_clusters.csv")

# 需要的七个列名（顺序即聚类用的七维特征顺序）
PROP_COLS = ["alpha", "mu",'homo','lumo', "BP", "FP", "MP"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="输入 CSV（包含 SMILES, alpha, mu, gap, BP, FP, MP）")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="输出 CSV（追加 cluster 列）")
    parser.add_argument("--k", type=int, default=1000, help="KMeans 聚类簇数量")
    parser.add_argument("--scaler", type=str, default="minmax", choices=["minmax", "standard"], help="归一化方法")
    parser.add_argument("--keep-na", action="store_true", help="若设置，则用列均值填充缺失；默认丢弃含 NaN 的行")
    parser.add_argument("--random-state", type=int, default=42, help="KMeans 随机种子")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"找不到输入文件：{args.input}，请先生成 dm/predictions_all_properties.csv 再运行。")

    df = pd.read_csv(args.input)

    # 检查列是否齐全
    missing_cols = [c for c in PROP_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"输入文件缺少列：{missing_cols}，需要包含 {PROP_COLS} 六个性质。")

    # 拟聚类的数据副本
    work_df = df.copy()

    # 选择是否丢弃含 NaN 的行，或用均值填充
    if args.keep_na:
        imputer = SimpleImputer(strategy="mean")
        work_df[PROP_COLS] = imputer.fit_transform(work_df[PROP_COLS])
    else:
        before = len(work_df)
        work_df = work_df.dropna(subset=PROP_COLS)
        after = len(work_df)
        if after < before:
            print(f"丢弃含 NaN 的行：{before - after} 行（从 {before} -> {after}）")

    # 归一化
    if args.scaler == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    X = scaler.fit_transform(work_df[PROP_COLS].values)

    # KMeans 聚类
    km = KMeans(n_clusters=args.k, n_init=10, random_state=args.random_state)
    labels = km.fit_predict(X)

    # 将标签写回（与 work_df 对齐）
    work_df["cluster"] = labels

    # 合并回原始数据（保持输出完整性）
    out = df.merge(work_df[["SMILES", "cluster"]], on="SMILES", how="left")

    # 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    out.to_csv(args.output, index=False)

    # 打印简单统计
    print(f"已保存聚类结果到：{args.output}")
    if "cluster" in work_df.columns:
        counts = work_df["cluster"].value_counts().sort_index()
        print("各簇样本数：")
        for cid, cnt in counts.items():
            print(f"  cluster {cid}: {cnt}")


if __name__ == "__main__":
    main()

