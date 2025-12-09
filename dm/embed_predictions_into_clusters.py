# -*- coding: utf-8 -*-
"""
根据模型预测结果（dm/predict.json）进行两步操作：
1) 将这些分子嵌入已聚类的 dm/kmeans_clusters.csv（按指定 scaler 计算已有簇质心 -> 最近质心分配），
   输出合并后的 CSV：dm/kmeans_clusters_with_template2.csv（不覆盖原文件）。
2) 对这些新分子做层次聚类并绘图，按分配的簇进行标注，输出：dm/plots/template2_hclust.png。
3) 额外输出每个簇包含的分子（SMILES）清单：dm/plots/template2_cluster_members.txt。

注意：本脚本使用七个性质进行嵌入与绘图：alpha, mu, homo, lumo, BP, FP, MP（已去掉 gap）。

用法示例：
    python dm/embed_predictions_into_clusters.py --pred-json dm/predict.json --kmeans-csv dm/kmeans_clusters.csv --scaler minmax
"""
from __future__ import annotations
import os
import json
import argparse
import pandas as pd
import numpy as np

# 画图 & 层次聚类
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

# 归一化 & 最近质心
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import pairwise_distances

PROP_COLS = ["alpha", "mu",'homo','lumo', "BP", "FP", "MP"]
DEFAULT_PRED_JSON = os.path.join(os.path.dirname(__file__), "predict.json")
DEFAULT_CLUSTER_CSV = os.path.join(os.path.dirname(__file__), "kmeans_clusters.csv")
DEFAULT_COMBINED_CSV = os.path.join(os.path.dirname(__file__), "kmeans_clusters_with_template2.csv")
DEFAULT_PLOT_PATH = os.path.join(os.path.dirname(__file__), "plots", "template2_hclust.png")
DEFAULT_MEMBERS_TXT = os.path.join(os.path.dirname(__file__), "plots", "template2_cluster_members.txt")
DEFAULT_RADAR_PNG = os.path.join(os.path.dirname(__file__), "plots", "template2_cluster_radar.png")
DEFAULT_BARS_PNG = os.path.join(os.path.dirname(__file__), "plots", "template2_cluster_bars.png")
DEFAULT_MEANS_CSV = os.path.join(os.path.dirname(__file__), "template2_cluster_means.csv")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-json", type=str, default=DEFAULT_PRED_JSON, help="预测结果 JSON（来自 predict_template2.py）")
    ap.add_argument("--kmeans-csv", type=str, default=DEFAULT_CLUSTER_CSV, help="已有聚类 CSV（需含 SMILES、cluster 以及 PROP_COLS 指定的性质列）")
    ap.add_argument("--combined-out", type=str, default=DEFAULT_COMBINED_CSV, help="合并输出 CSV")
    ap.add_argument("--plot", type=str, default=DEFAULT_PLOT_PATH, help="层次聚类图输出路径")
    ap.add_argument("--members-txt", type=str, default=DEFAULT_MEMBERS_TXT, help="每个簇的分子清单输出路径")
    ap.add_argument("--radar-png", type=str, default=DEFAULT_RADAR_PNG, help="每簇均值的雷达图输出路径（归一化显示）")
    ap.add_argument("--bars-png", type=str, default=DEFAULT_BARS_PNG, help="每簇性质均值的条形图输出路径（原始量纲）")
    ap.add_argument("--means-csv", type=str, default=DEFAULT_MEANS_CSV, help="每簇性质均值导出 CSV")
    ap.add_argument("--template", type=str, default=os.path.join(os.path.dirname(__file__), "molecules_template_2.csv"), help="原始模板 CSV，用于获取分子名称（如有 Name 列）")
    ap.add_argument("--scaler", type=str, choices=["minmax", "standard"], default="minmax", help="嵌入时的归一化方法，应与已有聚类一致")
    return ap.parse_args()


def read_predictions(json_path: str) -> pd.DataFrame:
    """读取 predict.json 并返回包含 SMILES 与 PROP_COLS 指定性质的 DataFrame。"""
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"找不到预测 JSON：{json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mols = data.get("molecules", [])
    rows = []
    for it in mols:
        pred = it.get("predictions") if isinstance(it.get("predictions"), dict) else None
        def gx(key):
            if pred is not None:
                v = pred.get(key, {})
                return v.get("value") if isinstance(v, dict) else v
            return it.get(key)
        row = {"SMILES": it.get("smiles") or it.get("SMILES")}
        for prop in PROP_COLS:
            row[prop] = gx(prop)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    df = df.dropna(subset=["SMILES"]).reset_index(drop=True)
    for prop in PROP_COLS:
        if prop in df.columns:
            df[prop] = pd.to_numeric(df[prop], errors="coerce")
    df = df.dropna(subset=PROP_COLS).reset_index(drop=True)
    return df


def build_name_map(template_csv: str) -> dict:
    """从模板 CSV 中读取分子名称映射：SMILES -> Name。
    - SMILES 列候选：SMILES/smiles/Smiles
    - 名称列候选：Name/name/Molecule/molecule/Title/title/molecule_id/ID/id
    若无名称列，返回空映射（后续会回退显示 SMILES）。"""
    name_map = {}
    if not os.path.isfile(template_csv):
        return name_map
    tdf = pd.read_csv(template_csv)
    # 识别 SMILES 列
    smiles_col = None
    for cand in ("SMILES", "smiles", "Smiles"):
        if cand in tdf.columns:
            smiles_col = cand
            break
    if smiles_col is None:
        return name_map
    # 识别 Name 列（加入 molecule_id/ID/id 等）
    name_col = None
    for cand in ("Name", "name", "Molecule", "molecule", "Title", "title", "molecule_id", "ID", "id"):
        if cand in tdf.columns:
            name_col = cand
            break
    if name_col is None:
        return name_map
    # 构建映射（去除两侧空白，确保匹配一致）
    tdf = tdf[[smiles_col, name_col]].dropna(subset=[smiles_col]).copy()
    tdf[smiles_col] = tdf[smiles_col].astype(str).str.strip()
    tdf[name_col] = tdf[name_col].astype(str).str.strip()
    for smi, nm in zip(tdf[smiles_col], tdf[name_col]):
        if smi and (smi not in name_map):
            name_map[smi] = nm
    return name_map


def assign_clusters(existing_csv: str, new_df: pd.DataFrame, scaler_name: str, combined_out: str, name_map: dict | None = None) -> pd.DataFrame:
    if not os.path.isfile(existing_csv):
        raise FileNotFoundError(f"找不到已聚类 CSV：{existing_csv}")
    exist_df = pd.read_csv(existing_csv)
    for c in PROP_COLS + ["cluster", "SMILES"]:
        if c not in exist_df.columns:
            raise ValueError(f"{existing_csv} 缺少列：{c}")

    # 构建 scaler
    scaler = MinMaxScaler() if scaler_name == "minmax" else StandardScaler()

    # 归一化已有数据并计算质心
    X_exist = exist_df[PROP_COLS].astype(float).values
    X_exist_scaled = scaler.fit_transform(X_exist)

    tmp = exist_df.copy()
    tmp["_idx"] = range(len(tmp))
    tmp_scaled = tmp[["_idx", "cluster"]].copy()
    for i, col in enumerate(PROP_COLS):
        tmp_scaled[col] = X_exist_scaled[:, i]

    centroids = []
    labels_sorted = sorted(tmp_scaled["cluster"].dropna().unique())
    for lab in labels_sorted:
        block = tmp_scaled[tmp_scaled["cluster"] == lab]
        centroid = block[PROP_COLS].mean(axis=0).values
        centroids.append((lab, centroid))
    if not centroids:
        raise ValueError("未能构建质心，检查 cluster 列是否非空")

    # 归一化新数据并按最近质心分配簇
    X_new = new_df[PROP_COLS].astype(float).values
    X_new_scaled = scaler.transform(X_new)
    centroid_mat = np.vstack([c[1] for c in centroids])
    dists = pairwise_distances(X_new_scaled, centroid_mat, metric="euclidean")
    nearest = dists.argmin(axis=1)
    new_df_assigned = new_df.copy()
    new_df_assigned["cluster"] = [centroids[i][0] for i in nearest]
    new_df_assigned["source"] = "template2"

    # 添加名称列（若有映射），并对 SMILES 去除两侧空白以保证匹配
    if name_map is None:
        name_map = {}
    new_df_assigned["_SMI_STRIPPED"] = new_df_assigned["SMILES"].astype(str).str.strip()
    new_df_assigned["Name"] = new_df_assigned["_SMI_STRIPPED"].map(name_map).fillna(new_df_assigned["_SMI_STRIPPED"])  # 无名称时回退为去空白的 SMILES
    new_df_assigned.drop(columns=["_SMI_STRIPPED"], inplace=True)

    combined = pd.concat([exist_df.assign(source="existing"), new_df_assigned], ignore_index=True)
    os.makedirs(os.path.dirname(combined_out), exist_ok=True)
    combined.to_csv(combined_out, index=False)
    print(f"已保存合并后的聚类 CSV：{combined_out}")
    return combined


def write_cluster_members(new_df_assigned: pd.DataFrame, out_path: str):
    """把每个簇下的分子“名称”列出来（若无名称则回退 SMILES），写入文本文件。"""
    if len(new_df_assigned) == 0:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    lines = []
    for lab in sorted(new_df_assigned["cluster"].unique()):
        block = new_df_assigned[new_df_assigned["cluster"] == lab]
        lines.append(f"Cluster {lab} (n={len(block)}):")
        if "Name" in block.columns:
            names = block["Name"].astype(str).tolist()
        else:
            names = block["SMILES"].astype(str).tolist()
        for nm in names:
            lines.append(f"  - {nm}")
        lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"已保存每个簇的分子清单：{out_path}")


def plot_hclust_for_new(new_df_assigned: pd.DataFrame, scaler_name: str, plot_path: str):
    if len(new_df_assigned) == 0:
        print("没有新分子绘图")
        return
    # 使用分子名称作为叶子标签（若无名称，则回退为 SMILES）
    if "Name" in new_df_assigned.columns:
        labels = new_df_assigned["Name"].astype(str).tolist()
    else:
        labels = new_df_assigned["SMILES"].astype(str).tolist()
    clusters = new_df_assigned["cluster"].astype(str).tolist()

    scaler = MinMaxScaler() if scaler_name == "minmax" else StandardScaler()
    X = scaler.fit_transform(new_df_assigned[PROP_COLS].astype(float).values)
    Z = linkage(X, method="ward")

    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.figure(figsize=(12, 6), dpi=150)
    dendrogram(Z, labels=labels, leaf_rotation=90)

    # 依据簇给叶子标签上色
    label_to_cluster = dict(zip(labels, clusters))
    ax = plt.gca()
    xticks = ax.get_xmajorticklabels()
    # 给不同簇分配颜色
    uniq = sorted(set(clusters))
    cmap = plt.get_cmap('tab20')
    color_map = {lab: cmap(i % 20) for i, lab in enumerate(uniq)}
    for tick in xticks:
        txt = tick.get_text()
        lab = label_to_cluster.get(txt, None)
        if lab is not None:
            tick.set_color(color_map[lab])

    # 图例与保存
    handles = [plt.Line2D([0], [0], marker='o', color='w', label=f"Cluster {lab}", markerfacecolor=color_map[lab], markersize=8) for lab in uniq]
    plt.legend(handles=handles, title="KMeans cluster", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)

    plt.title("Hierarchical Clustering (template_2 molecules)")
    plt.xlabel("Molecule (Name)")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"已保存层次聚类图：{plot_path}")
def compute_cluster_means(new_df_assigned: pd.DataFrame) -> pd.DataFrame:
    """基于新分子（template2）的簇标签，计算每个簇在各性质上的均值与样本数（当前使用七个性质）。"""
    if len(new_df_assigned) == 0:
        return pd.DataFrame(columns=["cluster", "n"] + PROP_COLS)
    grp = new_df_assigned.groupby("cluster", dropna=True)
    means = grp[PROP_COLS].mean().reset_index()
    counts = grp.size().reset_index(name="n")
    out = pd.merge(means, counts, on="cluster")
    # 排序：按 cluster 升序
    out = out.sort_values("cluster").reset_index(drop=True)
    return out[["cluster", "n"] + PROP_COLS]


def save_means_csv(means_df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    means_df.to_csv(path, index=False)
    print(f"已保存每簇六维均值：{path}")


def plot_cluster_radar(means_df: pd.DataFrame, out_path: str):
    """将每个簇的六维均值做归一化（MinMax across means）后绘制雷达图。"""
    if means_df.empty:
        print("无数据绘制雷达图")
        return
    metrics = PROP_COLS
    # 归一化基于 means 的 min-max
    vals = means_df[metrics].values.astype(float)
    vmin = vals.min(axis=0)
    vmax = vals.max(axis=0)
    denom = np.where((vmax - vmin) == 0, 1.0, (vmax - vmin))
    norm = (vals - vmin) / denom

    labels = metrics
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(9, 7), dpi=150)
    ax = plt.subplot(111, polar=True)
    cmap = plt.get_cmap('tab20')

    for i, row in means_df.iterrows():
        values = norm[i, :].tolist()
        values += values[:1]
        angs = angles
        ax.plot(angs, values, label=f"Cluster {row['cluster']} (n={int(row['n'])})", color=cmap(i % 20))
        ax.fill(angs, values, alpha=0.15, color=cmap(i % 20))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])
    ax.set_title("Per-Cluster Means (normalized)", va='bottom')
    ax.legend(bbox_to_anchor=(1.1, 1.05))
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"已保存雷达图：{out_path}")


def plot_cluster_bars(means_df: pd.DataFrame, out_path: str):
    """绘制每个簇的各性质均值条形图（原始量纲），自适应网格。"""
    if means_df.empty:
        print("无数据绘制条形图")
        return
    clusters = means_df["cluster"].astype(str).tolist()
    x = np.arange(len(clusters))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    n_metrics = len(PROP_COLS)
    ncols = 3
    nrows = int(np.ceil(n_metrics / ncols))
    fig_w = 5 * ncols
    fig_h = max(4, int(3.5 * nrows))
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), dpi=150)
    axes = np.atleast_1d(axes).ravel()

    cmap = plt.get_cmap('tab20')
    for idx, m in enumerate(PROP_COLS):
        ax = axes[idx]
        ax.bar(x, means_df[m].values.astype(float), color=[cmap(i % 20) for i in range(len(x))])
        ax.set_title(m)
        ax.set_xticks(x)
        ax.set_xticklabels(clusters, rotation=45, ha='right')

    # 隐藏未使用的子图
    for j in range(n_metrics, len(axes)):
        axes[j].axis('off')

    counts_text = ", ".join([f"C{int(r.cluster)}: n={int(r.n)}" for r in means_df.itertuples()])
    fig.suptitle(f"Per-Cluster Means (original scale) | {counts_text}")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print(f"已保存条形图：{out_path}")



def main():
    args = parse_args()
    df_pred = read_predictions(args.pred_json)
    print(f"读入 {len(df_pred)} 条预测（来自 {args.pred_json}）。开始嵌入已有聚类…")

    # 从模板文件读取名称映射并传递给聚类嵌入
    name_map = build_name_map(args.template)
    combined = assign_clusters(args.kmeans_csv, df_pred, args.scaler, args.combined_out, name_map=name_map)

    # 仅新分子子集（包含 Name 与 cluster）
    new_df_assigned = combined[combined["source"] == "template2"].copy()

    # 输出每个簇的分子名称清单
    write_cluster_members(new_df_assigned, args.members_txt)

    # 绘制层次聚类图（名称优先，其次回退 SMILES）
    plot_hclust_for_new(new_df_assigned, args.scaler, args.plot)

    # 计算每个簇的六维均值并导出/作图
    means_df = compute_cluster_means(new_df_assigned)
    save_means_csv(means_df, args.means_csv)
    plot_cluster_radar(means_df, args.radar_png)
    plot_cluster_bars(means_df, args.bars_png)



if __name__ == "__main__":
    main()

