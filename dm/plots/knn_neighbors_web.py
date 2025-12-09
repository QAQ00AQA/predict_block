# -*- coding: utf-8 -*-
"""
交互式 HTML：以 molecules_template_2.csv 中每个分子为中心，在多维性质空间上做降维并可视化；
最近邻在 2D 展示空间上计算（确保展示的空间中“看起来最近”的点就是被选中的近邻）。

- 展示属性列：alpha, mu, gap, homo, lumo, BP, FP, MP
- 2D 嵌入仅使用除 gap 外的列：alpha, mu, homo, lumo, BP, FP, MP（用于降维与近邻判定，KNN 在 2D 上计算）。
- 输出单个 HTML，可点击下拉切换中心分子。

用法示例：
  python dm/plots/knn_neighbors_web.py \
    --combined dm/kmeans_clusters_with_template2.csv \
    --template dm/molecules_template_2.csv \
    --scaler minmax \
    --method umap \
    --k 30 \
    --out-html dm/plots/knn_neighbors.html --inline-js

依赖：pip install umap-learn scikit-learn plotly pandas
"""
from __future__ import annotations
import os
import argparse
import warnings
import pandas as pd
import numpy as np
import json

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.neighbors import NearestNeighbors
import umap
import plotly.graph_objects as go
import plotly.io as pio

warnings.filterwarnings(
    "ignore",
    message="n_jobs value 1 overridden",
    category=UserWarning,
)

# 展示与嵌入要使用的性质列（可自行调整）
PROP_COLS = ["alpha", "mu", 'homo','lumo', "BP", "FP", "MP"]
EMBED_COLS = ["alpha", "mu", 'homo','lumo', "BP", "FP", "MP"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", type=str, default=os.path.join("dm", "kmeans_clusters_with_template2.csv"))
    ap.add_argument("--template", type=str, default=os.path.join("dm", "molecules_template_2.csv"))
    ap.add_argument("--scaler", type=str, choices=["minmax", "standard"], default="minmax")
    ap.add_argument("--method", type=str, choices=["umap", "mds", "pca"], default='umap')
    ap.add_argument("--n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    ap.add_argument("--min-dist", type=float, default=0.1, help="UMAP min_dist")
    ap.add_argument("--k", type=int, default=30, help="每个中心的最近邻数量（在 2D 展示空间上计算）")
    ap.add_argument("--out-html", type=str, default=os.path.join("dm", "plots", "knn_neighbors.html"))
    ap.add_argument("--out-neighbors-csv", type=str, default=os.path.join("dm", "plots", "knn_neighbors.csv"), help="输出每个分子 topK 邻居的 SMILES 列表")
    ap.add_argument("--neighbors-k", type=int, default=30, help="导出邻居数量（默认 40）")
    # 脚本默认内联 plotly.js；如需走 CDN，请加 --cdn-js。兼容 --inline-js 显式内联。
    ap.add_argument("--inline-js", action="store_true", help="将 plotly.js 内联进 HTML（离线推荐）")
    ap.add_argument("--cdn-js", action="store_true", help="使用 CDN 加载 plotly.js（需联网）")
    return ap.parse_args()


def read_combined(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}，请先生成合并 CSV")
    df = pd.read_csv(path, low_memory=False)
    for c in PROP_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    # 仅对用于嵌入的维度做完整性要求（去除 gap 对可用样本的影响）
    df = df.dropna(subset=EMBED_COLS).reset_index(drop=True)

    # 兜底必要列并清洗名称
    if "SMILES" in df.columns:
        df["SMILES"] = df["SMILES"].astype(str).str.strip()
    else:
        df["SMILES"] = ""

    if "Name" in df.columns:
        tmp = df["Name"].astype(str).str.strip()
        tmp = tmp.replace({"nan": np.nan, "NaN": np.nan, "NAN": np.nan, "None": np.nan, "NULL": np.nan, "null": np.nan, "": np.nan})
        df["Name"] = tmp.fillna(df["SMILES"])  # 无名称时回退 SMILES
    else:
        df["Name"] = df["SMILES"]

    if "cluster" not in df.columns:
        df["cluster"] = -1
    if "source" not in df.columns:
        df["source"] = "existing"
    return df


def read_template(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到模板 CSV：{path}")
    tdf = pd.read_csv(path)
    # 找到 SMILES、名称列
    smiles_col = None
    for cand in ("SMILES", "smiles", "Smiles"):
        if cand in tdf.columns:
            smiles_col = cand
            break
    if smiles_col is None:
        raise ValueError("模板缺少 SMILES 列")
    name_col = None
    for cand in ("Name", "name", "Molecule", "molecule", "Title", "title", "molecule_id", "ID", "id"):
        if cand in tdf.columns:
            name_col = cand
            break
    out = pd.DataFrame({
        "SMILES": tdf[smiles_col].astype(str).str.strip()
    })
    if name_col is not None:
        name = tdf[name_col].astype(str).str.strip()
        name = name.replace({"nan": np.nan, "NaN": np.nan, "NAN": np.nan, "None": np.nan, "NULL": np.nan, "null": np.nan, "": np.nan})
        out["Name"] = name.fillna(out["SMILES"])
    else:
        out["Name"] = out["SMILES"]
    out = out.dropna(subset=["SMILES"]).drop_duplicates("SMILES").reset_index(drop=True)
    return out


def fit_embed(df: pd.DataFrame, scaler_name: str, method: str, n_neighbors: int, min_dist: float) -> np.ndarray:
    # 使用 EMBED_COLS（不含 gap）进行 2D 降维，确保 gap 不影响展示与近邻
    X = df[EMBED_COLS].values
    scaler = MinMaxScaler() if scaler_name == "minmax" else StandardScaler()
    Xs = scaler.fit_transform(X)
    if method == "umap":
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="euclidean", random_state=42)
        emb = reducer.fit_transform(Xs)
    elif method == "mds":
        mds = MDS(n_components=2, random_state=42, dissimilarity="euclidean")
        emb = mds.fit_transform(Xs)
    else:
        p = PCA(n_components=2, random_state=42)
        emb = p.fit_transform(Xs)
    return emb


def compute_knn_indices_2d(xy: np.ndarray, k: int):
    """返回在 2D 嵌入空间上每个样本的 k 近邻索引与距离（包含自身）。
    索引、距离 shape=(n, k_eff)，其中 k_eff=min(k+1, n)。
    """
    k_eff = min(k + 1, xy.shape[0])  # +1 包含自身
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nbrs.fit(xy)
    distances, indices = nbrs.kneighbors(xy, return_distance=True)
    return indices, distances


def save_topk_neighbors_csv(df: pd.DataFrame, knn_indices: np.ndarray, knn_distances: np.ndarray, out_csv: str, topk: int = 10, centers: list[int] | None = None, name_map: dict | None = None) -> None:
    """将每个分子的 topK 近邻导出到 CSV。
    - 第一列输出中心分子的名称（来自 molecules_template_2.csv）
    - 同时保留中心 SMILES 以及每个邻居的 SMILES
    参数：
    - df: 需要包含列 'SMILES'，可选 'Name'
    - knn_indices/knn_distances: 由 compute_knn_indices_2d 生成（包含自身）
    - out_csv: 输出路径
    - topk: 近邻数量（不含自身）
    - centers: 仅导出这些中心索引（如模板分子索引）。若为 None，则对所有样本导出。
    - name_map: 可选，SMILES -> 模板名称 的映射（优先使用）
    """
    name_map = name_map or {}
    topk_eff = min(topk, knn_indices.shape[1] - 1)
    rows = []
    smi_series = df["SMILES"].astype(str).tolist()
    # 尝试从 df 的 Name 列兜底
    name_series = df["Name"].astype(str).tolist() if "Name" in df.columns else [None] * len(df)
    centers_iter = centers if centers is not None else list(range(len(df)))
    for i in centers_iter:
        # 排除自身，取前 topk 个索引
        neigh = [j for j in knn_indices[i].tolist() if j != i][:topk_eff]
        smi_i = smi_series[i]
        center_name = name_map.get(smi_i) or (name_series[i] if name_series[i] and name_series[i].lower() not in ("nan", "none", "null", "") else None) or smi_i
        rec = {"center_name": center_name, "center_smiles": smi_i}
        for t, j in enumerate(neigh, start=1):
            rec[f"neighbor_{t}_smiles"] = smi_series[j]
        rows.append(rec)
    out_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8")


def build_interactive_knn(df: pd.DataFrame, xy: np.ndarray, template_idxs: list[int], knn_indices: np.ndarray, knn_distances: np.ndarray, name_map: dict, k: int, out_html: str, inline_js: bool):
    df = df.copy()
    df["x"], df["y"] = xy[:, 0], xy[:, 1]
    # 统一展示名称：Name 为空或为字面量"nan"时回退 SMILES
    disp = df["Name"].astype(str).str.strip()
    disp = disp.replace({"nan": np.nan, "": np.nan})
    df["display"] = disp.fillna(df["SMILES"].astype(str))

    # 只显示“中心 + 其K近邻”，不展示其他背景点
    traces = []
    buttons = []

    # 预计算每个中心的视图范围，供下方 JS 快速切换
    x_ranges = []
    y_ranges = []
    center_labels = []

    neighbors_all = []

    for i, idx in enumerate(template_idxs):
        # 取该中心的近邻（去掉自身），与距离对齐
        neigh_pairs = []  # (j, dist)
        for j, d in zip(knn_indices[idx].tolist(), knn_distances[idx].tolist()):
            if j == idx:
                continue
            neigh_pairs.append((j, float(d)))
            if len(neigh_pairs) >= k:
                break
        neigh_idx = [j for j, _ in neigh_pairs]

        neigh = df.iloc[neigh_idx]
        center = df.iloc[[idx]]

        # 自定义数据：名称与 SMILES 都能在 hover 显示
        neigh_custom = np.stack([
            neigh["display"].values,
            neigh["SMILES"].astype(str).values,
        ], axis=1)
        center_custom = np.stack([
            center["display"].values,
            center["SMILES"].astype(str).values,
        ], axis=1)

        # 邻居散点
        t_neighbors = go.Scatter(
            x=neigh["x"], y=neigh["y"],
            mode="markers",
            name=f"neighbors (k={len(neigh)})",
            marker=dict(
                size=10,
                color=neigh["cluster"],
                colorscale="Plasma",
                showscale=False,
                opacity=0.9,
                line=dict(color="rgba(0,0,0,0.25)", width=0.5),
            ),
            customdata=neigh_custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>SMILES=%{customdata[1]}<br>"
                + "cluster=%{marker.color}<br>x=%{x:.3f}, y=%{y:.3f}<extra></extra>"
            ),
            visible=False,
        )
        # 中心光晕（在底部）
        t_center_halo = go.Scatter(
            x=center["x"], y=center["y"],
            mode="markers",
            name="center halo",
            marker=dict(
                size=30,
                symbol="circle",
                color="rgba(255,0,0,0.15)",
                line=dict(color="rgba(255,0,0,0.0)", width=0),
            ),
            hoverinfo="skip",
            visible=False,
        )
        # 中心点（在上方）
        t_center = go.Scatter(
            x=center["x"], y=center["y"],
            mode="markers+text",
            name="center",
            marker=dict(
                size=18,
                symbol="diamond",
                color="rgba(255,255,255,0.98)",  # 白底
                line=dict(color="red", width=3),  # 红色描边
            ),
            customdata=center_custom,
            text=center["display"],
            textposition="top center",
            textfont=dict(size=14, color="black"),
            hovertemplate=("<b>%{customdata[0]}</b><br>SMILES=%{customdata[1]}<extra></extra>"),
            visible=False,
        )
        traces.extend([t_neighbors, t_center_halo, t_center])

        # 让该中心居中：计算对称范围
        all_x = np.concatenate([neigh["x"].values, center["x"].values])
        all_y = np.concatenate([neigh["y"].values, center["y"].values])
        cx, cy = center["x"].values[0], center["y"].values[0]
        dx = np.max(np.abs(all_x - cx)) if len(all_x) else 1.0
        dy = np.max(np.abs(all_y - cy)) if len(all_y) else 1.0
        d = max(dx, dy) * 1.2 if (dx>0 or dy>0) else 1.0
        xr = [cx - d, cx + d]
        yr = [cy - d, cy + d]

        # 为表格收集邻居行
        rows = []
        for j, dist in neigh_pairs:
            r = df.iloc[j]
            rows.append({
                "display": str(r["display"]),
                "SMILES": str(r["SMILES"]),
                "alpha": float(r["alpha"]) if "alpha" in df.columns and pd.notna(r["alpha"]) else None,
                "mu": float(r["mu"]) if "mu" in df.columns and pd.notna(r["mu"]) else None,
                "gap": float(r["gap"]) if "gap" in df.columns and pd.notna(r["gap"]) else None,
                "homo": float(r["homo"]) if "homo" in df.columns and pd.notna(r["homo"]) else None,
                "lumo": float(r["lumo"]) if "lumo" in df.columns and pd.notna(r["lumo"]) else None,
                "BP": float(r["BP"]) if "BP" in df.columns and pd.notna(r["BP"]) else None,
                "FP": float(r["FP"]) if "FP" in df.columns and pd.notna(r["FP"]) else None,
                "MP": float(r["MP"]) if "MP" in df.columns and pd.notna(r["MP"]) else None,
                "dist": float(dist),
            })
        neighbors_all.append(rows)

        # 记录范围与标签
        x_ranges.append(xr)
        y_ranges.append(yr)
        center_labels.append(f"{center.iloc[0]['display']} | {center.iloc[0]['SMILES']}")

        vis = [False]*(3*len(template_idxs))
        vis[3*i] = True
        vis[3*i + 1] = True
        vis[3*i + 2] = True
        buttons.append(dict(
            label=center_labels[-1],
            method="update",
            args=[{"visible": vis}, {"title": f"KNN (k={k}) | center: {center.iloc[0]['display']} | {center.iloc[0]['SMILES']}",
                                       "xaxis": {"range": xr},
                                       "yaxis": {"range": yr}}],
        ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=f"KNN neighbors (k={k})", x=0.02, xanchor="left", y=0.98, font=dict(size=20, family="Segoe UI, Inter, Roboto, Arial")),
        xaxis_title="Dim-1", yaxis_title="Dim-2",
        template="plotly_white",
        paper_bgcolor="#f7f9fc",
        plot_bgcolor="#ffffff",
        font=dict(family="Segoe UI, Inter, Roboto, Arial", size=12, color="#2b2b2b"),
        showlegend=False,
        updatemenus=[],
        height=720,
        yaxis_scaleanchor="x",
        yaxis_scaleratio=1,
        margin=dict(l=60, r=260, t=60, b=60),
    )

    # 初始显示第一个中心（若有）
    if template_idxs:
        # 打开第一组 traces（neighbors, center halo, center）
        fig.data[0].visible = True
        fig.data[1].visible = True
        fig.data[2].visible = True
        c0_idx = template_idxs[0]
        c0 = df.iloc[c0_idx]
        # 以中心为视图中心设置对称范围
        neigh0_idx = [j for j in knn_indices[c0_idx].tolist() if j != c0_idx][:k]
        all_x0 = np.concatenate([df.iloc[neigh0_idx]["x"].values, np.array([c0["x"]])])
        all_y0 = np.concatenate([df.iloc[neigh0_idx]["y"].values, np.array([c0["y"]])])
        cx0, cy0 = float(c0["x"]), float(c0["y"])
        dx0 = np.max(np.abs(all_x0 - cx0)) if len(all_x0) else 1.0
        dy0 = np.max(np.abs(all_y0 - cy0)) if len(all_y0) else 1.0
        d0 = max(dx0, dy0) * 1.2 if (dx0>0 or dy0>0) else 1.0
        xr0 = [cx0 - d0, cx0 + d0]
        yr0 = [cy0 - d0, cy0 + d0]
        fig.update_layout(title=f"KNN (k={k}) | center: {c0['display']} | {c0['SMILES']}", xaxis=dict(range=xr0), yaxis=dict(range=yr0))

    os.makedirs(os.path.dirname(out_html), exist_ok=True)

    # 生成可复制 SMILES 的信息面板 + 图形 HTML（支持点击点后自动把 SMILES 写入输入框并复制到剪贴板）
    div_id = "knnfig"
    fig_html = pio.to_html(
        fig,
        include_plotlyjs=("inline" if inline_js else "cdn"),
        full_html=False,
        default_height="720px",
        div_id=div_id,
    )

    # 右侧表格所需数据
    # 右侧表格所需数据
    neighbors_json = json.dumps(neighbors_all, ensure_ascii=False)
    labels_json = json.dumps(center_labels, ensure_ascii=False)
    cols_json = json.dumps(PROP_COLS, ensure_ascii=False)

    # 美化版：外部布局 + 右侧表格 + 下拉切换中心 + 点击复制
    fancy_page = f"""<!DOCTYPE html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\" />
  <title>KNN neighbors</title>
  <style>
    :root {{ --bg:#f7f9fc; --panel:#ffffff; --border:#e6eaf0; --text:#2b2b2b; --muted:#6b7280; --btn:#2563eb; --btn-hover:#1d4ed8; }}
    html, body {{ background: var(--bg); color: var(--text); margin: 0; padding: 0; font-family: \"Segoe UI\", Inter, Roboto, Arial, sans-serif; }}
    h1 {{ font-size: 22px; margin: 12px 0 8px; }}
    .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
    #container {{ display: flex; gap: 16px; padding: 16px; }}
    #left {{ flex: 1 1 auto; background: var(--panel); border:1px solid var(--border); border-radius: 10px; padding: 12px; }}
    #right {{ width: 400px; background: var(--panel); border:1px solid var(--border); border-radius: 10px; padding: 12px; }}
    #panel {{ background:#fff7ed; border:1px solid #ffedd5; color:#92400e; padding:8px 10px; border-radius:8px; margin: 8px 0 12px; }}
    #toolbar {{ display:flex; align-items:center; gap:8px; margin-bottom: 8px; }}
    select {{ border:1px solid var(--border); border-radius:6px; padding:6px 8px; }}
    #info {{ display:flex; align-items:center; gap:8px; margin: 10px 0 6px; }}
    #smiles_text {{ flex:1 1 auto; padding:6px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", monospace; border:1px solid var(--border); border-radius:6px; }}
    #copy_btn {{ background: var(--btn); color:#fff; border:none; border-radius:6px; padding:6px 10px; cursor:pointer; }}
    #copy_btn:hover {{ background: var(--btn-hover); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }}
    thead th {{ background: #f3f4f6; position: sticky; top: 0; z-index: 1; }}
    tbody tr:hover {{ background: #fafafa; }}
    .btn-copy {{ background: #e5e7eb; border:1px solid var(--border); border-radius:5px; padding: 2px 6px; cursor:pointer; }}
    .btn-copy:hover {{ background: #e2e8f0; }}
    @media (max-width: 1100px) {{ #container {{ flex-direction: column; }} #right {{ width: 100%; }} }}
  </style>
</head>
<body>
  <div id=\"container\">
    <div id=\"left\">
      <h1>KNN neighbors</h1>
      <div class=\"subtitle\">选择中心分子，图中高亮其最近邻；点击任意点可复制 SMILES。</div>
      <div id=\"toolbar\"><label for=\"center_sel\">中心分子：</label> <select id=\"center_sel\"></select></div>
      <div id=\"panel\">提示：点击图中的任意点将在下方显示该分子的 SMILES，并自动复制到剪贴板。</div>
      {fig_html}
      <div id=\"info\">SMILES: <input id=\"smiles_text\" readonly />
        <button id=\"copy_btn\">复制</button>
      </div>
    </div>
    <div id=\"right\">
      <h2 style=\"margin:0 0 8px 0; font-size:18px;\">最近邻列表</h2>
      <div class=\"subtitle\">显示当前中心的 K 个近邻；可点击复制每行的 SMILES。</div>
      <div style=\"max-height: 560px; overflow:auto;\">
        <table id=\"neighbor_table\">
          <thead id=\"thead\"></thead>
          <tbody id=\"tbody\"></tbody>
        </table>
      </div>
    </div>
  </div>
  <script>
    (function(){{
      var gd = document.getElementById('{div_id}');
      var input = document.getElementById('smiles_text');
      var btn = document.getElementById('copy_btn');
      var sel = document.getElementById('center_sel');

      var neighborsAll = {json.dumps(neighbors_all, ensure_ascii=False)};
      var centerLabels = {json.dumps(center_labels, ensure_ascii=False)};
      var xRanges = {json.dumps(x_ranges, ensure_ascii=False)};
      var yRanges = {json.dumps(y_ranges, ensure_ascii=False)};
      var propCols = {json.dumps(PROP_COLS, ensure_ascii=False)};

      function copyNow(){{
        try {{
          if (navigator.clipboard && input.value) {{ navigator.clipboard.writeText(input.value); }}
          else {{ input.select && input.select(); document.execCommand('copy'); }}
        }} catch(e){{}}
      }}
      btn.addEventListener('click', copyNow);

      // 填充下拉
      centerLabels.forEach(function(lab, i){{ var opt=document.createElement('option'); opt.value=i; opt.textContent=lab; sel.appendChild(opt); }});

      function setVisible(i){{
        var vis = []; var total = centerLabels.length * 3; for (var t=0;t<total;t++) vis.push(false);
        vis[3*i]=true; vis[3*i+1]=true; vis[3*i+2]=true;
        if (gd && gd.data) Plotly.restyle(gd, 'visible', vis);
        var title = 'KNN | center: ' + centerLabels[i];
        Plotly.relayout(gd, {{'title.text': title, 'xaxis.range': xRanges[i], 'yaxis.range': yRanges[i]}});
        renderTable(neighborsAll[i]);
      }}

      function renderTable(rows){{
        var thead = document.getElementById('thead');
        var tbody = document.getElementById('tbody');
        thead.innerHTML=''; tbody.innerHTML='';
        var hdrs = ['名称','SMILES','距离'].concat(propCols);
        var tr = document.createElement('tr');
        hdrs.forEach(function(h){{ var th=document.createElement('th'); th.textContent=h; tr.appendChild(th); }});
        var th2=document.createElement('th'); th2.textContent='操作'; tr.appendChild(th2); thead.appendChild(tr);
        rows.forEach(function(r){{
          var trb=document.createElement('tr');
          var cells=[r.display, r.SMILES, (r.dist!=null? r.dist.toFixed(4) : '-')];
          propCols.forEach(function(c){{ var v=r[c]; cells.push(v==null? '-' : (typeof v==='number'? v.toFixed(4): String(v))); }});
          cells.forEach(function(v){{ var td=document.createElement('td'); td.textContent=v; trb.appendChild(td); }});
          var td=document.createElement('td'); var b=document.createElement('button'); b.className='btn-copy'; b.textContent='复制'; b.addEventListener('click', function(){{ input.value=r.SMILES; copyNow(); }}); td.appendChild(b); trb.appendChild(td);
          tbody.appendChild(trb);
        }});
      }}

      if (gd && gd.on){{ gd.on('plotly_click', function(ev){{ try{{ var cd = ev.points && ev.points[0] && ev.points[0].customdata; if (cd && cd.length>=2){{ input.value=cd[1]; copyNow(); }} }}catch(e){{}} }}); }}

      sel.addEventListener('change', function(){{ setVisible(parseInt(this.value,10)||0); }});
      sel.value='0'; setVisible(0);
    }})();
  </script>
</body>
</html>"""

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(fancy_page)
    print(f"已生成交互式 HTML：{out_html}")
    return

    page = """<!DOCTYPE html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\" />
  <title>KNN neighbors</title>
  <style>
    body {{ font-family: Arial, sans-serif; }}
    #panel {{ margin: 10px 0 16px 0; }}
    #info {{ margin-top: 10px; }}
    #smiles_text {{ width: 80%; font-family: monospace; }}
    .small {{ color: #666; font-size: 12px; }}
  </style>
</head>
<body>
  <div id=\"panel\" class=\"small\">提示：点击图中的任意点将在下方显示该分子的 SMILES，并自动复制到剪贴板。</div>
  {fig_html}
  <div id=\"info\">SMILES: <input id=\"smiles_text\" readonly />
    <button id=\"copy_btn\">复制</button>
  </div>
  <script>
    (function(){{
      var gd = document.getElementById('{div_id}');
      var input = document.getElementById('smiles_text');
      var btn = document.getElementById('copy_btn');
      function copyNow(){{
        try {{
          if (navigator.clipboard && input.value) {{
            navigator.clipboard.writeText(input.value);
          }} else {{
            input.select && input.select();
            document.execCommand('copy');
          }}
        }} catch(e) {{}}
      }}
      btn.addEventListener('click', copyNow);
      if (gd && gd.on) {{
        gd.on('plotly_click', function(ev) {{
          try {{
            var cd = ev.points && ev.points[0] && ev.points[0].customdata;
            if (cd && cd.length >= 2) {{
              input.value = cd[1]; // [显示名, SMILES]
              copyNow();
            }}
          }} catch (e) {{}}
        }});
      }}
    }})();
  </script>
</body>
</html>"""

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"已生成交互式 HTML：{out_html}")


def main_legacy():
    args = parse_args()

    # 美化版页面：两栏布局（左图右表），外部下拉选择中心分子，点击点复制 SMILES
    page = """<!DOCTYPE html>
<html lang=\"zh-CN\">
<head>
  <meta charset=\"utf-8\" />
  <title>KNN neighbors</title>
  <style>
    :root {{ --bg:#f7f9fc; --panel:#ffffff; --border:#e6eaf0; --text:#2b2b2b; --muted:#6b7280; --btn:#2563eb; --btn-hover:#1d4ed8; }}
    html, body {{ background: var(--bg); color: var(--text); margin: 0; padding: 0; font-family: \"Segoe UI\", Inter, Roboto, Arial, sans-serif; }}
    h1 {{ font-size: 22px; margin: 12px 0 8px; }}
    .subtitle {{ color: var(--muted); font-size: 13px; margin-bottom: 12px; }}
    #container {{ display: flex; gap: 16px; padding: 16px; }}
    #left {{ flex: 1 1 auto; background: var(--panel); border:1px solid var(--border); border-radius: 10px; padding: 12px; }}
    #right {{ width: 400px; background: var(--panel); border:1px solid var(--border); border-radius: 10px; padding: 12px; }}

# 重新定义 main，覆盖上面的草稿版本，使用已实现的 build_interactive_knn 生成美化版页面
def main():
    args = parse_args()
    df = read_combined(args.combined)
    tdf = read_template(args.template)

    # 模板 SMILES -> 索引
    smi_set = set(tdf["SMILES"].astype(str))
    template_idxs = [i for i, smi in enumerate(df["SMILES"].astype(str)) if smi in smi_set]
    if not template_idxs:
        # 回退：source==template2
        template_idxs = df.index[df["source"].astype(str).eq("template2")].tolist()
    if not template_idxs:
        raise ValueError("在合并表中没有找到模板分子，请检查 SMILES 一致性或 source 列")

    # 2D 底图 & 2D KNN（在展示空间上计算近邻）
    xy = fit_embed(df, args.scaler, args.method, args.n_neighbors, args.min_dist)
    knn_idx, knn_dist = compute_knn_indices_2d(xy, args.k)

    build_interactive_knn(df, xy, template_idxs, knn_idx, knn_dist, {}, args.k, args.out_html, args.inline_js)

    #panel {{ background:#fff7ed; border:1px solid #ffedd5; color:#92400e; padding:8px 10px; border-radius:8px; margin: 8px 0 12px; }}
    #toolbar {{ display:flex; align-items:center; gap:8px; margin-bottom: 8px; }}
    select {{ border:1px solid var(--border); border-radius:6px; padding:6px 8px; }}
    #info {{ display:flex; align-items:center; gap:8px; margin: 10px 0 6px; }}
    #smiles_text {{ flex:1 1 auto; padding:6px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", monospace; border:1px solid var(--border); border-radius:6px; }}
    #copy_btn {{ background: var(--btn); color:#fff; border:none; border-radius:6px; padding:6px 10px; cursor:pointer; }}
    #copy_btn:hover {{ background: var(--btn-hover); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }}
    thead th {{ background: #f3f4f6; position: sticky; top: 0; z-index: 1; }}
    tbody tr:hover {{ background: #fafafa; }}
    .btn-copy {{ background: #e5e7eb; border:1px solid var(--border); border-radius:5px; padding: 2px 6px; cursor:pointer; }}
    .btn-copy:hover {{ background: #e2e8f0; }}
    @media (max-width: 1100px) {{ #container {{ flex-direction: column; }} #right {{ width: 100%; }} }}
  </style>
</head>
<body>
  <div id=\"container\">
    <div id=\"left\">
      <h1>KNN neighbors</h1>
      <div class=\"subtitle\">选择中心分子，图中高亮其最近邻；点击任意点可复制 SMILES。</div>
      <div id=\"toolbar\"><label for=\"center_sel\">中心分子：</label> <select id=\"center_sel\"></select></div>
      <div id=\"panel\">提示：点击图中的任意点将在下方显示该分子的 SMILES，并自动复制到剪贴板。</div>
      {fig_html}
      <div id=\"info\">SMILES: <input id=\"smiles_text\" readonly />
        <button id=\"copy_btn\">复制</button>
      </div>
    </div>
    <div id=\"right\">
      <h2 style=\"margin:0 0 8px 0; font-size:18px;\">最近邻列表</h2>
      <div class=\"subtitle\">显示当前中心的 K 个近邻；可点击复制每行的 SMILES。</div>
      <div style=\"max-height: 560px; overflow:auto;\">
        <table id=\"neighbor_table\">
          <thead id=\"thead\"></thead>
          <tbody id=\"tbody\"></tbody>
        </table>
      </div>
    </div>
  </div>
  <script>
    (function(){{
      var gd = document.getElementById('{div_id}');
      var input = document.getElementById('smiles_text');
      var btn = document.getElementById('copy_btn');
      var sel = document.getElementById('center_sel');

      var neighborsAll = {json.dumps(neighbors_all, ensure_ascii=False)};
      var centerLabels = {json.dumps(center_labels, ensure_ascii=False)};
      var xRanges = {json.dumps(x_ranges, ensure_ascii=False)};
      var yRanges = {json.dumps(y_ranges, ensure_ascii=False)};
      var propCols = {json.dumps(PROP_COLS, ensure_ascii=False)};

      function copyNow(){{
        try {{
          if (navigator.clipboard && input.value) {{ navigator.clipboard.writeText(input.value); }}
          else {{ input.select && input.select(); document.execCommand('copy'); }}
        }} catch(e){{}}
      }}
      btn.addEventListener('click', copyNow);

      // 填充下拉
      centerLabels.forEach(function(lab, i){{ var opt=document.createElement('option'); opt.value=i; opt.textContent=lab; sel.appendChild(opt); }});

      function setVisible(i){{
        var vis = []; var total = centerLabels.length * 3; for (var t=0;t<total;t++) vis.push(false);
        vis[3*i]=true; vis[3*i+1]=true; vis[3*i+2]=true;
        if (gd && gd.data) Plotly.restyle(gd, 'visible', vis);
        var title = 'KNN | center: ' + centerLabels[i];
        Plotly.relayout(gd, {{'title.text': title, 'xaxis.range': xRanges[i], 'yaxis.range': yRanges[i]}});
        renderTable(neighborsAll[i]);
      }}

      function renderTable(rows){{
        var thead = document.getElementById('thead');
        var tbody = document.getElementById('tbody');
        thead.innerHTML=''; tbody.innerHTML='';
        var hdrs = ['名称','SMILES','距离'].concat(propCols);
        var tr = document.createElement('tr');
        hdrs.forEach(function(h){{ var th=document.createElement('th'); th.textContent=h; tr.appendChild(th); }});
        var th2=document.createElement('th'); th2.textContent='操作'; tr.appendChild(th2); thead.appendChild(tr);
        rows.forEach(function(r){{
          var trb=document.createElement('tr');
          var cells=[r.display, r.SMILES, (r.dist!=null? r.dist.toFixed(4) : '-')];
          propCols.forEach(function(c){{ var v=r[c]; cells.push(v==null? '-' : (typeof v==='number'? v.toFixed(4): String(v))); }});
          cells.forEach(function(v){{ var td=document.createElement('td'); td.textContent=v; trb.appendChild(td); }});
          var td=document.createElement('td'); var b=document.createElement('button'); b.className='btn-copy'; b.textContent='复制'; b.addEventListener('click', function(){{ input.value=r.SMILES; copyNow(); }}); td.appendChild(b); trb.appendChild(td);
          tbody.appendChild(trb);
        }});
      }}

      if (gd && gd.on){{ gd.on('plotly_click', function(ev){{ try{{ var cd = ev.points && ev.points[0] && ev.points[0].customdata; if (cd && cd.length>=2){{ input.value=cd[1]; copyNow(); }} }}catch(e){{}} }}); }}

      sel.addEventListener('change', function(){{ setVisible(parseInt(this.value,10)||0); }});
      sel.value='0'; setVisible(0);
    }})();
  </script>
</body>
</html>"""

    df = read_combined(args.combined)
    tdf = read_template(args.template)

    # 模板 SMILES -> 索引
    smi_set = set(tdf["SMILES"].astype(str))
    template_idxs = [i for i, smi in enumerate(df["SMILES"].astype(str)) if smi in smi_set]
    if not template_idxs:
        # 回退：source==template2
        template_idxs = df.index[df["source"].astype(str).eq("template2")].tolist()
    if not template_idxs:
        raise ValueError("在合并表中没有找到模板分子，请检查 SMILES 一致性或 source 列")

    # 2D 底图 & 2D KNN（在展示空间上计算近邻）
    xy = fit_embed(df, args.scaler, args.method, args.n_neighbors, args.min_dist)
    knn_idx, knn_dist = compute_knn_indices_2d(xy, args.k)

    name_map = {s: n for s, n in zip(tdf["SMILES"].astype(str), tdf["Name"].astype(str))}
    build_interactive_knn(df, xy, template_idxs, knn_idx, knn_dist, name_map, args.k, args.out_html, args.inline_js)


# 最终入口：简洁地调用我们已经实现的构建函数
def main():
    args = parse_args()
    df = read_combined(args.combined)
    tdf = read_template(args.template)

    # 1) 严格按照模板文件的顺序收集中心 SMILES，并按 SMILES 去重
    templ_smiles_order = []
    seen = set()
    for smi in tdf["SMILES"].astype(str).tolist():
        if smi not in seen:
            templ_smiles_order.append(smi)
            seen.add(smi)

    name_map = {s: n for s, n in zip(tdf["SMILES"].astype(str), tdf["Name"].astype(str))}

    # 2) 在合并表中为每个模板 SMILES 选择一条记录作为中心：优先 source==template2，其次第一条
    smi_series = df["SMILES"].astype(str)
    src_series = df.get("source", "existing").astype(str)
    template_idxs = []
    for smi in templ_smiles_order:
        cands = smi_series.eq(smi).to_numpy().nonzero()[0].tolist()
        if not cands:
            continue
        pref = [i for i in cands if src_series.iloc[i] == "template2"]
        template_idxs.append(pref[0] if pref else cands[0])

    if not template_idxs:
        raise ValueError("在合并表中没有找到模板分子，请检查 SMILES 一致性或 source 列")

    # 2D 底图 & 2D KNN（在展示空间上计算近邻；嵌入不含 gap）
    xy = fit_embed(df, args.scaler, args.method, args.n_neighbors, args.min_dist)
    knn_idx, knn_dist = compute_knn_indices_2d(xy, args.k)

    # 仅以模板分子为中心导出 topK 邻居（SMILES）
    try:
        save_topk_neighbors_csv(
            df,
            knn_idx,
            knn_dist,
            args.out_neighbors_csv,
            topk=args.neighbors_k,
            centers=template_idxs,
            name_map=name_map,
        )
        print(f"已导出（模板为中心）top{args.neighbors_k} 邻居到：{args.out_neighbors_csv}")
    except Exception as e:
        print(f"导出 topK 邻居 CSV 失败：{e}")

    build_interactive_knn(df, xy, template_idxs, knn_idx, knn_dist, name_map, args.k, args.out_html, args.inline_js)


if __name__ == "__main__":
    main()

