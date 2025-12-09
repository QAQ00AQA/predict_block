# -*- coding: utf-8 -*-
"""
交互式 HTML（生成分子版）：读取 dm/kmeans_clusters_with_template2_plus_generated.csv，
在属性（alpha, mu, homo, lumo, BP, FP, MP）空间上，为模板分子的每个样本展示其 K 近邻，
并在图中用不同样式区分“生成分子(source=generated)”与“已有分子(source!=generated)”。

用法：
  python dm/gen/knn_neighbors_generated_web.py \
    --combined dm/kmeans_clusters_with_template2_plus_generated.csv \
    --template dm/molecules_template_2.csv \
    --k 30 --scaler minmax --method umap \
    --out-html dm/gen/knn_neighbors_generated.html --inline-js
依赖：pip install umap-learn scikit-learn plotly pandas
"""
from __future__ import annotations
import os, argparse, pandas as pd, numpy as np
from pathlib import Path
from string import Template
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.neighbors import NearestNeighbors
import umap, plotly.graph_objects as go, plotly.io as pio

PROP = ["alpha","mu","homo","lumo","BP","FP","MP"]

# ----------------------- IO -----------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", type=str, default=os.path.join("dm","kmeans_clusters_with_template2_plus_generated.csv"))
    ap.add_argument("--template", type=str, default=os.path.join("dm","molecules_template_2.csv"))
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--scaler", type=str, choices=["minmax","standard"], default="minmax")
    ap.add_argument("--method", type=str, choices=["umap","mds","pca"], default="umap")
    ap.add_argument("--n-neighbors", type=int, default=15)
    ap.add_argument("--min-dist", type=float, default=0.1)
    ap.add_argument("--out-html", type=str, default=os.path.join("dm","gen","knn_neighbors_generated.html"))
    ap.add_argument("--inline-js", action="store_true")
    return ap.parse_args()

def read_combined(path:str)->pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "SMILES" not in df.columns: raise ValueError("合并表缺少 SMILES")
    for c in PROP:
        if c not in df.columns: df[c]=np.nan
    # 处理 Name 列：存在则清洗，不存在则用 SMILES
    if "Name" in df.columns:
        tmp = df["Name"].astype(str).str.strip()
        tmp = tmp.replace({"nan": np.nan, "NaN": np.nan, "NAN": np.nan, "None": np.nan, "NULL": np.nan, "null": np.nan, "": np.nan})
        df["Name"] = tmp.fillna(df["SMILES"].astype(str))
    else:
        df["Name"]=df["SMILES"]
    if "cluster" not in df.columns: df["cluster"]= -1
    if "source" not in df.columns: df["source"]="existing"
    # 清洗
    df["SMILES"]=df["SMILES"].astype(str).str.strip()
    df["Name"]=df["Name"].astype(str).str.strip()
    return df.dropna(subset=PROP).reset_index(drop=True)

def read_template(path:str)->pd.DataFrame:
    t = pd.read_csv(path)
    sc = next((c for c in ["SMILES","smiles","Smiles"] if c in t.columns), None)
    if sc is None: raise ValueError("模板缺少 SMILES 列")
    nc = next((c for c in ["molecule_id","Name","name","Molecule","molecule","Title","title","ID","id"] if c in t.columns), None)
    out = pd.DataFrame({"SMILES":t[sc].astype(str).str.strip()})
    if nc:
        name = t[nc].astype(str).str.strip().replace({"nan": np.nan, "NaN": np.nan, "NAN": np.nan, "None": np.nan, "NULL": np.nan, "null": np.nan, "": np.nan})
        out["Name"] = name.fillna(out["SMILES"])
    else:
        out["Name"]=out["SMILES"]
    return out.dropna(subset=["SMILES"]).drop_duplicates("SMILES")

# ------------------- Embed & KNN ------------------
def embed(df:pd.DataFrame, scaler:str, method:str, n_n:int, md:float):
    X = df[PROP].values
    s = MinMaxScaler() if scaler=="minmax" else StandardScaler()
    Xs = s.fit_transform(X)
    if method=="umap": emb = umap.UMAP(n_neighbors=n_n, min_dist=md, random_state=42).fit_transform(Xs)
    elif method=="mds": emb = MDS(n_components=2, random_state=42).fit_transform(Xs)
    else: emb = PCA(n_components=2, random_state=42).fit_transform(Xs)
    return emb, s

def knn_indices(df:pd.DataFrame, scaler:str, k:int):
    X = df[PROP].values
    s = MinMaxScaler() if scaler=="minmax" else StandardScaler(); Xs = s.fit_transform(X)
    k_eff = min(k+1, len(df))
    ind = NearestNeighbors(n_neighbors=k_eff).fit(Xs).kneighbors(Xs, return_distance=False)
    return ind

# -------------- Build interactive figure -----------
def build_html(df:pd.DataFrame, xy:np.ndarray, templ_idx:list[int], knn_idx:np.ndarray, k:int, out_html:str, inline_js:bool, name_map:dict[str,str]|None=None):
    df = df.copy(); df["x"], df["y"] = xy[:,0], xy[:,1]
    df["display"] = df["Name"].where(df["Name"].astype(str).str.strip().ne(""), df["SMILES"])
    # 若提供了模板映射，则覆盖模板中心的显示名称
    if name_map:
        for idx in templ_idx:
            smi = str(df.iloc[idx]["SMILES"]) if 0 <= idx < len(df) else None
            nm = name_map.get(smi) if smi is not None else None
            if nm and str(nm).strip():
                df.at[idx, "display"] = str(nm).strip()
    traces=[]; buttons=[]
    for i, idx in enumerate(templ_idx):
        neigh = [j for j in knn_idx[idx].tolist() if j!=idx][:k]
        sub = df.iloc[neigh].copy(); cen = df.iloc[[idx]]
        gen = sub[sub["source"].eq("generated")]; ex = sub[~sub["source"].eq("generated")]
        # 生成分子：星形+洋红；已有分子：圆点+按cluster着色
        traces += [
            go.Scatter(x=ex["x"],y=ex["y"],mode="markers",name=f"existing (k={len(ex)})",
                       marker=dict(size=9,color=ex["cluster"],colorscale="Plasma",opacity=0.9,line=dict(color="rgba(0,0,0,0.2)",width=0.5)),
                       customdata=np.stack([ex["display"],ex["SMILES"],ex["source"]],1),
                       hovertemplate="<b>%{customdata[0]}</b><br>SMILES=%{customdata[1]}<br>source=%{customdata[2]}<extra></extra>",visible=False),
            go.Scatter(x=gen["x"],y=gen["y"],mode="markers",name=f"generated (k={len(gen)})",
                       marker=dict(size=11,symbol="star",color="#d946ef",opacity=0.95,line=dict(color="#7e22ce",width=1.2)),
                       customdata=np.stack([gen["display"],gen["SMILES"],gen["source"]],1),
                       hovertemplate="<b>%{customdata[0]}</b><br>SMILES=%{customdata[1]}<br>source=%{customdata[2]}<extra></extra>",visible=False),
            go.Scatter(x=cen["x"],y=cen["y"],mode="markers+text",name="center",
                       marker=dict(size=18,symbol="diamond",color="rgba(255,255,255,0.98)",line=dict(color="red",width=3)),
                       text=cen["display"],textposition="top center",
                       customdata=np.stack([cen["display"],cen["SMILES"]],1),
                       hovertemplate="<b>%{customdata[0]}</b><br>SMILES=%{customdata[1]}<extra></extra>",visible=False)
        ]
        # 视窗范围
        allx=np.concatenate([sub["x"].values,cen["x"].values]); ally=np.concatenate([sub["y"].values,cen["y"].values])
        cx,cy=float(cen["x"].values[0]),float(cen["y"].values[0])
        d=max(np.max(np.abs(allx-cx)) if len(allx) else 1.0, np.max(np.abs(ally-cy)) if len(ally) else 1.0)*1.2
        buttons.append(dict(label=f"{cen.iloc[0]['display']} | {cen.iloc[0]['SMILES']}",method="update",
                            args=[{"visible":[j//3==i for j in range(3*len(templ_idx))]},
                                  {"title":f"KNN (k={k}) | center: {cen.iloc[0]['display']} | {cen.iloc[0]['SMILES']}",
                                   "xaxis":{"range":[cx-d,cx+d]},"yaxis":{"range":[cy-d,cy+d]}}]))
    fig=go.Figure(data=traces)
    fig.update_layout(title=f"KNN neighbors (k={k}) | generated vs existing",
                      template="plotly_white",paper_bgcolor="#f7f9fc",plot_bgcolor="#ffffff",
                      showlegend=False,updatemenus=[dict(type="dropdown",x=1.02,y=1.0,buttons=buttons)],
                      height=720,margin=dict(l=60,r=160,t=60,b=60),yaxis_scaleanchor="x",yaxis_scaleratio=1)
    if templ_idx:
        fig.data[0].visible=True; fig.data[1].visible=True; fig.data[2].visible=True
    # 输出 HTML + 复制面板
    div_id="knnfig"
    fig_html=pio.to_html(fig,include_plotlyjs=("inline" if inline_js else "cdn"),full_html=False,div_id=div_id,default_height="720px")
    tpl = Template("""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><title>KNN (generated)</title>
<style>body{background:#f7f9fc;font-family:Segoe UI,Inter,Roboto,Arial}#panel{margin:10px 0 12px;color:#92400e;background:#fff7ed;border:1px solid #ffedd5;padding:8px 10px;border-radius:8px}#bar{margin:8px 0}#s{width:80%;font-family:ui-monospace,Consolas,monospace}</style>
</head><body>
<div id='bar'>提示：右上角下拉切换中心分子；点击图中点会把该分子的 SMILES 写入下方并复制。</div>
$FIG
<div id='panel'>SMILES: <input id='s' readonly> <button id='c'>复制</button> <span style='color:#6b7280;font-size:12px'>紫色星形=生成分子，彩色圆点=已有分子</span></div>
<script>(function(){var g=document.getElementById('$DIV'),s=document.getElementById('s'),b=document.getElementById('c');function cp(){try{if(navigator.clipboard&&s.value){navigator.clipboard.writeText(s.value);}else{s.select&&s.select();document.execCommand('copy');}}catch(e){}}b.addEventListener('click',cp);if(g&&g.on){g.on('plotly_click',function(e){try{var cd=e.points&&e.points[0]&&e.points[0].customdata;if(cd&&cd.length>=2){s.value=cd[1];cp();}}catch(_e){}});}})();</script>
</body></html>""")
    html = tpl.substitute(DIV=div_id, FIG=fig_html)
    Path(os.path.dirname(out_html)).mkdir(parents=True, exist_ok=True)
    with open(out_html,"w",encoding="utf-8") as f: f.write(html)
    print(f"已生成：{out_html}")

# ----------------------- main ---------------------
if __name__=="__main__":
    args=parse_args()
    DF=read_combined(args.combined)
    T=read_template(args.template)

    # 为每个模板 SMILES 选择一个中心索引：优先 source==template2，其次任意第一条
    templ_smiles_order = []
    seen = set()
    for smi in T["SMILES"].astype(str).tolist():
        if smi not in seen:
            templ_smiles_order.append(smi)
            seen.add(smi)

    smi_series = DF["SMILES"].astype(str)
    src_series = DF.get("source", "existing").astype(str)
    templ_idx = []
    for smi in templ_smiles_order:
        cands = smi_series.eq(smi).to_numpy().nonzero()[0].tolist()
        if not cands:
            continue
        pref = [i for i in cands if src_series.iloc[i] == "template2"]
        templ_idx.append(pref[0] if pref else cands[0])

    if not templ_idx:
        raise ValueError("在合并表中没有找到模板分子，请检查 SMILES 一致性或 source 列")
    XY,_=embed(DF,args.scaler,args.method,args.n_neighbors,args.min_dist)
    KNN=knn_indices(DF,args.scaler,args.k)

    # 名称映射：用模板文件里的名称（molecule_id/Name等）覆盖中心显示名
    name_map = {str(s): str(n) for s, n in zip(T["SMILES"].astype(str), T["Name"].astype(str))}
    build_html(DF,XY,templ_idx,KNN,args.k,args.out_html,args.inline_js,name_map=name_map)

