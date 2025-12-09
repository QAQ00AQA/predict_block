# -*- coding: utf-8 -*-
"""利用 LLM + PubChem + DuckDuckGo 搜索来评估某个中心分子及其邻居的溶剂潜力。

示例：
  python dm/tools/evaluate_neighbors_with_llm.py \
      --center EC \
      --prompt "重点考虑电化学窗口和化学稳定性" \
      --out dm/analysis/ec_neighbors.json

需要环境变量 OPENAI_API_KEY。可通过 --model 指定模型 ID（默认 gpt-4.1-mini）。
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import pandas as pd
import requests

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover
    raise SystemExit("请先 `pip install openai` 再运行此脚本") from exc

KNN_DEFAULT_CSV = os.path.join("dm", "plots", "knn_neighbors.csv")
DEFAULT_MODEL = "gpt-4.1-mini"

PUBCHEM_PROPS = [
    "MolecularFormula",
    "MolecularWeight",
    "ExactMass",
    "TPSA",
    "XLogP",
    "HBondDonorCount",
    "HBondAcceptorCount",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser("Evaluate neighbor solvents with LLM")
    ap.add_argument("--knn-csv", type=str, default=KNN_DEFAULT_CSV)
    ap.add_argument("--center", type=str, required=True, help="center_name 列中的模板名称")
    ap.add_argument("--prompt", type=str, default="请判断这些分子作为电解液溶剂的潜力。")
    ap.add_argument("--out", type=str, default=os.path.join("dm", "analysis", "neighbor_eval.json"))
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--max-neighbors", type=int, default=10, help="最多纳入的邻居数量")
    ap.add_argument("--temperature", type=float, default=0.2)
    return ap.parse_args()


def load_row(knn_csv: str, center_name: str, max_neighbors: int) -> Dict[str, Any]:
    if not os.path.isfile(knn_csv):
        raise FileNotFoundError(f"找不到 knn CSV：{knn_csv}")
    df = pd.read_csv(knn_csv)
    row = df[df["center_name"].astype(str) == center_name]
    if row.empty:
        raise ValueError(f"未在 {knn_csv} 中找到 center_name={center_name}")
    rec = row.iloc[0].to_dict()
    neighbors = []
    for i in range(1, max_neighbors + 1):
        key = f"neighbor_{i}_smiles"
        smi = rec.get(key)
        if isinstance(smi, float) and pd.isna(smi):
            continue
        if smi:
            neighbors.append({"id": f"{center_name}_n{i}", "smiles": str(smi)})
    return {
        "center_name": rec.get("center_name", center_name),
        "center_smiles": rec.get("center_smiles", ""),
        "neighbors": neighbors,
    }


def fetch_pubchem(smiles: str) -> Dict[str, Any]:
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{}/property/{}/JSON".format(
        requests.utils.quote(smiles, safe=""),
        ",".join(PUBCHEM_PROPS),
    )
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        props = data["PropertyTable"]["Properties"][0]
        return {k: props.get(k) for k in PUBCHEM_PROPS}
    except Exception as exc:  # pragma: no cover
        return {"error": f"PubChem 查询失败: {exc}"}


def duckduckgo_search(query: str) -> str:
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_redirect": 1, "no_html": 1},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        abstract = data.get("AbstractText") or data.get("RelatedTopics", [{}])[0].get("Text")
        return abstract or ""
    except Exception as exc:  # pragma: no cover
        return f"DuckDuckGo 查询失败: {exc}"


def build_context(center: Dict[str, Any], prompt: str) -> Dict[str, Any]:
    enriched_neighbors = []
    for nb in center["neighbors"]:
        pubchem = fetch_pubchem(nb["smiles"])
        snippet = duckduckgo_search(f"{nb['smiles']} electrolyte solvent")
        enriched_neighbors.append({
            "id": nb["id"],
            "smiles": nb["smiles"],
            "pubchem": pubchem,
            "search_snippet": snippet,
        })
        time.sleep(0.3)  # polite to APIs
    return {
        "center": center,
        "neighbors": enriched_neighbors,
        "instructions": prompt,
    }


def call_llm(context: Dict[str, Any], model: str, temperature: float) -> Dict[str, Any]:
    client = OpenAI()
    system_prompt = (
        "你是一名电解液溶剂筛选专家，需结合提供的工具信息评估潜力。"
        " 必须输出 JSON，其中包含 overall_summary、recommendations 列表，每个元素含"
        " {id, smiles, assessment, risk_level, recommendation, suggested_tests}。"
        " 风险等级用 High/Medium/Low。"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps(context, ensure_ascii=False, indent=2),
        },
    ]
    response = client.responses.create(
        model=model,
        input=messages,
        temperature=temperature,
        response_format={"type": "json_object"},
    )
    text_chunks = [chunk["text"] for item in response.output for chunk in item.get("content", []) if chunk["type"] == "output_text"]
    raw = "".join(text_chunks).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_response": raw}


def main():
    args = parse_args()
    center = load_row(args.knn_csv, args.center, args.max_neighbors)
    context = build_context(center, args.prompt)
    result = call_llm(context, args.model, args.temperature)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"已写出 LLM 评估结果：{args.out}")


if __name__ == "__main__":
    main()

