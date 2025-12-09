# -*- coding: utf-8 -*-
"""
预生成推理所需的元数据缓存。

运行此脚本后，所有模型的元数据（特征维度、scaler、全局最大边/节点数）
都会被缓存到对应的 run 目录，后续推理时无需重新加载整个数据集。

用法:
    python dm/generate_inference_cache.py
    python dm/generate_inference_cache.py --force  # 强制重新生成所有缓存
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# 确保能导入项目模块
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dm.predict_missing_properties import (
    PROP_TO_RUN,
    load_model_and_scaler,
    _get_metadata_cache_path,
    read_measured_sets,
    MEASURED_VALUES_CACHE,
)


def main():
    parser = argparse.ArgumentParser(description="预生成推理元数据缓存")
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="强制重新生成所有缓存（即使已存在）",
    )
    parser.add_argument(
        "--props",
        nargs="+",
        default=None,
        help="只处理指定的属性（如 alpha mu gap）。默认处理全部。",
    )
    args = parser.parse_args()

    props_to_process = args.props or list(PROP_TO_RUN.keys())
    
    print("=" * 60)
    print("推理元数据缓存生成工具")
    print("=" * 60)
    print(f"将处理的属性: {props_to_process}")
    print(f"强制重新生成: {args.force}")
    print("=" * 60)

    success_count = 0
    skip_count = 0
    fail_count = 0

    for prop in props_to_process:
        if prop not in PROP_TO_RUN:
            print(f"\n[警告] 未知属性: {prop}，跳过")
            continue
        
        run_dir = PROP_TO_RUN[prop]
        cache_path = _get_metadata_cache_path(run_dir)
        
        print(f"\n{'='*40}")
        print(f"处理属性: {prop}")
        print(f"Run 目录: {run_dir}")
        print(f"缓存路径: {cache_path}")
        
        if cache_path.is_file() and not args.force:
            print(f"[跳过] 缓存已存在，使用 --force 强制重新生成")
            skip_count += 1
            continue
        
        try:
            # 调用 load_model_and_scaler 会自动生成缓存
            print(f"[处理中] 正在加载数据集并生成缓存...")
            model, cfg, max_edge, max_node = load_model_and_scaler(
                run_dir, 
                force_regenerate_cache=args.force
            )
            print(f"[成功] 缓存已生成")
            print(f"  - num_features: {model.num_features if hasattr(model, 'num_features') else 'N/A'}")
            print(f"  - train_global_max_edge: {max_edge}")
            print(f"  - train_global_max_node: {max_node}")
            success_count += 1
            
            # 释放模型内存
            del model
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"[失败] 生成缓存时出错: {e}")
            fail_count += 1

    # 生成 measured values 缓存
    print(f"\n{'='*40}")
    print("处理 measured values 缓存")
    print(f"缓存路径: {MEASURED_VALUES_CACHE}")
    if MEASURED_VALUES_CACHE.is_file() and not args.force:
        print(f"[跳过] 缓存已存在，使用 --force 强制重新生成")
    else:
        try:
            print("[处理中] 正在读取 QM9/BP/MP/FP 数据集并生成缓存...")
            # 删除旧缓存以强制重新生成
            if args.force and MEASURED_VALUES_CACHE.is_file():
                MEASURED_VALUES_CACHE.unlink()
            union, values = read_measured_sets()
            print(f"[成功] measured values 缓存已生成")
            print(f"  - 总分子数: {len(union)}")
            success_count += 1
        except Exception as e:
            print(f"[失败] 生成缓存时出错: {e}")
            fail_count += 1

    print("\n" + "=" * 60)
    print("处理完成！")
    print(f"  成功: {success_count}")
    print(f"  跳过: {skip_count}")
    print(f"  失败: {fail_count}")
    print("=" * 60)

    if fail_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

