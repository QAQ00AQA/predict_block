#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比预测值和实际值，计算误差并绘制可视化图表
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_data():
    """加载实际值、预测值，并加载模板 CSV 以建立名称↔SMILES 映射"""
    # 加载实际值
    actual_file = Path(r'C:\Users\94716\copies\edge-set-attention\dm\gjf_files_2\extracted_properties.json')
    with open(actual_file, 'r', encoding='utf-8') as f:
        actual_data = json.load(f)

    # 加载预测值
    pred_file = Path(r'C:\Users\94716\copies\edge-set-attention\dm\predict.json')
    with open(pred_file, 'r', encoding='utf-8') as f:
        pred_data = json.load(f)

    # 从模板 CSV 建立名称到 SMILES 的映射（用于把仅有 SMILES 的预测与仅有名称的实际值匹配起来）
    template_csv = pred_file.parent / 'molecules_template_2.csv'
    name_to_smiles = {}
    try:
        if template_csv.is_file():
            df_map = pd.read_csv(template_csv)
            name_col = None
            for cand in ('molecule_id', 'name', 'molecule'):
                if cand in df_map.columns:
                    name_col = cand
                    break
            smi_col = None
            for cand in ('SMILES', 'smiles', 'Smiles'):
                if cand in df_map.columns:
                    smi_col = cand
                    break
            if name_col and smi_col:
                for _, r in df_map.iterrows():
                    nm = str(r[name_col]).strip()
                    smi = str(r[smi_col]).strip()
                    if nm and smi and nm.lower() not in name_to_smiles:
                        name_to_smiles[nm.lower()] = smi
    except Exception:
        pass

    return actual_data, pred_data, name_to_smiles


def _to_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def create_comparison_dataframe(actual_data, pred_data, name_to_smiles: dict[str, str] | None = None):
    """创建对比数据框
    - 兼容两种 predict.json 结构（老: predictions.value；新: 扁平）
    - 支持通过模板 CSV 的名称→SMILES 映射来对齐（实际值只有名称、预测只有 SMILES 的情况）
    - 自动清洗 SMILES（strip 空白）
    - 新增对 homo 与 lumo 的对齐比较
    """
    name_to_smiles = name_to_smiles or {}

    # 实际值：记录名称与 SMILES（SMILES 若缺失，尝试从映射补全）
    actual_rows = []
    for mol in actual_data.get('molecules', []):
        name = mol.get('molecule_name') or mol.get('name') or mol.get('molecule')
        smiles = mol.get('smiles') or mol.get('SMILES')
        name_key = str(name).strip().lower() if name else None
        if not smiles and name_key and name_key in name_to_smiles:
            smiles = name_to_smiles[name_key]
        smiles = str(smiles).strip() if smiles else None
        actual_rows.append({
            'name': name,
            'smiles': smiles,
            'mu': _to_float(mol.get('dipole_moment')),
            'gap': _to_float(mol.get('lumo_homo_gap')),
            'alpha': _to_float(mol.get('polarizability')),
            'homo': _to_float(mol.get('homo')),
            'lumo': _to_float(mol.get('lumo')),
        })

    # 预测值：建立名称与 SMILES 两套索引；SMILES 统一 strip
    pred_by_name = {}
    pred_by_smiles = {}
    for mol in pred_data.get('molecules', []):
        # 旧结构：{'molecule_id': 'THF', 'predictions': {'alpha': {'value': ...}}}
        if isinstance(mol.get('predictions'), dict):
            name = mol.get('molecule_id') or mol.get('molecule_name') or mol.get('name')
            smiles = mol.get('smiles') or mol.get('SMILES')
            mu = _to_float(mol['predictions'].get('mu', {}).get('value'))
            gap = _to_float(mol['predictions'].get('gap', {}).get('value'))
            alpha = _to_float(mol['predictions'].get('alpha', {}).get('value'))
            homo = _to_float(mol['predictions'].get('homo', {}).get('value')) if mol['predictions'].get('homo') else np.nan
            lumo = _to_float(mol['predictions'].get('lumo', {}).get('value')) if mol['predictions'].get('lumo') else np.nan
        else:
            # 新结构：{'smiles': 'C1CCOC1', 'alpha': 60, 'mu': ..., 'gap': ..., 'homo': ..., 'lumo': ...}
            name = mol.get('molecule_id') or mol.get('name') or mol.get('molecule')
            smiles = mol.get('smiles') or mol.get('SMILES')
            mu = _to_float(mol.get('mu'))
            gap = _to_float(mol.get('gap'))
            alpha = _to_float(mol.get('alpha'))
            homo = _to_float(mol.get('homo'))
            lumo = _to_float(mol.get('lumo'))
        rec = {'mu': mu, 'gap': gap, 'alpha': alpha, 'homo': homo, 'lumo': lumo}
        if name:
            pred_by_name[str(name).strip().lower()] = rec
        if smiles:
            pred_by_smiles[str(smiles).strip()] = rec

    # 合并：优先按名称匹配，匹配不到再按 SMILES
    comparison_data = []
    for row in actual_rows:
        name, smiles = row['name'], row['smiles']
        pred_vals = None
        if name and (str(name).strip().lower() in pred_by_name):
            pred_vals = pred_by_name[str(name).strip().lower()]
        elif smiles and (str(smiles).strip() in pred_by_smiles):
            pred_vals = pred_by_smiles[str(smiles).strip()]
        if pred_vals is None:
            continue
        comparison_data.append({
            'molecule': name or smiles,
            'mu_actual': row['mu'],
            'mu_pred': pred_vals['mu'],
            'gap_actual': row['gap'],
            'gap_pred': pred_vals['gap'],
            'alpha_actual': row['alpha'],
            'alpha_pred': pred_vals['alpha'],
            'homo_actual': row['homo'],
            'homo_pred': pred_vals['homo'],
            'lumo_actual': row['lumo'],
            'lumo_pred': pred_vals['lumo'],
        })

    df = pd.DataFrame(comparison_data)

    # 计算误差
    for prop in ['mu', 'gap', 'alpha', 'homo', 'lumo']:
        df[f'{prop}_error'] = df[f'{prop}_pred'] - df[f'{prop}_actual']

    # 计算相对误差（%），对实际值为 0 的样本返回 NaN，避免除零
    eps = 1e-12
    for prop in ['mu', 'gap', 'alpha', 'homo', 'lumo']:
        actual = df[f'{prop}_actual']
        error = df[f'{prop}_error']
        df[f'{prop}_rel_error'] = np.where(np.abs(actual) > eps, (error / np.abs(actual)) * 100.0, np.nan)

    return df


def calculate_metrics(df):
    """计算评估指标（自动忽略 NaN，样本不足时返回 NaN）"""
    metrics = {}

    for prop in ['mu', 'gap', 'alpha', 'homo', 'lumo']:
        actual = df[f'{prop}_actual'].to_numpy(dtype=float)
        pred = df[f'{prop}_pred'].to_numpy(dtype=float)
        error = df[f'{prop}_error'].to_numpy(dtype=float)
        rel_error = df[f'{prop}_rel_error'].to_numpy(dtype=float)

        mask = np.isfinite(actual) & np.isfinite(pred) & np.isfinite(error)
        if mask.sum() < 1:
            metrics[prop] = {
                'MAE': np.nan,
                'RMSE': np.nan,
                'MAPE': np.nan,
                'R²': np.nan,
                'Correlation': np.nan,
                'P-value': np.nan,
            }
            continue

        act = actual[mask]
        prd = pred[mask]
        err = error[mask]
        rel = rel_error[mask]

        # MAE / RMSE
        mae = np.nanmean(np.abs(err))
        rmse = np.sqrt(np.nanmean(err ** 2))

        # MAPE（忽略由于实际值为 0 导致的 NaN）
        mape = np.nanmean(np.abs(rel))

        # R²（样本只有一个或方差为 0 时置为 NaN）
        if act.size >= 2 and np.var(act) > 0:
            ss_res = np.nansum(err ** 2)
            ss_tot = np.nansum((act - np.nanmean(act)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
        else:
            r2 = np.nan

        # 皮尔逊相关（要求样本>=2且非常量）
        try:
            if act.size >= 2 and np.std(act) > 0 and np.std(prd) > 0:
                corr, p_value = stats.pearsonr(act, prd)
            else:
                corr, p_value = (np.nan, np.nan)
        except Exception:
            corr, p_value = (np.nan, np.nan)

        metrics[prop] = {
            'MAE': float(mae) if np.isfinite(mae) else np.nan,
            'RMSE': float(rmse) if np.isfinite(rmse) else np.nan,
            'MAPE': float(mape) if np.isfinite(mape) else np.nan,
            'R²': float(r2) if np.isfinite(r2) else np.nan,
            'Correlation': float(corr) if np.isfinite(corr) else np.nan,
            'P-value': float(p_value) if np.isfinite(p_value) else np.nan,
        }

    return metrics


def plot_error_analysis(df, output_dir):
    """绘制误差分析图（支持 mu/gap/alpha/homo/lumo）"""
    properties = ['mu', 'gap', 'alpha', 'homo', 'lumo']
    prop_names = ['偶极矩 (Debye)', 'LUMO-HOMO能隙 (eV)', '极化率 (Bohr$^3$)', 'HOMO (eV)', 'LUMO (eV)']

    fig_w = max(16, 5 * len(properties))
    fig, axes = plt.subplots(2, len(properties), figsize=(fig_w, 10))
    fig.suptitle('预测值 vs 实际值 - 误差分析', fontsize=16, fontweight='bold')

    for idx, (prop, prop_name) in enumerate(zip(properties, prop_names)):
        # 第一行：预测值 vs 实际值散点图
        ax1 = axes[0, idx]
        actual = df[f'{prop}_actual']
        pred = df[f'{prop}_pred']

        ax1.scatter(actual, pred, s=100, alpha=0.6, edgecolors='black', linewidth=1.5)

        # 添加完美预测线
        if len(actual) > 0 and len(pred) > 0:
            min_val = min(actual.min(), pred.min())
            max_val = max(actual.max(), pred.max())
            ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测')

        # 添加分子名称标签
        for i, mol in enumerate(df['molecule']):
            ax1.annotate(mol, (actual.iloc[i], pred.iloc[i]),
                         fontsize=8, alpha=0.7, xytext=(5, 5),
                         textcoords='offset points')

        ax1.set_xlabel('实际值', fontsize=11, fontweight='bold')
        ax1.set_ylabel('预测值', fontsize=11, fontweight='bold')
        ax1.set_title(f'{prop_name}\n预测 vs 实际', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 第二行：误差柱状图
        ax2 = axes[1, idx]
        error = df[f'{prop}_error']
        colors = ['green' if e > 0 else 'red' for e in error]

        ax2.bar(range(len(df)), error, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
        ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax2.set_xlabel('分子', fontsize=11, fontweight='bold')
        ax2.set_ylabel('误差 (预测 - 实际)', fontsize=11, fontweight='bold')
        ax2.set_title(f'{prop_name}\n误差分布', fontsize=12, fontweight='bold')
        ax2.set_xticks(range(len(df)))
        ax2.set_xticklabels(df['molecule'], rotation=45, ha='right', fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_file = output_dir / 'error_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 误差分析图已保存: {output_file}")
    plt.close()


def plot_residuals(df, output_dir):
    """绘制残差图（支持 mu/gap/alpha/homo/lumo）"""
    properties = ['mu', 'gap', 'alpha', 'homo', 'lumo']
    prop_names = ['偶极矩 (Debye)', 'LUMO-HOMO能隙 (eV)', '极化率 (Bohr$^3$)', 'HOMO (eV)', 'LUMO (eV)']

    fig_w = max(16, 5 * len(properties))
    fig, axes = plt.subplots(1, len(properties), figsize=(fig_w, 5))
    fig.suptitle('残差分析 (预测值 - 实际值)', fontsize=14, fontweight='bold')

    for idx, (prop, prop_name) in enumerate(zip(properties, prop_names)):
        ax = axes[idx]
        actual = df[f'{prop}_actual']
        residuals = df[f'{prop}_error']

        ax.scatter(actual, residuals, s=100, alpha=0.6, edgecolors='black', linewidth=1.5)
        ax.axhline(y=0, color='r', linestyle='--', lw=2)

        # 添加分子名称标签
        for i, mol in enumerate(df['molecule']):
            ax.annotate(mol, (actual.iloc[i], residuals.iloc[i]),
                        fontsize=8, alpha=0.7, xytext=(5, 5),
                        textcoords='offset points')

        ax.set_xlabel('实际值', fontsize=11, fontweight='bold')
        ax.set_ylabel('残差', fontsize=11, fontweight='bold')
        ax.set_title(f'{prop_name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = output_dir / 'residuals_plot.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 残差图已保存: {output_file}")
    plt.close()


def save_error_report(df, metrics, output_dir):
    """保存误差报告"""
    report_file = output_dir / 'error_report.json'
    
    # 计算汇总统计
    summary = {}
    for prop in ['mu', 'gap', 'alpha', 'homo', 'lumo']:
        summary[prop] = {
            'metrics': metrics[prop],
            'error_stats': {
                'mean_error': float(df[f'{prop}_error'].mean()),
                'std_error': float(df[f'{prop}_error'].std()),
                'min_error': float(df[f'{prop}_error'].min()),
                'max_error': float(df[f'{prop}_error'].max()),
                'mean_abs_error': float(np.abs(df[f'{prop}_error']).mean()),
                'mean_rel_error': float(df[f'{prop}_rel_error'].mean())
            }
        }
    
    # 转换为可序列化的格式
    for prop in summary:
        for key in summary[prop]['metrics']:
            if isinstance(summary[prop]['metrics'][key], (np.floating, np.integer)):
                summary[prop]['metrics'][key] = float(summary[prop]['metrics'][key])
    
    report = {
        'summary': summary,
        'detailed_results': df.to_dict('records')
    }
    
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 误差报告已保存: {report_file}")


def print_metrics_table(metrics):
    """打印评估指标表"""
    print("\n" + "="*80)
    print("评估指标汇总")
    print("="*80)
    
    properties = {
        'mu': '偶极矩 (Debye)',
        'gap': 'LUMO-HOMO能隙 (eV)',
        'alpha': '极化率 (Bohr^3)'
    }
    
    for prop, prop_name in properties.items():
        print(f"\n{prop_name}:")
        print(f"  MAE (平均绝对误差):     {metrics[prop]['MAE']:.6f}")
        print(f"  RMSE (均方根误差):      {metrics[prop]['RMSE']:.6f}")
        print(f"  MAPE (平均绝对百分比):  {metrics[prop]['MAPE']:.2f}%")
        print(f"  R² (决定系数):          {metrics[prop]['R²']:.6f}")
        print(f"  相关系数:               {metrics[prop]['Correlation']:.6f}")
        print(f"  P值:                    {metrics[prop]['P-value']:.2e}")


def main():
    """主函数"""
    # 创建输出目录
    output_dir = Path(r'C:\Users\94716\copies\edge-set-attention\dm\valid')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("📊 开始对比预测值和实际值...")
    print("="*80)
    
    # 加载数据
    actual_data, pred_data, name_to_smiles = load_data()
    actual_n = actual_data.get('total_molecules') or len(actual_data.get('molecules', []))
    pred_n = len(pred_data.get('molecules', []))
    print(f"✓ 加载实际值: {actual_n} 个分子")
    print(f"✓ 加载预测值: {pred_n} 个分子")

    # 创建对比数据框（使用模板 CSV 的名称→SMILES 映射增强匹配）
    df = create_comparison_dataframe(actual_data, pred_data, name_to_smiles)
    print(f"✓ 成功匹配: {len(df)} 个分子")
    
    # 计算评估指标
    metrics = calculate_metrics(df)
    print_metrics_table(metrics)
    
    # 绘制图表
    print("\n📈 生成可视化图表...")
    plot_error_analysis(df, output_dir)
    plot_residuals(df, output_dir)
    
    # 保存报告
    save_error_report(df, metrics, output_dir)
    
    # 保存对比数据
    csv_file = output_dir / 'comparison_data.csv'
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"✅ 对比数据已保存: {csv_file}")
    
    print("\n" + "="*80)
    print("✅ 所有分析完成！")
    print(f"📁 输出目录: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()

