#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Gaussian log 文件中提取分子性质
提取内容：偶极矩、HOMO、LUMO、LUMO-HOMO 能隙、极化率
输出格式：JSON 文件，包含分子名称和对应的这些性质
"""

import os
import re
import json
import glob
from pathlib import Path


def extract_dipole_moment(log_content):
    """
    从 log 文件中提取偶极矩（单位：Debye）

    在 Gaussian 输出中查找：
    Dipole moment (field-independent basis, Debye):
       X=             -0.6128    Y=              1.0110    Z=              1.2827  Tot=              1.7444

    返回总偶极矩值（Tot 列）
    """
    # 修正：放松空格限制，允许0个或多个空格
    pattern = r'Dipole moment \(field-independent basis, Debye\):\s*X=\s*([-\d.]+)\s*Y=\s*([-\d.]+)\s*Z=\s*([-\d.]+)\s*Tot=\s*([-\d.]+)'
    matches = re.findall(pattern, log_content)

    if matches:
        # 取最后一个匹配（通常是频率计算后的最终值）
        last_match = matches[-1]
        dipole_moment = float(last_match[3])  # Tot 值
        return dipole_moment

    return None


def extract_polarizability(log_content):
    """
    从 log 文件中提取极化率（单位：Bohr³）

    在 Gaussian 输出中查找：
    Isotropic polarizability:    55.02 Bohr**3.
    或
    Exact polarizability:  64.704   7.143  53.673   0.112   0.529  46.680

    返回各向同性极化率（平均值）
    """
    # 方法1：查找静态极化率（无W参数）
    pattern1 = r'Isotropic polarizability:\s+([\d.]+)\s+Bohr\*\*3'
    matches1 = re.findall(pattern1, log_content)

    if matches1:
        return float(matches1[-1])

    # 方法2：从 Exact polarizability 计算各向同性值
    # 格式：Exact polarizability:  64.704   7.143  53.673   0.112   0.529  46.680
    # 这是一个对称矩阵的上三角形式：α_xx, α_xy, α_yy, α_xz, α_yz, α_zz
    # 正确顺序：第1个是α_xx，第3个是α_yy，第6个是α_zz
    pattern2 = r'Exact polarizability:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)'
    matches2 = re.findall(pattern2, log_content)

    if matches2:
        last_match = matches2[-1]
        alpha_xx = float(last_match[0])  # 第1个：α_xx
        alpha_yy = float(last_match[2])  # 第3个：α_yy（修正）
        alpha_zz = float(last_match[5])  # 第6个：α_zz（修正）
        # 各向同性极化率 = (α_xx + α_yy + α_zz) / 3
        isotropic_alpha = (alpha_xx + alpha_yy + alpha_zz) / 3.0
        return isotropic_alpha

    return None


def extract_homo_lumo_gap(log_content):
    """
    从 log 文件中提取 HOMO-LUMO 能隙（单位：eV）

    在 Gaussian 输出中查找占据轨道和虚轨道的特征值：
    Alpha  occ. eigenvalues --  -19.19198 -19.19100 ... -0.25204
    Alpha virt. eigenvalues --    0.02706   0.08519 ...

    注意：
    1. 轨道能量可能跨多行显示，需要处理多行情况
    2. log 文件中可能有多次迭代，只提取最后一次迭代的数据

    HOMO = 最高占据轨道能量（最后一个 occ eigenvalue）
    LUMO = 最低虚轨道能量（第一个 virt eigenvalue）
    Gap = LUMO - HOMO（单位：Hartree，需转换为 eV）

    转换系数：1 Hartree = 27.211386 eV

    对于开壳层分子，优先使用 Beta 轨道（若存在）
    """
    def extract_eigenvalues_after_last_state(log_content, spin_type, orbital_type):
        """
        提取最后一次迭代的特征值（处理多行情况）
        spin_type: 'Alpha' 或 'Beta'
        orbital_type: 'occ' 或 'virt'
        返回：特征值的列表
        """
        # 首先找到最后一个"The electronic state is"的位置
        state_pattern = r'The electronic state is'
        state_matches = list(re.finditer(state_pattern, log_content))

        if not state_matches:
            return []

        # 获取最后一个"The electronic state is"之后的内容
        last_state_pos = state_matches[-1].start()
        content_after_last_state = log_content[last_state_pos:]

        # 在最后一个状态之后查找轨道特征值
        pattern = rf'{spin_type}\s+{orbital_type}\.?\s+eigenvalues\s+--\s+([-\d.\s]+)'
        matches = re.findall(pattern, content_after_last_state)

        if not matches:
            return []

        # 合并所有匹配的特征值字符串
        all_values_str = ' '.join(matches)

        # 将字符串转换为浮点数列表
        eigenvalues = [float(x) for x in all_values_str.split() if x.strip()]

        return eigenvalues

    # 提取最后一次迭代的 Alpha 轨道特征值
    alpha_occ_values = extract_eigenvalues_after_last_state(log_content, 'Alpha', 'occ')
    alpha_virt_values = extract_eigenvalues_after_last_state(log_content, 'Alpha', 'virt')

    # 提取最后一次迭代的 Beta 轨道特征值（用于开壳层分子）
    beta_occ_values = extract_eigenvalues_after_last_state(log_content, 'Beta', 'occ')
    beta_virt_values = extract_eigenvalues_after_last_state(log_content, 'Beta', 'virt')

    # 优先使用 Beta 轨道（开壳层分子），否则使用 Alpha 轨道（闭壳层分子）
    if beta_occ_values and beta_virt_values:
        homo_au = beta_occ_values[-1]  # 最后一个占据轨道
        lumo_au = beta_virt_values[0]  # 第一个虚轨道
    elif alpha_occ_values and alpha_virt_values:
        homo_au = alpha_occ_values[-1]  # 最后一个占据轨道
        lumo_au = alpha_virt_values[0]  # 第一个虚轨道
    else:
        return None

    # 计算能隙（Hartree 单位）
    gap_au = lumo_au - homo_au

    # 转换为 eV
    hartree_to_ev = 27.211386
    gap_ev = gap_au * hartree_to_ev

    return gap_ev



def extract_homo_lumo_values(log_content):
    """
    仅在“最后一次电子态”之后的内容中提取 HOMO、LUMO（单位：eV），避免中间迭代值。
    步骤：
    - 找到最后一个“The electronic state is …”作为锚点，仅在其后的文本中检索；
    - 收集 multi-line 轨道能量：Alpha/Beta occ./virt. eigenvalues（大小写不敏感，occ/virt 后的点号可选）；
    - 若存在 Beta 的 occ/virt（开壳层），优先使用 Beta，否则使用 Alpha；
    - HOMO 取最后一个 occ 值（Hartree），LUMO 取第一个 virt 值（Hartree）；
    - 转换为 eV：乘以 27.211386；
    - 返回 (homo_ev, lumo_ev)。若无法解析，返回 (None, None)。
    """
    # 1) 锚定最后一次电子态
    state_matches = list(re.finditer(r'The\s+electronic\s+state\s+is', log_content, flags=re.IGNORECASE))
    if not state_matches:
        return None, None
    last_pos = state_matches[-1].start()
    window = log_content[last_pos:]

    # 2) 在窗口内匹配 eigenvalues（兼容 occ/virt 与 occ./virt. 两种）
    def find_eigs(content_window, spin_type, orbital_type):
        pattern = rf'{spin_type}\s+{orbital_type}\.?' \
                  rf'\s+eigenvalues\s+--\s+([\-\d.\s]+)'
        matches = re.findall(pattern, content_window, flags=re.IGNORECASE)
        if not matches:
            return []
        all_values_str = ' '.join(matches)
        vals = []
        for tok in all_values_str.split():
            tok = tok.strip()
            if not tok:
                continue
            try:
                vals.append(float(tok))
            except Exception:
                pass
        return vals

    alpha_occ = find_eigs(window, 'Alpha', 'occ')
    alpha_vir = find_eigs(window, 'Alpha', 'virt')
    beta_occ  = find_eigs(window, 'Beta',  'occ')
    beta_vir  = find_eigs(window, 'Beta',  'virt')

    if beta_occ and beta_vir:
        homo_au = beta_occ[-1]
        lumo_au = beta_vir[0]
    elif alpha_occ and alpha_vir:
        homo_au = alpha_occ[-1]
        lumo_au = alpha_vir[0]
    else:
        return None, None

    # 3) Hartree -> eV
    hartree_to_ev = 27.211386
    homo_ev = homo_au * hartree_to_ev
    lumo_ev = lumo_au * hartree_to_ev
    return homo_ev, lumo_ev


def extract_molecule_name(log_filename):
    """
    从 log 文件名中提取分子名称
    例如：14-Dioxane.log -> 14-Dioxane
    """
    basename = os.path.basename(log_filename)
    molecule_name = os.path.splitext(basename)[0]
    return molecule_name


def process_log_file(log_filepath):
    """
    处理单个 log 文件，提取所有性质

    返回：{
        'molecule_name': str,
        'dipole_moment': float (Debye),
        'homo': float (eV),
        'lumo': float (eV),
        'lumo_homo_gap': float (eV),
        'polarizability': float (Bohr³)
    }
    """
    try:
        with open(log_filepath, 'r', encoding='utf-8', errors='ignore') as f:
            log_content = f.read()
    except Exception as e:
        print(f"❌ 无法读取文件 {log_filepath}: {e}")
        return None

    molecule_name = extract_molecule_name(log_filepath)

    dipole = extract_dipole_moment(log_content)
    homo_ev, lumo_ev = extract_homo_lumo_values(log_content)
    gap = (lumo_ev - homo_ev) if (homo_ev is not None and lumo_ev is not None) else None
    polarizability = extract_polarizability(log_content)

    if (dipole is None) or (homo_ev is None) or (lumo_ev is None) or (gap is None) or (polarizability is None):
        print(f"⚠️  {molecule_name}: 缺少某些性质")
        print(f"   偶极矩: {dipole}, HOMO: {homo_ev}, LUMO: {lumo_ev}, 能隙: {gap}, 极化率: {polarizability}")
        return None

    return {
        'molecule_name': molecule_name,
        'dipole_moment': round(dipole, 6),
        'homo': round(homo_ev, 6),
        'lumo': round(lumo_ev, 6),
        'lumo_homo_gap': round(gap, 6),
        'polarizability': round(polarizability, 6)
    }


def main():
    """
    主函数：扫描 gjf_files 目录下的所有 .log 文件
    提取性质并输出为 JSON 文件
    """
    # 查找所有 log 文件
    gjf_dir = Path(r'C:\Users\94716\copies\edge-set-attention\dm\gjf_files_2')

    if not gjf_dir.exists():
        print(f"❌ 目录不存在: {gjf_dir}")
        return

    log_files = sorted(gjf_dir.glob('*.log'))

    if not log_files:
        print(f"❌ 在 {gjf_dir} 中未找到 .log 文件")
        return

    print(f"📂 找到 {len(log_files)} 个 log 文件")
    print("=" * 70)

    results = []

    for log_file in log_files:
        print(f"📄 处理: {log_file.name}")

        result = process_log_file(str(log_file))

        if result:
            results.append(result)
            print(f"   ✓ 偶极矩: {result['dipole_moment']} D")
            print(f"   ✓ HOMO: {result['homo']} eV")
            print(f"   ✓ LUMO: {result['lumo']} eV")
            print(f"   ✓ 能隙: {result['lumo_homo_gap']} eV")
            print(f"   ✓ 极化率: {result['polarizability']} Bohr³")
        else:
            print(f"   ✗ 提取失败")

        print()

    # 输出 JSON 文件
    output_file = Path(r'C:\Users\94716\copies\edge-set-attention\dm\gjf_files_2\extracted_properties.json')

    output_data = {
        'total_molecules': len(results),
        'unit_info': {
            'dipole_moment': 'Debye',
            'homo': 'eV',
            'lumo': 'eV',
            'lumo_homo_gap': 'eV',
            'polarizability': 'Bohr³'
        },
        'molecules': results
    }

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print("=" * 70)
        print(f"✅ 成功提取 {len(results)} 个分子的性质")
        print(f"📊 输出文件: {output_file}")
        print()
        print("输出格式示例:")
        print(json.dumps(output_data['molecules'][0] if results else {}, indent=2))

    except Exception as e:
        print(f"❌ 无法写入输出文件: {e}")


if __name__ == '__main__':
    main()

