"""
根据 molecules_template.csv 生成 GJF 文件（Gaussian 输入文件）

使用方式：
    python analysis/generate_gjf.py [--output_dir gjf_files] [--method B3LYP] [--basis 6-31G]

功能：
    1. 读取 molecules_template.csv 中的分子 SMILES
    2. 使用 RDKit 生成 3D 坐标
    3. 生成 Gaussian GJF 输入文件
    4. 保存到指定文件夹
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ImportError:
    print("错误：需要安装 RDKit")
    print("请运行：pip install rdkit")
    sys.exit(1)


def smiles_to_gjf(molecule_id: str, smiles: str, method: str = "B3LYP", basis: str = "6-31G", 
                  charge: int = 0, multiplicity: int = 1) -> str:
    """
    将 SMILES 字符串转换为 GJF 文件内容
    
    Args:
        molecule_id: 分子 ID
        smiles: SMILES 字符串
        method: 计算方法（默认 B3LYP）
        basis: 基组（默认 6-31G）
        charge: 分子电荷（默认 0）
        multiplicity: 自旋多重度（默认 1）
    
    Returns:
        GJF 文件内容字符串
    """
    # 从 SMILES 创建分子对象
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无法解析 SMILES: {smiles}")
    
    # 添加氢原子
    mol = Chem.AddHs(mol)
    
    # 生成 3D 坐标
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    
    # 获取分子信息
    num_atoms = mol.GetNumAtoms()
    conf = mol.GetConformer()
    
    # 构建 GJF 文件内容
    gjf_content = f"""%chk={molecule_id}.chk
%mem=16GB
%nprocshared=16
#p {method}/{basis} opt freq

{molecule_id} - {smiles}

{charge} {multiplicity}
"""
    
    # 添加原子坐标
    for i in range(num_atoms):
        atom = mol.GetAtomWithIdx(i)
        pos = conf.GetAtomPosition(i)
        symbol = atom.GetSymbol()
        gjf_content += f"{symbol:2s}    {pos.x:12.8f}    {pos.y:12.8f}    {pos.z:12.8f}\n"
    
    # 添加空行和结束标记
    gjf_content += "\n"
    
    return gjf_content


def generate_gjf_files(csv_path: str, output_dir: str = "gjf_files", 
                       method: str = "B3LYP", basis: str = "6-31G") -> None:
    """
    根据 CSV 文件生成 GJF 文件
    
    Args:
        csv_path: CSV 文件路径
        output_dir: 输出文件夹路径
        method: 计算方法
        basis: 基组
    """
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    print(f"📁 输出目录: {output_path.absolute()}")
    print(f"⚙️  计算方法: {method}/{basis}\n")
    
    # 读取 CSV 文件
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {csv_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 错误：读取 CSV 文件失败 - {e}")
        sys.exit(1)
    
    # 检查必要的列
    if 'molecule_id' not in df.columns or 'smiles' not in df.columns:
        print("❌ 错误：CSV 文件必须包含 'molecule_id' 和 'smiles' 列")
        sys.exit(1)
    
    # 过滤掉空行
    df = df.dropna(subset=['molecule_id', 'smiles'])
    
    print(f"📊 找到 {len(df)} 个分子\n")

    planned_count = 0
    success_count = 0
    skipped_count = 0
    error_count = 0

    # 生成 GJF 文件
    for idx, row in df.iterrows():
        molecule_id = str(row['molecule_id']).strip()
        smiles = str(row['smiles']).strip()

        if not molecule_id or not smiles:
            continue

        planned_count += 1
        output_file = output_path / f"{molecule_id}.gjf"
        # 已存在则跳过
        if output_file.exists():
            print(f"[{idx+1}/{len(df)}] 跳过已存在的文件: {output_file}")
            skipped_count += 1
            continue

        try:
            print(f"[{idx+1}/{len(df)}] 处理: {molecule_id:20s} ({smiles})", end=" ... ")

            # 生成 GJF 内容
            gjf_content = smiles_to_gjf(molecule_id, smiles, method, basis)

            # 保存文件
            with open(output_file, 'w') as f:
                f.write(gjf_content)

            print("✓")
            success_count += 1

        except Exception as e:
            print(f"✗ ({str(e)[:50]})")
            error_count += 1

    # 打印总结
    print(f"\n{'='*60}")
    print(f"🧮 总计计划: {planned_count} 个")
    print(f"⏭️ 跳过已存在: {skipped_count} 个")
    print(f"✅ 实际新生成: {success_count} 个")
    if error_count > 0:
        print(f"❌ 失败: {error_count} 个文件")
    print(f"📁 输出位置: {output_path.absolute()}")
    print(f"{'='*60}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="根据 molecules_template.csv 生成 Gaussian GJF 输入文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 使用默认参数
  python analysis/generate_gjf.py
  
  # 指定输出目录和计算方法
  python analysis/generate_gjf.py --output_dir my_gjf_files --method B3LYP --basis 6-31G*
  
  # 使用更高级的基组
  python analysis/generate_gjf.py --basis 6-311++G(d,p)
        """
    )
    
    parser.add_argument(
        "--csv_path",
        type=str,
        default=r"C:\Users\94716\DM\analysis\molecules_template_2.csv",
        help="CSV 文件路径（默认：analysis/molecules_template.csv）"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"C:\Users\94716\DM\analysis\gjf_files_2",
        help="输出文件夹路径（默认：gjf_files）"
    )
    
    parser.add_argument(
        "--method",
        type=str,
        default="B3LYP",
        help="DFT 计算方法（默认：B3LYP）"
    )
    
    parser.add_argument(
        "--basis",
        type=str,
        default="6-31G(2df,p)",
        help="基组（默认：6-31G）"
    )
    
    args = parser.parse_args()
    
    # 生成 GJF 文件
    generate_gjf_files(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        method=args.method,
        basis=args.basis
    )


if __name__ == "__main__":
    main()

