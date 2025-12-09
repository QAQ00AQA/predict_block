#!/bin/bash
#SBATCH --job-name=DM               # 设置作业名称
#SBATCH --output=out.dat              # 设置标准输出文件
#SBATCH --error=err.dat               # 设置错误输出文件
#SBATCH --partition=cpu               # 使用 cpu 队列
#SBATCH --nodes=1                     # 设置使用节点数（单节点）
#SBATCH --ntasks=1                    # 设置任务数（通常为1，Gaussian 只需一个任务）
#SBATCH --cpus-per-task=16            # 设置每个任务的CPU核心数（根据实际需求调整）
#SBATCH --time=7200                   # 设置最大运行时间（可以根据实际需求调整）

# 进入作业提交目录
cd $SLURM_SUBMIT_DIR

# 加载 Gaussian 16 环境
export g16root=/public/software       # 设置 Gaussian 安装目录
export GAUSS_SCRDIR=/public/software/g16/scratch  # 设置 Gaussian 临时文件目录
source /public/software/g16/bsd/g16.profile   # 加载 Gaussian 16 配置文件



# 遍历当前目录下所有的 .gjf 文件并提交任务
for gjf_file in *.gjf; do
    # 检查文件是否存在，以防没有匹配到任何 .gjf 文件
    if [ -f "$gjf_file" ]; then
        echo "Submitting Gaussian job for $gjf_file"
        # 运行 g16，它会自动生成同名的 .log 输出文件
        g16 "$gjf_file"
    fi
done

echo "All jobs submitted."

