# FlowCritic

[English](README.md) | [中文](README_zh.md)

## 论文简介

**FlowCritic: Bridging Value Estimation with Flow Matching in Reinforcement Learning** 提出了一种用于强化学习的生成式价值估计范式。与仅回归单一标量值不同，FlowCritic 学习一个速度场，将易采样的先验分布传输至自举回报分布，随后通过 ODE 积分按状态生成价值样本。

生成的价值样本在策略优化过程中提供了分布信息。FlowCritic 利用其变异系数（Coefficient of Variation）度量估计噪声，赋予可靠样本更大权重并降低不确定样本的影响；同时结合截断采样与速度场裁剪机制，提升价值学习的鲁棒性。

论文在连续控制仿真任务上验证了该方法，并将训练好的策略成功部署到四足机器人平台上。本仓库包含训练实现以及一个轻量级的运行结果分析工具。

## 关于本实现

> **说明：** 当前仓库提供了论文进一步优化后的实现。通过对模型结构、价值学习稳定性及训练归一化的整体优化，且整体性能更好。

## 仓库结构

```text
src/flow_ppo_pp.py                FlowCritic 训练入口
src/flow_matching_pp.py           流匹配价值模型与采样代码
config/unified_flowcritic_pp.json 统一超参数配置文件
scripts/score_plot_protocol.py    运行结果分析工具
environment.yml                   可复现 Conda 环境配置
README.md / README_zh.md          英文与中文说明文档
```

Isaac Gym、IsaacGymEnvs、仿真器二进制文件以及任务资产属于外部依赖，不包含在本仓库中。

## 环境安装

仓库包含 `environment.yml`，新用户无需预先准备名为 `RLS` 的环境。

### 1. 创建 Conda 环境

在仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate flowcritic
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

该环境文件会安装本版本所需的 Python、PyTorch、CUDA 运行时及相关 Python 依赖包。宿主机需预先安装兼容的 NVIDIA 驱动。

### 2. 安装 Isaac Gym Preview 4

Isaac Gym Preview 4 包含 NVIDIA 二进制文件，不通过 PyPI 或本仓库分发。请前往 [NVIDIA Isaac Gym 官方页面](https://developer.nvidia.com/isaac-gym) 下载，接受 NVIDIA 许可并解压到本地，然后将其 Python 包安装至新环境中：

```bash
pip install -e /path/to/isaacgym/python
```

其中 `/path/to/isaacgym` 为包含 `python/setup.py` 的解压目录。

### 3. 安装 IsaacGymEnvs

从 NVIDIA 官方仓库安装对应版本的任务包：

```bash
git clone https://github.com/NVIDIA-Omniverse/IsaacGymEnvs.git
cd IsaacGymEnvs
git checkout aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3
pip install -e .
cd ..
```

上述固定提交对应本版本使用的 IsaacGymEnvs 1.5.1 源码。

### 4. 验证安装

注意必须在导入 PyTorch 之前导入 Isaac Gym：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python - <<'PY'
import isaacgym
import isaacgymenvs
import torch

print("Isaac Gym and IsaacGymEnvs imported successfully")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
PY
```

在运行 FlowCritic 之前，建议按 NVIDIA 官方说明先运行一个解压包内的 Isaac Gym 示例。若示例无法启动，请先排查仿真器、驱动或 Vulkan 安装问题。

## 运行训练

在仓库根目录使用统一配置文件和目标 Isaac Gym 任务名启动训练入口：

```bash
conda activate flowcritic
python -u src/flow_ppo_pp.py \
  --config-path config/unified_flowcritic_pp.json \
  --env-id Ant \
  --seed 1 \
  --gpu-id 0
```

默认步数预算 `--total-timesteps` 对 `Anymal` 和 `FrankaCabinet` 为 `80000000`，其余任务为 `100000000`（也可通过 `--total-timesteps` 显式覆盖）。训练入口同样支持指定 GPU 编号以及可选的运行名称与日志路径，便于外部调度器并行启动多个任务。

配置文件为标准 JSON，由训练脚本直接加载。Isaac Gym 任务名须与已安装的 IsaacGymEnvs 包所支持的环境名称一致。

## 评估运行结果

分析工具可读取已完成的实验轮次目录，并输出 Markdown、CSV 与 JSON 格式汇总：

```bash
python scripts/score_plot_protocol.py <round-directory> \
  --output-dir <output-directory>
```

实验轮次目录包含一个清单文件以及每个任务对应的运行目录，每个运行目录应保留解析后的配置文件和训练入口生成的日志。该工具对训练源码只读。

## 引用

- [IEEE Computer Society Digital Library](https://doi.ieeecomputersociety.org/10.1109/TPAMI.2026.3728663)
- [DOI 链接](https://doi.org/10.1109/TPAMI.2026.3728663)

```bibtex
@ARTICLE{11672875,
  author={Zhong, Shan and Ding, Shutong and Diao, He and Wang, Xiangyu and Teh, Kah Chan and Peng, Bei},
  journal={IEEE Transactions on Pattern Analysis & Machine Intelligence},
  title={FlowCritic: Bridging Value Estimation with Flow Matching in Reinforcement Learning},
  year={2026},
  volume={},
  number={01},
  pages={1-17},
  doi={10.1109/TPAMI.2026.3728663},
  
}
```

如有问题可以联系：
- tel/wx: `13018206859`
- email: `2608589754@qq.com`

## 资产说明

根目录下的 MuJoCo XML 文件未被本发布源码或配置引用，因此不包含在本仓库中。训练流程直接使用外部仿真器包提供的 Isaac Gym 任务资产。
