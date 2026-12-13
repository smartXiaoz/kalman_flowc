# FlowCritic

[English](README.md) | [中文](README_zh.md)

## Paper

**FlowCritic: Bridging Value Estimation with Flow Matching in Reinforcement Learning** introduces a generative value-estimation paradigm for reinforcement learning. Instead of regressing a single scalar value, FlowCritic learns a velocity field that transports a tractable prior distribution to a bootstrapped return distribution. ODE integration can then generate value samples conditioned on a state.

The generated samples provide distributional information during policy optimization. FlowCritic uses their coefficient of variation as a measure of estimation noise, giving more influence to reliable samples and reducing the effect of uncertain samples. Truncated sampling and velocity-field clipping are included to improve the robustness of value learning.

The paper studies the method on continuous-control simulation tasks and validates a trained policy on a quadrupedal robot. This repository contains the training implementation and a small run-analysis utility.

## About This Implementation

> **Note:** This repository provides a further optimized implementation of the paper. Through overall improvements in model architecture, value-learning stability, and training normalization, it achieves better overall performance.

## Repository

```text
src/flow_ppo_pp.py                FlowCritic training entry point
src/flow_matching_pp.py           Flow-matching value model and sampling code
config/unified_flowcritic_pp.json Unified hyperparameter configuration file
scripts/score_plot_protocol.py    Run-analysis utility
environment.yml                   Reproducible conda environment
README.md / README_zh.md          English and Chinese documentation
```

Isaac Gym, IsaacGymEnvs, their simulator binaries, and their task assets are external dependencies and are not included in this repository.

## Installation

The repository includes `environment.yml`, so a new user does not need an existing environment named `RLS`.

### 1. Create the conda environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate flowcritic
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The environment file installs the Python, PyTorch, CUDA runtime, and Python packages used by the release. A compatible NVIDIA driver must already be installed on the host.

### 2. Install Isaac Gym Preview 4

Isaac Gym Preview 4 contains NVIDIA binaries and is not distributed through PyPI or this repository. Download it from the [NVIDIA Isaac Gym page](https://developer.nvidia.com/isaac-gym), accept NVIDIA's license, and extract it locally. Then install its Python package into the new environment:

```bash
pip install -e /path/to/isaacgym/python
```

Here `/path/to/isaacgym` is the extracted directory containing `python/setup.py`.

### 3. Install IsaacGymEnvs

Install the task package from NVIDIA's repository:

```bash
git clone https://github.com/NVIDIA-Omniverse/IsaacGymEnvs.git
cd IsaacGymEnvs
git checkout aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3
pip install -e .
cd ..
```

The pinned revision is the IsaacGymEnvs 1.5.1 source used with this release.

### 4. Verify the installation

Isaac Gym must be imported before PyTorch:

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

Before running FlowCritic, also run an Isaac Gym example from the extracted package as recommended by NVIDIA. If the example cannot start, resolve the simulator, driver, or Vulkan installation first.

## Run Training

Run the training entry point from the repository root with the unified configuration and target Isaac Gym task name:

```bash
conda activate flowcritic
python -u src/flow_ppo_pp.py \
  --config-path config/unified_flowcritic_pp.json \
  --env-id Ant \
  --seed 1 \
  --gpu-id 0
```

By default, `--total-timesteps` uses `80000000` for `Anymal` and `FrankaCabinet`, and `100000000` for all other tasks (and can be overridden via `--total-timesteps`). The entry point also accepts optional paths for the run name and training logs; these options are useful when launching several jobs through an external scheduler.

The configuration file is ordinary JSON and is loaded without modification by the training script. Isaac Gym task names must match the environment names supported by the installed IsaacGymEnvs package.

## Inspect a Run

The analysis utility reads a completed round directory and writes Markdown, CSV, and JSON summaries:

```bash
python scripts/score_plot_protocol.py <round-directory> \
  --output-dir <output-directory>
```

A round directory contains a manifest and one run directory per job. Each run directory should keep the resolved configuration and the logs produced by the training entry point. The utility is read-only with respect to the training source code.

## Citation

- [IEEE Computer Society Digital Library](https://doi.ieeecomputersociety.org/10.1109/TPAMI.2026.3728663)
- [DOI resolver](https://doi.org/10.1109/TPAMI.2026.3728663)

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

If you have any questions, please feel free to contact:
- tel/wx: `13018206859`
- email: `2608589754@qq.com`

## Assets

The root-level MuJoCo XML files were not referenced by the release source or configuration and are not part of this repository. The included training path uses Isaac Gym task assets supplied by the external simulator package.
