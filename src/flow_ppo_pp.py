import copy
import ctypes
import datetime
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import gym


def _prepend_env_path(var_name: str, path: str) -> None:
    if not path:
        return
    current = os.environ.get(var_name, "")
    paths = [item for item in current.split(os.pathsep) if item] if current else []
    if path not in paths:
        os.environ[var_name] = path if not current else path + os.pathsep + current


def _preload_conda_libpython() -> None:
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    lib_names = [f"libpython{version}.so.1.0", f"libpython{version}m.so.1.0"]
    prefixes = []
    for prefix in (os.environ.get("CONDA_PREFIX"), os.path.dirname(os.path.dirname(sys.executable))):
        if prefix and prefix not in prefixes:
            prefixes.append(prefix)
    for prefix in prefixes:
        lib_dir = os.path.join(prefix, "lib")
        if not os.path.isdir(lib_dir):
            continue
        _prepend_env_path("LD_LIBRARY_PATH", lib_dir)
        for lib_name in lib_names:
            lib_path = os.path.join(lib_dir, lib_name)
            if os.path.exists(lib_path):
                try:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)
                    return
                except OSError:
                    continue


_preload_conda_libpython()
import isaacgym  # noqa: F401
import isaacgymenvs
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal

from flow_matching_pp import (
    FactoredVelocityNetPP,
    FlowMatchingPP,
    RunningStats,
    VelocityNetMLP_LN,
    VelocityNetPP,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent


@dataclass
class Args:
    exp_name: str = "flow_ppo_pp"
    config_path: str = ""
    env_id: Optional[str] = None
    seed: Optional[int] = None
    total_timesteps: Optional[int] = None
    run_name: Optional[str] = None
    gpu_id: int = 0
    research_tag: Optional[str] = None
    metrics_jsonl: Optional[str] = None
    status_json: Optional[str] = None
    summary_json: Optional[str] = None
    reward_log_path: Optional[str] = None
    episodes_all_jsonl: Optional[str] = None
    greedy_eval_json: Optional[str] = None
    early_stop_file: Optional[str] = None
    save_minimal_logs: bool = True


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return json.load(f)


def to_python_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        if value.numel() == 1:
            return value.detach().item()
        return value.detach().float().mean().item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def tensor_stats(tensor: torch.Tensor, prefix: str) -> Dict[str, float]:
    flat = tensor.detach().reshape(-1).float()
    if flat.numel() == 0:
        return {}
    quantiles = torch.tensor([0.1, 0.5, 0.9], device=flat.device, dtype=flat.dtype)
    q_values = torch.quantile(flat, quantiles)
    return {
        f"{prefix}_mean": flat.mean().item(),
        f"{prefix}_std": flat.std(unbiased=False).item(),
        f"{prefix}_min": flat.min().item(),
        f"{prefix}_max": flat.max().item(),
        f"{prefix}_q10": q_values[0].item(),
        f"{prefix}_q50": q_values[1].item(),
        f"{prefix}_q90": q_values[2].item(),
    }


def safe_json_dump(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=to_python_scalar)
        f.write("\n")
    tmp_path.replace(path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", buffering=1) as f:
        f.write(json.dumps(payload, sort_keys=True, default=to_python_scalar) + "\n")


def accumulate_metrics(
    sums: Dict[str, float],
    counts: Dict[str, int],
    prefix: str,
    stats: Optional[Dict[str, Any]],
) -> None:
    if not stats:
        return
    for key, value in stats.items():
        full_key = f"{prefix}{key}" if prefix else key
        scalar = to_python_scalar(value)
        if isinstance(scalar, bool) or scalar is None:
            continue
        if isinstance(scalar, (int, float)) and math.isfinite(scalar):
            sums[full_key] = sums.get(full_key, 0.0) + float(scalar)
            counts[full_key] = counts.get(full_key, 0) + 1


class RecordEpisodeStatisticsTorch(gym.Wrapper):
    def __init__(self, env, device):
        super().__init__(env)
        self.num_envs = getattr(env, "num_envs", 1)
        self.device = device
        self.episode_returns = None
        self.episode_lengths = None

    def reset(self, **kwargs):
        observations = super().reset(**kwargs)
        self.episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.episode_lengths = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.returned_episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.returned_episode_lengths = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        return observations

    def step(self, action):
        observations, rewards, dones, infos = super().step(action)
        self.episode_returns += rewards
        self.episode_lengths += 1
        self.returned_episode_returns[:] = self.episode_returns
        self.returned_episode_lengths[:] = self.episode_lengths
        self.episode_returns *= 1 - dones
        self.episode_lengths *= 1 - dones
        infos["r"] = self.returned_episode_returns
        infos["l"] = self.returned_episode_lengths
        return observations, rewards, dones, infos


class ExtractObsWrapper(gym.ObservationWrapper):
    def observation(self, obs):
        return obs["obs"]


def compute_return_summary(
    returns: List[float],
    lengths: List[float],
) -> Optional[Dict[str, Any]]:
    if not returns:
        return None
    ret_arr = np.asarray(returns, dtype=np.float64)
    len_arr = np.asarray(lengths, dtype=np.float64)
    finite_mask = np.isfinite(ret_arr)
    if not np.any(finite_mask):
        return None
    ret_arr = ret_arr[finite_mask]
    if len_arr.shape == finite_mask.shape:
        len_arr = len_arr[finite_mask]
    n_ep = int(ret_arr.size)
    k_cvar = max(1, int(math.ceil(0.10 * n_ep)))
    if k_cvar < n_ep:
        cvar10 = float(np.partition(ret_arr, k_cvar - 1)[:k_cvar].mean())
    else:
        cvar10 = float(ret_arr.mean())
    return {
        "n_episodes": n_ep,
        "return_sum": float(ret_arr.sum()),
        "return_mean": float(ret_arr.mean()),
        "return_std": float(ret_arr.std()),
        "return_median": float(np.median(ret_arr)),
        "return_cvar10": cvar10,
        "return_min": float(ret_arr.min()),
        "return_max": float(ret_arr.max()),
        "length_mean": float(len_arr.mean()) if len_arr.size > 0 else 0.0,
    }


@torch.no_grad()
def clamp_actor_logstd_with_momentum_reset(
    actor_logstd: nn.Parameter,
    optimizer: optim.Optimizer,
    logstd_min: float,
    logstd_max: float,
) -> None:
    """Clamp actor_logstd and clear outward Adam momentum on boundary-pinned dims.

    PyTorch Adam updates theta <- theta - lr * exp_avg / (sqrt(exp_avg_sq) + eps).
    Outward momentum pushing UP into logstd_max has exp_avg < 0; outward momentum
    pushing DOWN into logstd_min has exp_avg > 0.
    """
    at_max = actor_logstd.data >= logstd_max
    at_min = actor_logstd.data <= logstd_min
    actor_logstd.data.clamp_(logstd_min, logstd_max)
    state = optimizer.state.get(actor_logstd)
    if state is not None and "exp_avg" in state:
        exp_avg = state["exp_avg"]
        exp_avg.masked_fill_(at_max & (exp_avg < 0.0), 0.0)
        exp_avg.masked_fill_(at_min & (exp_avg > 0.0), 0.0)


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def compute_uncertainty_weights(
    v_samples: torch.Tensor,
    advantages: torch.Tensor,
    cfg: SimpleNamespace,
    update_step: int,
    return_critic_weights: bool = False,
) -> Tuple[Any, ...]:
    """Compute rollout-level uncertainty weights from generated value samples.

    v_samples: [T, N_e, K]
    advantages: [T, N_e]
    Returns:
      - if return_critic_weights is False: (actor_weights [T, N_e], stats)
      - if return_critic_weights is True: (actor_weights [T, N_e], critic_weights [T, N_e] or None, stats)
    """
    flat_v = v_samples.reshape(-1, v_samples.size(-1)).float()  # [B, K]
    flat_adv = advantages.reshape(-1).float()
    B, K = flat_v.shape

    mode = getattr(cfg, "weight_mode", "inv_var_norm").lower()
    uncertainty_metric = getattr(cfg, "uncertainty_metric", "std").lower()
    alpha = float(getattr(cfg, "weight_alpha", 0.5))
    warmup = int(getattr(cfg, "weight_warmup_updates", 0) or 0)
    if warmup > 0:
        alpha = alpha * min(1.0, max(0.0, float(update_step + 1) / float(warmup)))

    w_min = float(getattr(cfg, "weight_min", 0.25))
    w_max = float(getattr(cfg, "weight_max", 2.0))
    normalize_mean = bool(getattr(cfg, "weight_normalize_mean", False))
    ess_floor = float(getattr(cfg, "ess_floor", 0.0) or 0.0)

    # 1) Extract per-state dispersion u_i from value distribution samples
    mean_v = flat_v.mean(dim=-1)
    std_v = flat_v.std(dim=-1, unbiased=False)
    if uncertainty_metric == "std":
        u = std_v
    elif uncertainty_metric == "iqr":
        q75 = torch.quantile(flat_v, 0.75, dim=-1)
        q25 = torch.quantile(flat_v, 0.25, dim=-1)
        u = (q75 - q25).clamp_min(0.0)
    elif uncertainty_metric == "trimmed_std":
        sorted_v, _ = torch.sort(flat_v, dim=-1)
        trim = max(1, K // 10)
        if K > 2 * trim:
            u = sorted_v[:, trim:-trim].std(dim=-1, unbiased=False)
        else:
            u = std_v
    elif uncertainty_metric == "cov":
        cov_floor = float(getattr(cfg, "cov_floor", 0.05))
        u = std_v / (mean_v.abs() + cov_floor + 1e-8)
    elif uncertainty_metric == "scale_debiased_std":
        med_abs_v = torch.median(mean_v.abs()).clamp_min(1e-6)
        u = std_v / (mean_v.abs() + med_abs_v)
    else:
        raise ValueError(f"Unknown uncertainty_metric: {uncertainty_metric}")

    # Robust shift- & scale-invariant log-uncertainty z-score across the full rollout batch
    log_u = torch.log(u.clamp_min(1e-6))
    med_log_u = torch.median(log_u)
    mad_log_u = torch.median((log_u - med_log_u).abs()) * 1.4826
    z_u = ((log_u - med_log_u) / (mad_log_u + 1e-6)).clamp(-3.5, 3.5)

    med_u = torch.median(u).clamp_min(1e-6)
    rel_u = (u / med_u).clamp(0.0, 10.0)

    # 2) Map dispersion to sample weights according to weight_mode
    if mode == "none" or alpha == 0.0:
        weights = torch.ones(B, device=flat_v.device, dtype=flat_v.dtype)
    elif mode == "downweight_only":
        # Strictly <= 1: only suppress uncertain samples (z_u > 0), never amplify > 1
        weights = torch.exp(-alpha * torch.relu(z_u)).clamp(min=w_min, max=1.0)
    elif mode == "downweight_invvar":
        # Strictly <= 1: precision downweighting above median uncertainty
        excess = torch.relu(rel_u - 1.0)
        weights = (1.0 / (1.0 + alpha * excess.square())).clamp(min=w_min, max=1.0)
    elif mode == "upweight_only":
        # Strictly >= 1: only boost confident samples (z_u < 0), never suppress uncertain exploration
        weights = torch.exp(alpha * torch.relu(-z_u)).clamp(min=1.0, max=w_max)
    elif mode == "upweight_sigmoid":
        # Strictly in [1, w_max]
        weights = 1.0 + (w_max - 1.0) * torch.sigmoid(-alpha * z_u)
    elif mode == "inv_var_norm":
        # Empirical Bayes / Gauss-Markov inverse-variance precision weighting (shift & scale invariant)
        # w_i = (1 + alpha) / (1 + alpha * (u_i / med_u)^2)
        weights = ((1.0 + alpha) / (1.0 + alpha * rel_u.square())).clamp(min=w_min, max=w_max)
        normalize_mean = True
    elif mode == "sigmoid_norm":
        # Smooth bounded S-curve on robust log-uncertainty z-score
        weights = w_min + (w_max - w_min) * torch.sigmoid(-alpha * z_u)
        normalize_mean = True
    elif mode == "rank_linear":
        # Distribution-free rank weighting: lowest uncertainty -> w_max, highest -> w_min
        order = torch.argsort(u)
        ranks = torch.empty_like(u)
        ranks[order] = torch.linspace(0.0, 1.0, B, device=u.device, dtype=u.dtype)
        weights = w_max - (w_max - w_min) * ranks
        normalize_mean = True
    elif mode == "downweight_adv_pos":
        # Asymmetric: downweight high-uncertainty samples ONLY when advantage > 0
        # (prevents reinforcing actions based on noisy optimistic value estimates)
        base_w = torch.exp(-alpha * torch.relu(z_u)).clamp(min=w_min, max=1.0)
        weights = torch.where(flat_adv > 0.0, base_w, torch.ones_like(base_w))
    elif mode == "asym_snr":
        # Asymmetric SNR weighting:
        # - Confident states (z_u < 0): upweighted up to w_max (high-SNR consolidation)
        # - Moderate uncertainty (0 <= z_u <= deadzone): weight = 1.0 (protects exploration!)
        # - Extreme noise outliers (z_u > deadzone): gently damped down to w_min
        alpha_down = float(getattr(cfg, "weight_alpha_down", 0.3))
        z_dead = float(getattr(cfg, "weight_z_deadzone", 1.0))
        weights = torch.exp(
            alpha * torch.relu(-z_u) - alpha_down * torch.relu(z_u - z_dead)
        ).clamp(min=w_min, max=w_max)
    elif mode == "cov_exp":
        # Original paper CoV exp(-alpha * cv)
        weights = torch.exp(-alpha * u).clamp(min=w_min, max=w_max)
        normalize_mean = True
    else:
        raise ValueError(f"Unknown weight_mode: {mode}")

    # Optional ESS floor blending toward uniform
    if ess_floor > 0.0:
        ess = (weights.sum() ** 2) / (weights.square().sum() + 1e-8)
        ess_ratio = ess / max(float(B), 1.0)
        if ess_ratio.item() < ess_floor:
            blend = min(1.0, (ess_floor - ess_ratio.item()) / max(ess_floor, 1e-8))
            mean_w = weights.mean()
            weights = weights * (1.0 - blend) + mean_w * blend

    if normalize_mean:
        weights = weights / (weights.mean() + 1e-8)

    ess = (weights.sum() ** 2) / (weights.square().sum() + 1e-8)
    ess_ratio = ess / max(float(B), 1.0)

    stats = {
        "weight_alpha_eff": alpha,
        "weight_ess": ess.detach().item(),
        "weight_ess_ratio": ess_ratio.detach().item(),
        "u_mean": u.mean().item(),
        "u_med": med_u.item(),
        "u_q90": torch.quantile(u, 0.9).item(),
        "value_std_mean": std_v.mean().item(),
        "value_mean_mean": mean_v.mean().item(),
    }
    stats.update(tensor_stats(weights, "weights"))

    critic_weights_view: Optional[torch.Tensor] = None
    if bool(getattr(cfg, "critic_sample_weighting", False)):
        critic_w_alpha = float(getattr(cfg, "critic_w_alpha", 0.35))
        critic_w_max = float(getattr(cfg, "critic_w_max", 2.0))
        critic_w = torch.exp(critic_w_alpha * torch.relu(z_u)).clamp(min=1.0, max=critic_w_max)
        critic_w = critic_w / critic_w.mean().clamp_min(1e-8)
        stats.update(tensor_stats(critic_w, "critic_weights"))
        critic_weights_view = critic_w.view(v_samples.shape[0], v_samples.shape[1])

    actor_weights_view = weights.view(v_samples.shape[0], v_samples.shape[1])
    if return_critic_weights:
        return actor_weights_view, critic_weights_view, stats
    return actor_weights_view, stats


class AgentPP(nn.Module):
    def __init__(self, envs, cfg: SimpleNamespace, device: torch.device):
        super().__init__()
        obs_dim = int(np.array(envs.single_observation_space.shape).prod())
        act_dim = int(np.prod(envs.single_action_space.shape))
        self.cfg = cfg

        obs_norm_mode = getattr(cfg, "obs_norm", "running")
        obs_norm_clip = getattr(cfg, "obs_norm_clip", 10.0)
        obs_norm_ema_tau = float(getattr(cfg, "obs_norm_ema_tau", 0.995))
        obs_std_floor = float(getattr(cfg, "obs_std_floor", 0.0))
        self.actor_obs_norm = bool(getattr(cfg, "actor_obs_norm", True))
        self.obs_stats = RunningStats(
            shape=(obs_dim,),
            mode=obs_norm_mode,
            ema_tau=obs_norm_ema_tau,
            eps=1e-6,
            clip_val=obs_norm_clip,
            std_floor=obs_std_floor,
        )

        critic_arch = getattr(cfg, "critic_arch", "resnet").lower()
        hidden_size = int(getattr(cfg, "hidden_size", 512))
        time_dim = int(getattr(cfg, "time_dim", 64))
        if critic_arch == "resnet":
            model = VelocityNetPP(
                condition_dim=obs_dim,
                out_dim=1,
                hidden_size=hidden_size,
                time_dim=time_dim,
                num_blocks=int(getattr(cfg, "critic_num_blocks", 2)),
            )
        elif critic_arch == "factored_resnet":
            model = FactoredVelocityNetPP(
                condition_dim=obs_dim,
                out_dim=1,
                hidden_size=hidden_size,
                time_dim=time_dim,
                num_blocks=int(getattr(cfg, "critic_num_blocks", 2)),
            )
        elif critic_arch == "mlp_ln":
            model = VelocityNetMLP_LN(
                condition_dim=obs_dim,
                out_dim=1,
                hidden_size=hidden_size,
                time_dim=time_dim,
                num_layers=int(getattr(cfg, "critic_num_layers", 4)),
            )
        else:
            raise ValueError(f"Unknown critic_arch: {critic_arch}")

        self.critic = FlowMatchingPP(
            state_dim=1,
            model=model,
            device=str(device),
            sigma=float(getattr(cfg, "flow_sigma", 0.0)),
            prior_std=float(getattr(cfg, "prior_std", 1.0)),
            target_norm=getattr(cfg, "target_norm", "ema"),
            target_norm_ema_tau=float(getattr(cfg, "target_norm_ema_tau", 0.98)),
            ode_solver=getattr(cfg, "ode_solver", "midpoint"),
            prior_sampling=getattr(cfg, "prior_sampling", "qmc_jitter"),
            cfm_pairs=int(getattr(cfg, "cfm_pairs", 2)),
            cfm_loss_type=getattr(cfg, "cfm_loss_type", "huber"),
            huber_delta=float(getattr(cfg, "huber_delta", 2.0)),
            velocity_reg_mode=getattr(cfg, "velocity_reg_mode", "soft_l2"),
            velocity_reg_coef=float(getattr(cfg, "velocity_reg_coef", 0.1)),
            velocity_clip_delta=float(getattr(cfg, "velocity_clip_delta", 0.2)),
            pred_type=getattr(cfg, "pred_type", "v"),
            popart=bool(getattr(cfg, "popart", False)),
            time_sampling=getattr(cfg, "time_sampling", "uniform"),
            logit_normal_std=float(getattr(cfg, "logit_normal_std", 1.0)),
        )
        self.critic_old = copy.deepcopy(self.critic)
        self.critic_old.eval()
        for param in self.critic_old.parameters():
            param.requires_grad_(False)

        # Keep Actor identical to paper Table 1: [256]x2 Tanh
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )
        init_logstd = float(getattr(cfg, "init_logstd", 0.0))
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), init_logstd))

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.obs_stats.normalize(obs)

    def actor_obs(self, raw_obs: torch.Tensor, norm_obs: torch.Tensor) -> torch.Tensor:
        return norm_obs if self.actor_obs_norm else raw_obs

    def _mean_from_samples(self, v_samples: torch.Tensor, mean_mode: str) -> torch.Tensor:
        """v_samples: [B, K, 1] -> [B, 1]"""
        k_repeat = v_samples.size(1)
        n_remove = int(getattr(self.cfg, "n_remove", 1))
        if mean_mode == "normal" or n_remove == 0:
            return v_samples.mean(dim=1)
        sorted_v, _ = torch.sort(v_samples, dim=1)
        if mean_mode == "remove_max":
            if k_repeat <= n_remove:
                return v_samples.mean(dim=1)
            return sorted_v[:, :-n_remove].mean(dim=1)
        if mean_mode == "remove_max_min":
            if k_repeat <= 2 * n_remove:
                return v_samples.mean(dim=1)
            return sorted_v[:, n_remove:-n_remove].mean(dim=1)
        raise ValueError(f"Unknown mean_mode: {mean_mode}")

    def get_value_samples(self, norm_obs: torch.Tensor) -> torch.Tensor:
        """Returns [B, K] value samples."""
        samples = self.critic.generate_multiple(
            norm_obs,
            n_samples=int(self.cfg.k_repeat),
            num_steps=int(self.cfg.diff_step),
        )
        return samples.squeeze(-1)

    def get_action(self, norm_obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        action_mean = self.actor_mean(norm_obs)
        # Do NOT clamp inside forward pass (clamping at boundary 0.0 zeroes gradients forever!).
        # Bounds [logstd_min, logstd_max] are enforced via projected gradient step after optimizer.step().
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1)

    def get_action_and_value_samples(self, raw_obs: torch.Tensor, norm_obs: torch.Tensor):
        a_obs = self.actor_obs(raw_obs, norm_obs)
        action, logprob, entropy = self.get_action(a_obs)
        v_samples = self.get_value_samples(norm_obs)  # [B, K]
        v_mean = self._mean_from_samples(v_samples.unsqueeze(-1), self.cfg.rollout_mean_mode).squeeze(-1)
        return action, logprob, entropy, v_mean, v_samples


def run_greedy_eval(
    envs,
    agent: AgentPP,
    cfg: SimpleNamespace,
    device: torch.device,
    act_shape: Tuple[int, ...],
    explicit_max_steps: bool = False,
) -> Optional[Dict[str, Any]]:
    """Run post-training deterministic greedy evaluation with frozen obs_stats.

    Uses per-env episode quotas summing to greedy_eval_episodes so short failing
    episodes can never bias the estimate against longer surviving trajectories.
    """
    target_eps = int(getattr(cfg, "greedy_eval_episodes", 512) or 0)
    max_steps = int(getattr(cfg, "greedy_eval_max_steps", 1500) or 0)
    if target_eps <= 0 or max_steps <= 0:
        return None

    # Auto-extend default max_steps on long-horizon envs (e.g., Anymal = 2500 steps)
    # unless greedy_eval_max_steps was explicitly specified in the config.
    if not explicit_max_steps:
        unwrapped_check = getattr(envs, "unwrapped", envs)
        env_max_len = int(getattr(unwrapped_check, "max_episode_length", 0) or 0)
        if env_max_len > 0:
            max_steps = max(max_steps, min(env_max_len + 16, 5000))

    t0 = time.time()
    was_training = agent.training
    agent.eval()

    num_envs = int(getattr(cfg, "num_envs", getattr(envs, "num_envs", 1)))
    base_q = target_eps // num_envs
    rem_q = target_eps % num_envs
    env_quota = torch.full((num_envs,), base_q, dtype=torch.int32, device=device)
    if rem_q > 0:
        env_quota[:rem_q] += 1
    done_counts = torch.zeros(num_envs, dtype=torch.int32, device=device)

    eval_returns: List[float] = []
    eval_lengths: List[float] = []
    steps_run = 0

    with torch.no_grad():
        # Force a genuine full-env reset in IsaacGymEnvs (VecTask.reset() does not reset physics)
        # Note: use torch.no_grad() (NOT torch.inference_mode()) so TorchScript IsaacGym tasks
        # like FrankaCubeStack never raise "Inference tensors cannot be saved for backward".
        unwrapped = getattr(envs, "unwrapped", envs)
        if hasattr(unwrapped, "reset_buf"):
            unwrapped.reset_buf.fill_(1)
        if hasattr(unwrapped, "reset_goal_buf"):
            unwrapped.reset_goal_buf.fill_(1)
        zero_act = torch.zeros((num_envs,) + act_shape, dtype=torch.float, device=device)
        envs.step(zero_act)
        eval_obs = envs.reset()

        for step_idx in range(1, max_steps + 1):
            steps_run = step_idx
            norm_obs = agent.normalize_obs(eval_obs)
            a_obs = agent.actor_obs(eval_obs, norm_obs)
            action = agent.actor_mean(a_obs)
            eval_obs, _, eval_done, eval_info = envs.step(action)

            done_idx = torch.nonzero(eval_done, as_tuple=False).flatten()
            if done_idx.numel() > 0:
                need_mask = done_counts[done_idx] < env_quota[done_idx]
                sel_idx = done_idx[need_mask]
                if sel_idx.numel() > 0:
                    done_counts[sel_idx] += 1
                    eval_returns.extend(eval_info["r"][sel_idx].detach().cpu().tolist())
                    eval_lengths.extend(eval_info["l"][sel_idx].detach().cpu().tolist())

            if len(eval_returns) >= target_eps:
                break

        n_completed = len(eval_returns)
        n_truncated = 0
        if n_completed < target_eps and hasattr(envs, "episode_returns") and hasattr(envs, "episode_lengths"):
            unfinished_idx = torch.nonzero(
                (done_counts < env_quota) & (envs.episode_lengths > 0), as_tuple=False
            ).flatten()
            if unfinished_idx.numel() > 0:
                need_n = target_eps - n_completed
                unfinished_idx = unfinished_idx[:need_n]
                eval_returns.extend(envs.episode_returns[unfinished_idx].detach().cpu().tolist())
                eval_lengths.extend(envs.episode_lengths[unfinished_idx].detach().cpu().tolist())
                n_truncated = int(unfinished_idx.numel())

    if was_training:
        agent.train()

    summary = compute_return_summary(eval_returns, eval_lengths)
    elapsed = time.time() - t0
    if summary is None:
        return {
            "mean": None,
            "std": None,
            "median": None,
            "cvar10": None,
            "min": None,
            "max": None,
            "n_episodes": 0,
            "n_completed": 0,
            "n_truncated": 0,
            "length_mean": 0.0,
            "steps_run": steps_run,
            "elapsed_sec": round(elapsed, 2),
        }
    return {
        "mean": summary["return_mean"],
        "std": summary["return_std"],
        "median": summary["return_median"],
        "cvar10": summary["return_cvar10"],
        "min": summary["return_min"],
        "max": summary["return_max"],
        "n_episodes": summary["n_episodes"],
        "n_completed": n_completed,
        "n_truncated": n_truncated,
        "length_mean": summary["length_mean"],
        "steps_run": steps_run,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    t_args = tyro.cli(Args)
    cfg_dict = load_config(t_args.config_path)
    args = SimpleNamespace(**cfg_dict)

    # Defaults for FlowCritic++
    explicit_greedy_max_steps = "greedy_eval_max_steps" in cfg_dict
    defaults = {
        "exp_name": "flow_ppo_pp",
        "seed": 1,
        "torch_deterministic": True,
        "cuda": True,
        "learning_rate": 5e-4,
        "critic_learning_rate": None,
        "anneal_lr": False,
        "lr_schedule": "none",
        "lr_decay_start": 0.75,
        "lr_min_ratio": 0.3,
        "kl_adaptive_lr": False,
        "kl_lr_warmup_iters": 50,
        "desired_kl": 0.016,
        "lr_min": 1e-4,
        "lr_max": 1.2e-3,
        "num_envs": 1024,
        "num_steps": 16,
        "hidden_size": 512,
        "time_dim": 64,
        "critic_arch": "resnet",
        "critic_num_blocks": 2,
        "critic_num_layers": 4,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "num_minibatches": 2,
        "update_epochs": 4,
        "critic_update_epochs": None,
        "norm_adv": True,
        "weighted_adv_norm": True,
        "clip_coef": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 1.0,
        "acf_coef": 1.0,
        "max_grad_norm": 1.0,
        "critic_max_grad_norm": 1.0,
        "separate_optimizers": True,
        "target_kl": None,
        "diff_step": 4,
        "ode_solver": "midpoint",
        "k_repeat": 10,
        "n_remove": 1,
        "rollout_mean_mode": "remove_max",
        "bootstrap_mean_mode": "remove_max",
        "prior_sampling": "qmc_jitter",
        "prior_std": 1.0,
        "flow_sigma": 0.0,
        "pred_type": "v",
        "popart": False,
        "time_sampling": "uniform",
        "logit_normal_std": 1.0,
        "obs_norm": "running",
        "obs_norm_clip": 10.0,
        "obs_norm_ema_tau": 0.995,
        "obs_std_floor": 0.0,
        "actor_obs_norm": True,
        "freeze_rollout_obs_norm": True,
        "target_norm": "ema",
        "target_norm_ema_tau": 0.98,
        "reward_scaler": 1.0,
        "cfm_pairs": 2,
        "cfm_loss_type": "huber",
        "huber_delta": 2.0,
        "velocity_reg_mode": "soft_l2",
        "velocity_reg_coef": 0.1,
        "velocity_clip_delta": 0.2,
        "old_critic_update": "ema",
        "old_critic_ema_tau": 0.9,
        "td_target_mode": "crn_multi",
        "weight_mode": "inv_var_norm",
        "uncertainty_metric": "std",
        "weight_alpha": 0.5,
        "weight_alpha_down": 0.3,
        "weight_z_deadzone": 1.0,
        "weight_warmup_updates": 0,
        "weight_min": 0.25,
        "weight_max": 2.0,
        "weight_normalize_mean": False,
        "ess_floor": 0.7,
        "critic_sample_weighting": False,
        "critic_w_alpha": 0.35,
        "critic_w_max": 2.0,
        "init_logstd": 0.0,
        "logstd_min": -5.0,
        "logstd_max": 2.0,
        "metrics_interval": 20,
        "greedy_eval_episodes": 512,
        "greedy_eval_max_steps": 1500,
        "save_reward_log": True,
        "sync_reward_log": False,
        "fast_exit_on_complete": True,
    }
    for k, v in defaults.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    if t_args.env_id is not None:
        args.env_id = t_args.env_id
    if not getattr(args, "env_id", None):
        raise ValueError("Missing env_id: pass --env-id <IsaacGymEnv> or set 'env_id' in the config JSON.")
    if t_args.seed is not None:
        args.seed = t_args.seed
    if t_args.total_timesteps is not None:
        args.total_timesteps = t_args.total_timesteps
    if not getattr(args, "total_timesteps", None):
        args.total_timesteps = 80_000_000 if args.env_id in {"Anymal", "FrankaCabinet"} else 100_000_000

    args.research_tag = t_args.research_tag
    args.metrics_jsonl = t_args.metrics_jsonl
    args.status_json = t_args.status_json
    args.summary_json = t_args.summary_json
    args.reward_log_path = t_args.reward_log_path

    if t_args.run_name is not None:
        run_name = t_args.run_name
    else:
        run_name = f"{args.env_id}/{args.exp_name}/{args.seed}/{datetime.datetime.now().strftime('%m%d%H%M%S')}"

    run_dir = PROJECT_DIR / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = Path(args.metrics_jsonl) if args.metrics_jsonl else run_dir / "metrics.jsonl"
    status_json = Path(args.status_json) if args.status_json else run_dir / "status.json"
    summary_json = Path(args.summary_json) if args.summary_json else run_dir / "summary.json"
    reward_log_path = Path(args.reward_log_path) if args.reward_log_path else run_dir / "rewards.txt"
    job_output_dir = summary_json.parent
    episodes_all_jsonl = (
        Path(t_args.episodes_all_jsonl) if t_args.episodes_all_jsonl else job_output_dir / "episodes_all.jsonl"
    )
    greedy_eval_json = (
        Path(t_args.greedy_eval_json) if t_args.greedy_eval_json else job_output_dir / "greedy_eval.json"
    )

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = int(args.total_timesteps // args.batch_size)
    args.effective_total_timesteps = int(args.num_iterations * args.batch_size)

    reward_log_path.parent.mkdir(parents=True, exist_ok=True)
    reward_log = open(reward_log_path, "w", buffering=1)
    reward_log.write("step,episodic_return\n")

    episodes_all_jsonl.parent.mkdir(parents=True, exist_ok=True)
    episodes_all_log = open(episodes_all_jsonl, "w", buffering=1)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    use_cuda = torch.cuda.is_available() and args.cuda
    cuda_device = "cuda" if t_args.gpu_id == 0 else f"cuda:{t_args.gpu_id}"
    isaac_cuda_device = f"cuda:{t_args.gpu_id}"
    device = torch.device(cuda_device if use_cuda else "cpu")

    envs = isaacgymenvs.make(
        seed=args.seed,
        task=args.env_id,
        num_envs=args.num_envs,
        sim_device=isaac_cuda_device if use_cuda else "cpu",
        rl_device=isaac_cuda_device if use_cuda else "cpu",
        graphics_device_id=-1,
        headless=True,
        multi_gpu=False,
        virtual_screen_capture=False,
        force_render=False,
    )
    envs = ExtractObsWrapper(envs)
    envs = RecordEpisodeStatisticsTorch(envs, device)
    envs.single_action_space = envs.action_space
    envs.single_observation_space = envs.observation_space

    agent = AgentPP(envs, args, device).to(device)
    actor_params = list(agent.actor_mean.parameters()) + [agent.actor_logstd]
    critic_params = [p for p in agent.critic.parameters() if p.requires_grad]

    actor_lr = float(args.learning_rate)
    critic_lr = float(args.critic_learning_rate) if args.critic_learning_rate is not None else actor_lr

    if args.separate_optimizers:
        actor_optimizer = optim.Adam(actor_params, lr=actor_lr, eps=1e-5)
        critic_optimizer = optim.Adam(critic_params, lr=critic_lr, eps=1e-5)
        joint_optimizer = None
    else:
        joint_optimizer = optim.Adam(actor_params + critic_params, lr=actor_lr, eps=1e-5)
        actor_optimizer = None
        critic_optimizer = None

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    K = int(args.k_repeat)

    obs = torch.zeros((args.num_steps, args.num_envs) + obs_shape, dtype=torch.float, device=device)
    obs_norm_buf = torch.zeros((args.num_steps, args.num_envs) + obs_shape, dtype=torch.float, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs) + act_shape, dtype=torch.float, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float, device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float, device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float, device=device)
    values = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float, device=device)
    v_samples_buf = torch.zeros((args.num_steps, args.num_envs, K), dtype=torch.float, device=device)

    global_step = 0
    start_time = time.time()
    next_obs = envs.reset()
    next_done = torch.zeros(args.num_envs, dtype=torch.float, device=device)
    best_episode_return = float("-inf")
    last_episode_return = None
    last_episode_length = None
    total_episode_count = 0
    last_iteration_metrics: Dict[str, Any] = {}
    window_metric_sums: Dict[str, float] = {}
    window_metric_counts: Dict[str, int] = {}
    window_episode_returns: List[float] = []
    window_episode_lengths: List[float] = []

    safe_json_dump(
        status_json,
        {
            "state": "running",
            "run_name": run_name,
            "env_id": args.env_id,
            "seed": args.seed,
            "gpu_id": t_args.gpu_id,
            "global_step": 0,
            "iteration": 0,
            "total_iterations": args.num_iterations,
            "effective_total_timesteps": args.effective_total_timesteps,
            "start_time": datetime.datetime.now().isoformat(),
        },
    )

    for iteration in range(1, args.num_iterations + 1):
        if not args.kl_adaptive_lr:
            lr_sched = str(getattr(args, "lr_schedule", "none")).lower()
            if args.anneal_lr or lr_sched == "linear":
                progress = (iteration - 1.0) / max(float(args.num_iterations), 1.0)
                min_r = float(getattr(args, "lr_min_ratio", 0.0)) if lr_sched == "linear" else 0.0
                frac = min_r + (1.0 - min_r) * (1.0 - progress)
                if args.separate_optimizers:
                    actor_optimizer.param_groups[0]["lr"] = frac * actor_lr
                    critic_optimizer.param_groups[0]["lr"] = frac * critic_lr
                else:
                    joint_optimizer.param_groups[0]["lr"] = frac * actor_lr
            elif lr_sched == "cosine":
                progress = (iteration - 1.0) / max(float(args.num_iterations), 1.0)
                min_r = float(getattr(args, "lr_min_ratio", 0.3))
                frac = min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * progress))
                if args.separate_optimizers:
                    actor_optimizer.param_groups[0]["lr"] = frac * actor_lr
                    critic_optimizer.param_groups[0]["lr"] = frac * critic_lr
                else:
                    joint_optimizer.param_groups[0]["lr"] = frac * actor_lr
            elif lr_sched == "wsd":
                # Stable at full paper lr for first 75% of budget, smooth cosine polish in final 25%
                progress = (iteration - 1.0) / max(float(args.num_iterations), 1.0)
                decay_start = float(getattr(args, "lr_decay_start", 0.75))
                min_r = float(getattr(args, "lr_min_ratio", 0.4))
                if progress <= decay_start:
                    frac = 1.0
                else:
                    p = (progress - decay_start) / max(1.0 - decay_start, 1e-8)
                    frac = min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * p))
                if args.separate_optimizers:
                    actor_optimizer.param_groups[0]["lr"] = frac * actor_lr
                    critic_optimizer.param_groups[0]["lr"] = frac * critic_lr
                else:
                    joint_optimizer.param_groups[0]["lr"] = frac * actor_lr

        iter_episode_returns: List[float] = []
        iter_episode_lengths: List[float] = []

        # Collect rollout
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.inference_mode():
                if not args.freeze_rollout_obs_norm:
                    # Legacy mode: update observation stats online during rollout
                    agent.obs_stats.update(next_obs)
                norm_obs = agent.normalize_obs(next_obs)
                obs_norm_buf[step] = norm_obs
                action, logprob, _, value_mean, v_samples = agent.get_action_and_value_samples(next_obs, norm_obs)
                values[step] = value_mean
                v_samples_buf[step] = v_samples

            actions[step] = action
            logprobs[step] = logprob

            next_obs, raw_r, next_done, info = envs.step(action)
            rewards[step] = raw_r * float(args.reward_scaler)

            done_indices = torch.nonzero(next_done, as_tuple=False).flatten()
            if done_indices.numel() > 0:
                done_returns = info["r"][done_indices].detach().cpu().tolist()
                done_lengths = info["l"][done_indices].detach().cpu().tolist()
                iter_episode_returns.extend(done_returns)
                iter_episode_lengths.extend(done_lengths)
                window_episode_returns.extend(done_returns)
                window_episode_lengths.extend(done_lengths)
                total_episode_count += len(done_returns)
                best_episode_return = max(best_episode_return, max(done_returns))
                last_episode_return = done_returns[-1]
                last_episode_length = done_lengths[-1]

            # Match exact original reward logging cadence (0 <= step <= 2) for 100% protocol parity
            if 0 <= step <= 2 and done_indices.numel() > 0:
                idx = done_indices[0].item()
                episodic_return = info["r"][idx].item()
                reward_log.write(f"{global_step},{episodic_return}\n")
                if args.sync_reward_log:
                    reward_log.flush()

        # Log ALL completed episodes from every iteration (zero dropped episodes/iterations)
        if iter_episode_returns:
            ep_summary = compute_return_summary(iter_episode_returns, iter_episode_lengths)
            if ep_summary is not None:
                ep_record = {
                    "iteration": iteration,
                    "global_step": global_step,
                    "n_episodes": ep_summary["n_episodes"],
                    "return_sum": ep_summary["return_sum"],
                    "return_mean": ep_summary["return_mean"],
                    "return_median": ep_summary["return_median"],
                    "return_cvar10": ep_summary["return_cvar10"],
                    "return_min": ep_summary["return_min"],
                    "return_max": ep_summary["return_max"],
                    "length_mean": ep_summary["length_mean"],
                }
                episodes_all_log.write(json.dumps(ep_record, sort_keys=True) + "\n")

        # Bootstrap & compute GAE advantages + distributional return targets
        with torch.inference_mode():
            norm_next_obs = agent.normalize_obs(next_obs)
            next_v_samples = agent.get_value_samples(norm_next_obs)  # [N_e, K]
            next_value_exp = agent._mean_from_samples(
                next_v_samples.unsqueeze(-1), args.bootstrap_mean_mode
            ).squeeze(-1)

            advantages = torch.zeros_like(rewards)
            lastgaelam = torch.zeros(args.num_envs, device=device)
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues_exp = next_value_exp
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues_exp = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues_exp * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )

            # Construct distributional critic targets
            td_mode = getattr(args, "td_target_mode", "crn_multi").lower()
            if td_mode == "crn_multi":
                # Comonotonic multi-particle distributional GAE:
                # Sort particles along K so particle j tracks the j-th quantile smoothly across steps!
                # Preserves full distributional spread without 5x independent-sample variance collapse!
                v_sorted, _ = torch.sort(v_samples_buf, dim=-1)  # [T, N_e, K]
                next_v_sorted, _ = torch.sort(next_v_samples, dim=-1)  # [N_e, K]
                adv_k = torch.zeros_like(v_sorted)
                last_k = torch.zeros((args.num_envs, K), device=device)
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nnt = (1.0 - next_done).unsqueeze(-1)
                        nv = next_v_sorted
                    else:
                        nnt = (1.0 - dones[t + 1]).unsqueeze(-1)
                        nv = v_sorted[t + 1]
                    dk = rewards[t].unsqueeze(-1) + args.gamma * nv * nnt - v_sorted[t]
                    adv_k[t] = last_k = dk + args.gamma * args.gae_lambda * nnt * last_k
                returns_dist = adv_k + v_sorted  # [T, N_e, K]
            elif td_mode == "rand_lambda":
                # Contraction-safe distributional lambda-return with independent random particle
                # permutations at each step (unbiased, zero crn_multi quantile-locking variance echo).
                perm = torch.rand(args.num_steps, args.num_envs, K, device=device).argsort(dim=-1)
                v_rand = v_samples_buf.gather(-1, perm)  # [T, N_e, K]
                next_perm = torch.rand(args.num_envs, K, device=device).argsort(dim=-1)
                next_v_rand = next_v_samples.gather(-1, next_perm)  # [N_e, K]
                g_next = next_v_rand
                returns_dist = torch.zeros(
                    (args.num_steps, args.num_envs, K), device=device, dtype=v_samples_buf.dtype
                )
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nnt = (1.0 - next_done).unsqueeze(-1)
                        z_rand_next = next_v_rand
                    else:
                        nnt = (1.0 - dones[t + 1]).unsqueeze(-1)
                        z_rand_next = v_rand[t + 1]
                    g_t = rewards[t].unsqueeze(-1) + args.gamma * nnt * (
                        (1.0 - args.gae_lambda) * z_rand_next + args.gae_lambda * g_next
                    )
                    returns_dist[t] = g_t
                    g_next = g_t
            elif td_mode == "single":
                # Single-sample distributional GAE with random particle index per (step, env)
                rand_idx = torch.randint(0, K, (args.num_steps, args.num_envs, 1), device=device)
                v_td = v_samples_buf.gather(-1, rand_idx).squeeze(-1)
                next_rand_idx = torch.randint(0, K, (args.num_envs, 1), device=device)
                next_v_td = next_v_samples.gather(-1, next_rand_idx).squeeze(-1)
                adv_td = torch.zeros_like(rewards)
                last_td = torch.zeros(args.num_envs, device=device)
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nnt = 1.0 - next_done
                        nv = next_v_td
                    else:
                        nnt = 1.0 - dones[t + 1]
                        nv = v_td[t + 1]
                    d_td = rewards[t] + args.gamma * nv * nnt - v_td[t]
                    adv_td[t] = last_td = d_td + args.gamma * args.gae_lambda * nnt * last_td
                returns_dist = (adv_td + v_td).unsqueeze(-1)  # [T, N_e, 1]
            elif td_mode == "expected":
                # Standard GAE return target (for ablation)
                returns_dist = (advantages + values).unsqueeze(-1)
            else:
                raise ValueError(f"Unknown td_target_mode: {td_mode}")

            # Compute rollout-level uncertainty weights (full batch of 16,384 states!)
            weights_storage, critic_weights_storage, weight_stats = compute_uncertainty_weights(
                v_samples_buf, advantages, args, iteration - 1, return_critic_weights=True
            )

            # Explained variance diagnostic (on expected returns vs value_mean)
            y_true = (advantages + values).reshape(-1)
            y_pred = values.reshape(-1)
            var_y = torch.var(y_true, unbiased=False)
            explained_var = (
                1.0 - torch.var(y_true - y_pred, unbiased=False) / (var_y + 1e-8)
            ).item() if var_y.item() > 1e-8 else 0.0
            weight_stats["explained_var"] = explained_var

        # Update critic target normalization ONCE per iteration before epochs (outside inference_mode for safe PopArt!)
        old_critic_mode = str(args.old_critic_update).lower()
        with torch.no_grad():
            agent.critic.update_target_stats(returns_dist)
            if old_critic_mode == "hard":
                # Sync critic_old right after PopArt/target_stats update so reference matches pre-epoch frame
                agent.critic_old.load_state_dict(agent.critic.state_dict())
            elif old_critic_mode == "ema" and bool(getattr(args, "popart", False)):
                # Keep EMA critic_old in the exact same PopArt-rescaled normalized coordinate frame
                agent.critic_old.update_target_stats(returns_dist)
            elif old_critic_mode not in {"ema", "none"}:
                raise ValueError(f"Unknown old_critic_update: {args.old_critic_update}")

        accumulate_metrics(window_metric_sums, window_metric_counts, "rollout/", weight_stats)

        # Prepare flattened rollout batch
        b_obs_raw = obs.reshape((-1,) + obs_shape)
        if args.freeze_rollout_obs_norm:
            # Reuse exact rollout normalized observations so epoch-0 ratio == 1.0 strictly!
            b_obs_norm = obs_norm_buf.reshape((-1,) + obs_shape)
        else:
            with torch.no_grad():
                b_obs_norm = agent.normalize_obs(b_obs_raw)
        b_actor_obs = b_obs_norm if agent.actor_obs_norm else b_obs_raw
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + act_shape)
        b_advantages = advantages.reshape(-1)
        b_returns_dist = returns_dist.reshape(-1, returns_dist.size(-1))  # [B, K or 1]
        b_weights = weights_storage.reshape(-1)
        b_critic_weights = critic_weights_storage.reshape(-1) if critic_weights_storage is not None else None
        critic_old_model = None if old_critic_mode == "none" else agent.critic_old.model

        clipfracs = []
        epoch_kls = []
        if args.separate_optimizers:
            # Decoupled Actor loop: target_kl early-stop breaks ONLY actor epochs, NEVER critic training!
            actor_epochs_run = 0
            for epoch in range(int(args.update_epochs)):
                actor_epochs_run += 1
                b_inds = torch.randperm(args.batch_size, device=device)
                epoch_kl_vals: List[float] = []
                for start in range(0, args.batch_size, args.minibatch_size):
                    mb_inds = b_inds[start : start + args.minibatch_size]
                    mb_a_obs = b_actor_obs[mb_inds]
                    mb_act = b_actions[mb_inds]

                    _, newlogprob, entropy = agent.get_action(mb_a_obs, mb_act)
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
                        clipfracs.append(clipfrac.item())
                        epoch_kls.append(approx_kl.item())
                        epoch_kl_vals.append(approx_kl.item())
                        if epoch == 0 and start == 0:
                            accumulate_metrics(
                                window_metric_sums,
                                window_metric_counts,
                                "train/",
                                {"epoch0_mb0_ratio_max_err": (ratio - 1.0).abs().max().item()},
                            )

                    mb_adv = b_advantages[mb_inds]
                    mb_w = b_weights[mb_inds]

                    if args.norm_adv:
                        if args.weighted_adv_norm:
                            w_sum = mb_w.sum().clamp_min(1e-8)
                            w_mean = (mb_w * mb_adv).sum() / w_sum
                            w_var = (mb_w * (mb_adv - w_mean).square()).sum() / w_sum
                            mb_adv = (mb_adv - w_mean) / torch.sqrt(w_var + 1e-8)
                        else:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = (mb_w * torch.max(pg_loss1, pg_loss2)).mean()
                    entropy_loss = entropy.mean()
                    actor_loss = pg_loss * float(args.acf_coef) - float(args.ent_coef) * entropy_loss

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_gn = nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                    actor_optimizer.step()
                    clamp_actor_logstd_with_momentum_reset(
                        agent.actor_logstd, actor_optimizer, float(args.logstd_min), float(args.logstd_max)
                    )

                    accumulate_metrics(
                        window_metric_sums,
                        window_metric_counts,
                        "train/",
                        {
                            "policy_loss": pg_loss.item(),
                            "entropy": entropy_loss.item(),
                            "old_approx_kl": old_approx_kl.item(),
                            "approx_kl": approx_kl.item(),
                            "clipfrac": clipfrac.item(),
                            "actor_grad_norm": float(actor_gn),
                        },
                    )

                if args.target_kl is not None and epoch_kl_vals and float(np.mean(epoch_kl_vals)) > float(args.target_kl):
                    break

            accumulate_metrics(
                window_metric_sums, window_metric_counts, "train/", {"actor_epochs_run": actor_epochs_run}
            )

            # Decoupled Critic loop: runs full critic_epochs regardless of actor target_kl
            critic_epochs = (
                int(args.critic_update_epochs)
                if args.critic_update_epochs is not None
                else int(args.update_epochs)
            )
            for _epoch in range(critic_epochs):
                b_inds = torch.randperm(args.batch_size, device=device)
                for start in range(0, args.batch_size, args.minibatch_size):
                    mb_inds = b_inds[start : start + args.minibatch_size]
                    mb_obs = b_obs_norm[mb_inds]

                    # Pick one random distributional particle per sample in minibatch (different each epoch!)
                    if b_returns_dist.size(1) > 1:
                        k_idx = torch.randint(0, b_returns_dist.size(1), (mb_inds.size(0),), device=device)
                        mb_targets = b_returns_dist[mb_inds, k_idx].unsqueeze(1)
                    else:
                        mb_targets = b_returns_dist[mb_inds]

                    mb_critic_w = b_critic_weights[mb_inds] if b_critic_weights is not None else None
                    v_loss, critic_stats = agent.critic.loss(
                        x=mb_targets,
                        cond=mb_obs,
                        old_model=critic_old_model,
                        sample_weights=mb_critic_w,
                        return_stats=True,
                    )

                    critic_optimizer.zero_grad()
                    (v_loss * float(args.vf_coef)).backward()
                    critic_gn = nn.utils.clip_grad_norm_(critic_params, float(args.critic_max_grad_norm))
                    critic_optimizer.step()

                    accumulate_metrics(
                        window_metric_sums,
                        window_metric_counts,
                        "train/",
                        {
                            "value_loss": v_loss.item(),
                            "critic_grad_norm": float(critic_gn),
                        },
                    )
                    accumulate_metrics(window_metric_sums, window_metric_counts, "critic/", critic_stats)
        else:
            # Joint optimizer legacy path
            for epoch in range(int(args.update_epochs)):
                b_inds = torch.randperm(args.batch_size, device=device)
                epoch_kl_vals = []
                for start in range(0, args.batch_size, args.minibatch_size):
                    mb_inds = b_inds[start : start + args.minibatch_size]
                    mb_obs = b_obs_norm[mb_inds]
                    mb_a_obs = b_actor_obs[mb_inds]
                    mb_act = b_actions[mb_inds]

                    _, newlogprob, entropy = agent.get_action(mb_a_obs, mb_act)
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    with torch.no_grad():
                        old_approx_kl = (-logratio).mean()
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()
                        clipfracs.append(clipfrac.item())
                        epoch_kls.append(approx_kl.item())
                        epoch_kl_vals.append(approx_kl.item())
                        if epoch == 0 and start == 0:
                            accumulate_metrics(
                                window_metric_sums,
                                window_metric_counts,
                                "train/",
                                {"epoch0_mb0_ratio_max_err": (ratio - 1.0).abs().max().item()},
                            )

                    mb_adv = b_advantages[mb_inds]
                    mb_w = b_weights[mb_inds]

                    if args.norm_adv:
                        if args.weighted_adv_norm:
                            w_sum = mb_w.sum().clamp_min(1e-8)
                            w_mean = (mb_w * mb_adv).sum() / w_sum
                            w_var = (mb_w * (mb_adv - w_mean).square()).sum() / w_sum
                            mb_adv = (mb_adv - w_mean) / torch.sqrt(w_var + 1e-8)
                        else:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = (mb_w * torch.max(pg_loss1, pg_loss2)).mean()
                    entropy_loss = entropy.mean()
                    actor_loss = pg_loss * float(args.acf_coef) - float(args.ent_coef) * entropy_loss

                    if b_returns_dist.size(1) > 1:
                        k_idx = torch.randint(0, b_returns_dist.size(1), (mb_inds.size(0),), device=device)
                        mb_targets = b_returns_dist[mb_inds, k_idx].unsqueeze(1)
                    else:
                        mb_targets = b_returns_dist[mb_inds]

                    mb_critic_w = b_critic_weights[mb_inds] if b_critic_weights is not None else None
                    v_loss, critic_stats = agent.critic.loss(
                        x=mb_targets,
                        cond=mb_obs,
                        old_model=critic_old_model,
                        sample_weights=mb_critic_w,
                        return_stats=True,
                    )

                    total_loss = actor_loss + v_loss * float(args.vf_coef)
                    joint_optimizer.zero_grad()
                    total_loss.backward()
                    joint_gn = nn.utils.clip_grad_norm_(
                        actor_params + critic_params, float(args.max_grad_norm)
                    )
                    joint_optimizer.step()
                    clamp_actor_logstd_with_momentum_reset(
                        agent.actor_logstd, joint_optimizer, float(args.logstd_min), float(args.logstd_max)
                    )

                    accumulate_metrics(
                        window_metric_sums,
                        window_metric_counts,
                        "train/",
                        {
                            "policy_loss": pg_loss.item(),
                            "value_loss": v_loss.item(),
                            "entropy": entropy_loss.item(),
                            "old_approx_kl": old_approx_kl.item(),
                            "approx_kl": approx_kl.item(),
                            "clipfrac": clipfrac.item(),
                            "actor_grad_norm": float(joint_gn),
                            "critic_grad_norm": float(joint_gn),
                        },
                    )
                    accumulate_metrics(window_metric_sums, window_metric_counts, "critic/", critic_stats)

                if args.target_kl is not None and epoch_kl_vals and float(np.mean(epoch_kl_vals)) > float(args.target_kl):
                    break

        # Update frozen observation stats ONCE after PPO/critic epochs (before next iteration)
        if args.freeze_rollout_obs_norm and iteration < args.num_iterations:
            agent.obs_stats.update(b_obs_raw)

        # Adaptive KL learning rate schedule (optional, off by default unless enabled)
        if args.kl_adaptive_lr and epoch_kls and iteration > int(args.kl_lr_warmup_iters):
            mean_kl = float(np.mean(epoch_kls))
            opt = actor_optimizer if args.separate_optimizers else joint_optimizer
            cur_lr = opt.param_groups[0]["lr"]
            if mean_kl > args.desired_kl * 2.0:
                cur_lr = max(float(args.lr_min), cur_lr / 1.5)
            elif mean_kl < args.desired_kl / 2.0 and mean_kl > 0.0:
                cur_lr = min(float(args.lr_max), cur_lr * 1.5)
            opt.param_groups[0]["lr"] = cur_lr

        # Update reference velocity field (critic_old)
        if old_critic_mode == "ema":
            tau = float(args.old_critic_ema_tau)
            with torch.no_grad():
                for old_p, new_p in zip(agent.critic_old.parameters(), agent.critic.parameters()):
                    old_p.data.mul_(tau).add_(new_p.data, alpha=1.0 - tau)
                for old_b, new_b in zip(agent.critic_old.buffers(), agent.critic.buffers()):
                    old_b.copy_(new_b)
        elif old_critic_mode == "hard":
            agent.critic_old.load_state_dict(agent.critic.state_dict())
        elif old_critic_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown old_critic_update: {args.old_critic_update}")

        if iteration == 1 or iteration % int(args.metrics_interval) == 0 or iteration == args.num_iterations:
            sps = int(global_step / max(time.time() - start_time, 1e-6))
            cur_actor_lr = (
                actor_optimizer.param_groups[0]["lr"]
                if args.separate_optimizers
                else joint_optimizer.param_groups[0]["lr"]
            )
            cur_critic_lr = (
                critic_optimizer.param_groups[0]["lr"]
                if args.separate_optimizers
                else joint_optimizer.param_groups[0]["lr"]
            )
            window_metrics: Dict[str, Any] = {
                k: window_metric_sums[k] / max(window_metric_counts.get(k, 1), 1)
                for k in window_metric_sums
            }
            if window_episode_returns:
                win_ep = compute_return_summary(window_episode_returns, window_episode_lengths)
                if win_ep is not None:
                    window_metrics.update(
                        {
                            "episode/return_mean": win_ep["return_mean"],
                            "episode/return_std": win_ep["return_std"],
                            "episode/return_median": win_ep["return_median"],
                            "episode/return_cvar10": win_ep["return_cvar10"],
                            "episode/return_max": win_ep["return_max"],
                            "episode/length_mean": win_ep["length_mean"],
                            "episode/window_count": win_ep["n_episodes"],
                        }
                    )
            window_metrics.update(
                {
                    "run/sps": sps,
                    "run/global_step": global_step,
                    "run/iteration": iteration,
                    "run/actor_lr": cur_actor_lr,
                    "run/critic_lr": cur_critic_lr,
                    "run/episode_count": total_episode_count,
                }
            )
            last_iteration_metrics = window_metrics
            record = {
                "run_name": run_name,
                "env_id": args.env_id,
                "seed": args.seed,
                "gpu_id": t_args.gpu_id,
                "iteration": iteration,
                "global_step": global_step,
                "timestamp": datetime.datetime.now().isoformat(),
            }
            record.update(last_iteration_metrics)
            append_jsonl(metrics_jsonl, record)
            if iteration % (int(args.metrics_interval) * 5) == 0 or iteration == args.num_iterations:
                ep_m = last_iteration_metrics.get("episode/return_mean", float("nan"))
                vl = last_iteration_metrics.get("train/value_loss", float("nan"))
                kl = last_iteration_metrics.get("train/approx_kl", float("nan"))
                ess = last_iteration_metrics.get("rollout/weight_ess_ratio", float("nan"))
                print(
                    f"[{args.env_id} s{args.seed}] iter={iteration}/{args.num_iterations} "
                    f"step={global_step} sps={sps} ep_ret={ep_m:.2f} vloss={vl:.3f} kl={kl:.4f} ess={ess:.3f}"
                )
            safe_json_dump(
                status_json,
                {
                    "state": "running",
                    "run_name": run_name,
                    "env_id": args.env_id,
                    "seed": args.seed,
                    "gpu_id": t_args.gpu_id,
                    "iteration": iteration,
                    "global_step": global_step,
                    "effective_total_timesteps": args.effective_total_timesteps,
                    "sps": sps,
                    "best_episode_return": best_episode_return if best_episode_return != float("-inf") else None,
                    "last_episode_return": last_episode_return,
                    "metrics": last_iteration_metrics,
                },
            )
            window_metric_sums.clear()
            window_metric_counts.clear()
            window_episode_returns.clear()
            window_episode_lengths.clear()

    reward_log.flush()
    os.fsync(reward_log.fileno())
    reward_log.close()

    episodes_all_log.flush()
    os.fsync(episodes_all_log.fileno())
    episodes_all_log.close()

    # Post-training deterministic greedy evaluation (frozen obs_stats, after closing rewards.txt!)
    greedy_eval_result = run_greedy_eval(
        envs=envs,
        agent=agent,
        cfg=args,
        device=device,
        act_shape=act_shape,
        explicit_max_steps=explicit_greedy_max_steps,
    )
    if greedy_eval_result is not None:
        safe_json_dump(greedy_eval_json, greedy_eval_result)
        ge_m = greedy_eval_result.get("mean")
        ge_s = greedy_eval_result.get("std")
        ge_n = greedy_eval_result.get("n_episodes", 0)
        if ge_m is not None and ge_s is not None:
            print(
                f"[{args.env_id} s{args.seed}] greedy_eval: "
                f"mean={ge_m:.2f}±{ge_s:.2f} med={greedy_eval_result['median']:.2f} "
                f"cvar10={greedy_eval_result['cvar10']:.2f} n={ge_n} "
                f"({greedy_eval_result['elapsed_sec']:.1f}s)"
            )

    final_payload = {
        "state": "finished",
        "run_name": run_name,
        "env_id": args.env_id,
        "seed": args.seed,
        "gpu_id": t_args.gpu_id,
        "global_step": global_step,
        "iterations": args.num_iterations,
        "total_iterations": args.num_iterations,
        "requested_total_timesteps": args.total_timesteps,
        "effective_total_timesteps": args.effective_total_timesteps,
        "completed_budget": global_step >= args.effective_total_timesteps,
        "reward_log_path": str(reward_log_path),
        "episodes_all_jsonl": str(episodes_all_jsonl),
        "best_episode_return": best_episode_return if best_episode_return != float("-inf") else None,
        "last_episode_return": last_episode_return,
        "last_episode_length": last_episode_length,
        "total_episode_count": total_episode_count,
        "finished_at": datetime.datetime.now().isoformat(),
        "metrics": last_iteration_metrics,
    }
    if greedy_eval_result is not None:
        final_payload["greedy_eval_path"] = str(greedy_eval_json)
        final_payload["greedy_eval"] = greedy_eval_result
    safe_json_dump(summary_json, final_payload)
    safe_json_dump(status_json, final_payload)
    sys.stdout.flush()
    sys.stderr.flush()
    if args.fast_exit_on_complete and final_payload["completed_budget"]:
        # Avoid Isaac Gym / PhysX C++ teardown segfault (exit 139) on FrankaCubeStack
        os._exit(0)


if __name__ == "__main__":
    main()
