import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierTimeEmb(nn.Module):
    """Proper continuous-time embedding for t in [0, 1].

    Fixes the DDPM scale bug in original SinusoidalPosEmb where t in [0, 1]
    was multiplied by 10000^{-i/(d/2-1)}, making half of the channels constant.
    Uses log-spaced frequencies spanning [1, max_freq] scaled by 2*pi.
    """

    def __init__(self, dim: int, max_freq: float = 32.0):
        super().__init__()
        self.dim = dim
        half_dim = dim // 2
        freqs = torch.exp(
            torch.linspace(0.0, math.log(max_freq), half_dim)
        ) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t.unsqueeze(-1) * self.freqs.unsqueeze(0)
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class LegacySinusoidalPosEmb(nn.Module):
    """Original FlowCritic time embedding (kept for ablation)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=x.dtype) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


def _init_linear(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class ResBlock(nn.Module):
    """Pre-LayerNorm SiLU Residual Block with FiLM time-state modulation."""

    def __init__(self, hidden_size: int, cond_size: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.film = nn.Linear(cond_size, hidden_size * 2)
        self.act = nn.SiLU()

        nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=0.1)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(c).chunk(2, dim=-1)
        out = self.norm1(h) * (1.0 + scale) + shift
        out = self.fc1(self.act(out))
        out = self.fc2(self.act(self.norm2(out)))
        return h + out


class VelocityNetPP(nn.Module):
    """Modernized velocity field network for FlowCritic++.

    Features:
    - Proper Fourier time embedding for t in [0, 1]
    - Separate condition/state encoder + FiLM-modulated residual MLP blocks
    - LayerNorm + SiLU (eliminates ReLU dead units and deep gradient instability)
    - Small-gain output head for smooth initial velocity fields
    """

    def __init__(
        self,
        condition_dim: int,
        out_dim: int = 1,
        hidden_size: int = 512,
        time_dim: int = 64,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            FourierTimeEmb(time_dim),
            nn.Linear(time_dim, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, time_dim),
        )
        self.in_proj = nn.Linear(condition_dim + time_dim + out_dim, hidden_size)
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_size, time_dim) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_size)
        self.out_act = nn.SiLU()
        self.out_head = nn.Linear(hidden_size, out_dim)

        self.time_mlp.apply(_init_linear)
        nn.init.orthogonal_(self.in_proj.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj.bias)
        nn.init.orthogonal_(self.out_head.weight, gain=0.1)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, use_dropout: bool = False
    ) -> torch.Tensor:
        del use_dropout
        t_emb = self.time_mlp(t)
        x_flat = x.view(x.size(0), -1)
        h = self.in_proj(torch.cat([cond, t_emb, x_flat], dim=-1))
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out_head(self.out_act(self.out_norm(h)))


class VelocityNetMLP_LN(nn.Module):
    """Lightweight LayerNorm+SiLU MLP velocity field (closer to paper [512]x4)."""

    def __init__(
        self,
        condition_dim: int,
        out_dim: int = 1,
        hidden_size: int = 512,
        time_dim: int = 64,
        num_layers: int = 4,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            FourierTimeEmb(time_dim),
            nn.Linear(time_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, time_dim),
        )
        layers = []
        in_dim = condition_dim + time_dim + out_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_size))
            layers.append(nn.LayerNorm(hidden_size))
            layers.append(nn.SiLU())
            in_dim = hidden_size
        layers.append(nn.Linear(hidden_size, out_dim))
        self.net = nn.Sequential(*layers)
        self.out_head = self.net[-1]
        self.apply(_init_linear)
        nn.init.orthogonal_(self.out_head.weight, gain=0.1)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, t: torch.Tensor, use_dropout: bool = False
    ) -> torch.Tensor:
        del use_dropout
        t_emb = self.time_mlp(t)
        x_flat = x.view(x.size(0), -1)
        return self.net(torch.cat([cond, t_emb, x_flat], dim=-1))


class FactoredVelocityNetPP(nn.Module):
    """Factored state-encoder flow network for FlowCritic++.

    Factors condition/state encoding out of the ODE integration loop so
    `state_encoder(cond)` runs ONCE per state instead of `K * NFE` times,
    while explicitly projecting `x` with balanced variance and conditioning
    each Pre-LN SiLU ResBlock's FiLM on `(t_emb, x)`.
    """

    def __init__(
        self,
        condition_dim: int,
        out_dim: int = 1,
        hidden_size: int = 512,
        time_dim: int = 64,
        num_blocks: int = 2,
    ):
        super().__init__()
        self.condition_dim = condition_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.time_dim = time_dim

        self.state_encoder = nn.Sequential(
            nn.Linear(condition_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.x_proj = nn.Linear(out_dim, hidden_size)
        self.time_mlp = nn.Sequential(
            FourierTimeEmb(time_dim),
            nn.Linear(time_dim, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, time_dim),
        )
        self.blocks = nn.ModuleList(
            [ResBlock(hidden_size, time_dim + out_dim) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_size)
        self.out_act = nn.SiLU()
        self.out_head = nn.Linear(hidden_size, out_dim)

        self.state_encoder.apply(_init_linear)
        self.time_mlp.apply(_init_linear)
        # Match per-coordinate RMS (~0.6) of LayerNorm+SiLU state_encoder output so 1D x is never drowned out.
        nn.init.normal_(self.x_proj.weight, mean=0.0, std=0.6 / math.sqrt(max(out_dim, 1)))
        nn.init.zeros_(self.x_proj.bias)
        nn.init.orthogonal_(self.out_head.weight, gain=0.1)
        nn.init.zeros_(self.out_head.bias)

    def encode_cond(self, cond: torch.Tensor) -> torch.Tensor:
        return self.state_encoder(cond)

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor],
        t: torch.Tensor,
        c_emb: Optional[torch.Tensor] = None,
        use_dropout: bool = False,
    ) -> torch.Tensor:
        del use_dropout
        if c_emb is None:
            if cond is None:
                raise ValueError("Either cond or c_emb must be provided.")
            c_emb = self.encode_cond(cond)
        x_flat = x.view(x.size(0), -1)
        x_emb = self.x_proj(x_flat)
        if t.dim() == 0 or t.numel() == 1:
            t_emb = self.time_mlp(t.reshape(1)).expand(x_flat.size(0), -1)
        else:
            t_emb = self.time_mlp(t)
        h = c_emb + x_emb
        film_cond = torch.cat([t_emb, x_flat], dim=-1)
        for block in self.blocks:
            h = block(h, film_cond)
        return self.out_head(self.out_act(self.out_norm(h)))


class RunningStats(nn.Module):
    """Observation or target normalizer supporting EMA or Welford running stats."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        mode: str = "ema",
        ema_tau: float = 0.99,
        eps: float = 1e-6,
        clip_val: Optional[float] = None,
        std_floor: float = 0.0,
    ):
        super().__init__()
        self.mode = mode.lower()
        self.ema_tau = float(ema_tau)
        self.eps = float(eps)
        self.clip_val = clip_val
        self.std_floor = float(std_floor)
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(0.0))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if self.mode == "none":
            return
        flat = x.detach().reshape(-1, *self.mean.shape).float()
        if flat.numel() == 0:
            return
        batch_count = float(flat.shape[0])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        if self.count.item() == 0.0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var.clamp_min(self.eps))
            self.count.fill_(batch_count)
            return

        if self.mode == "ema":
            # Use adaptive warmup tau during the very first few updates so early stats lock in quickly
            updates = self.count.item() / max(batch_count, 1.0)
            tau = min(self.ema_tau, max(0.0, 1.0 - 1.0 / (updates + 1.0)))
            delta = batch_mean - self.mean
            self.mean.mul_(tau).add_(batch_mean, alpha=1.0 - tau)
            # Track total variance including mean shift
            self.var.mul_(tau).add_(
                (batch_var + tau * delta.pow(2)).clamp_min(self.eps), alpha=1.0 - tau
            )
            self.var.clamp_(min=self.eps)
            self.count.add_(batch_count)
        elif self.mode in {"cumulative", "running"}:
            total = self.count + batch_count
            delta = batch_mean - self.mean
            new_mean = self.mean + delta * (batch_count / total)
            m_a = self.var * self.count
            m_b = batch_var * batch_count
            corr = delta.pow(2) * self.count * batch_count / total
            new_var = (m_a + m_b + corr) / total
            self.mean.copy_(new_mean)
            self.var.copy_(new_var.clamp_min(self.eps))
            self.count.fill_(total)
        else:
            raise ValueError(f"Unknown RunningStats mode: {self.mode}")

    def std(self) -> torch.Tensor:
        s = torch.sqrt(self.var.clamp_min(self.eps))
        if self.std_floor > 0.0:
            s = s.clamp_min(self.std_floor)
        return s

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return x
        out = (x - self.mean.to(x.dtype)) / self.std().to(x.dtype)
        if self.clip_val is not None:
            out = torch.clamp(out, -self.clip_val, self.clip_val)
        return out

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return x
        return x * self.std().to(x.dtype) + self.mean.to(x.dtype)


class FlowMatchingPP(nn.Module):
    """FlowCritic++ Generative Value Distribution Model.

    Key upgrades over original FlowMatching:
    1. Stratified / Quasi-Monte-Carlo (QMC) Gaussian prior sampling:
       Eliminates ~24% MC noise in sample mean and std at n=10 for free, and
       exploits 1D ODE monotonicity so samples map to exact quantiles.
    2. Iteration-level EMA target normalization (updated ONCE per rollout
       instead of 8x per iteration with lagging cumulative Welford stats).
    3. Variance-reduced Conditional Flow Matching loss:
       - Antithetic / multi-pair sampling (e.g., paired (x0, -x0) & stratified t)
       - Supports smooth Huber loss and soft velocity trust-region regularization
         (fixes the zero-gradient dead zone of hard max-clipped velocity loss).
    4. Midpoint / Heun 2nd-order ODE solver options (higher accuracy at low NFE).
    """

    def __init__(
        self,
        state_dim: int,
        model: nn.Module,
        device: str = "cuda",
        sigma: float = 0.0,
        prior_std: float = 1.0,
        target_norm: str = "ema",
        target_norm_ema_tau: float = 0.98,
        target_norm_eps: float = 1e-6,
        ode_solver: str = "midpoint",
        prior_sampling: str = "qmc_jitter",
        cfm_pairs: int = 2,
        cfm_loss_type: str = "huber",
        huber_delta: float = 2.0,
        velocity_reg_mode: str = "soft_l2",
        velocity_reg_coef: float = 0.1,
        velocity_clip_delta: float = 0.2,
        pred_type: str = "v",
        popart: bool = False,
        time_sampling: str = "uniform",
        logit_normal_std: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.state_dim = state_dim
        self.device = device
        self.sigma = float(sigma)
        self.prior_std = float(prior_std)
        self.ode_solver = ode_solver.lower()
        self.prior_sampling = prior_sampling.lower()
        self.cfm_pairs = max(1, int(cfm_pairs))
        self.cfm_loss_type = cfm_loss_type.lower()
        self.huber_delta = float(huber_delta)
        self.velocity_reg_mode = velocity_reg_mode.lower()
        self.velocity_reg_coef = float(velocity_reg_coef)
        self.velocity_clip_delta = float(velocity_clip_delta)
        self.pred_type = pred_type.lower()
        if self.pred_type not in {"v", "x1"}:
            raise ValueError(f"Unknown pred_type: {pred_type}")
        self.popart = bool(popart)
        self.time_sampling = time_sampling.lower()
        if self.time_sampling not in {"uniform", "logit_normal"}:
            raise ValueError(f"Unknown time_sampling: {time_sampling}")
        self.logit_normal_std = float(logit_normal_std)
        if self.popart and self.pred_type == "x1":
            if not (hasattr(self.model, "out_head") and isinstance(self.model.out_head, nn.Linear)):
                raise ValueError(
                    "PopArt with pred_type='x1' requires model.out_head to be an nn.Linear layer."
                )

        self.target_stats = RunningStats(
            shape=(state_dim,),
            mode=target_norm,
            ema_tau=target_norm_ema_tau,
            eps=target_norm_eps,
        )
        self._time_grid_cache = {}
        self._time_ones_cache = {}
        self._qmc_cache = {}

    @staticmethod
    @torch.no_grad()
    def _popart_rescale_head(
        model: nn.Module,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
        new_mean: torch.Tensor,
        new_std: torch.Tensor,
    ) -> None:
        out_head = getattr(model, "out_head", None)
        if not isinstance(out_head, nn.Linear):
            return
        w = out_head.weight
        b = out_head.bias
        device = w.device
        dtype = w.dtype
        o_mean = old_mean.to(device=device, dtype=torch.float64)
        o_std = old_std.to(device=device, dtype=torch.float64)
        n_mean = new_mean.to(device=device, dtype=torch.float64)
        n_std = new_std.to(device=device, dtype=torch.float64).clamp_min(1e-8)
        scale = o_std / n_std
        w.data.copy_((w.data.to(torch.float64) * scale.view(-1, 1)).to(dtype))
        if b is not None:
            b_new = (o_std * b.data.to(torch.float64) + o_mean - n_mean) / n_std
            b.data.copy_(b_new.to(dtype))

    @torch.no_grad()
    def update_target_stats(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        was_init = self.target_stats.count.item() > 0.0
        old_mean = self.target_stats.mean.clone()
        old_std = self.target_stats.std().clone()

        self.target_stats.update(x.view(-1, self.state_dim))

        if (
            self.popart
            and self.pred_type == "x1"
            and was_init
            and self.target_stats.mode != "none"
        ):
            self._popart_rescale_head(
                self.model,
                old_mean=old_mean,
                old_std=old_std,
                new_mean=self.target_stats.mean,
                new_std=self.target_stats.std(),
            )

    def _get_time_grid(self, num_steps: int, ref: torch.Tensor) -> torch.Tensor:
        key = (num_steps, ref.device, ref.dtype)
        grid = self._time_grid_cache.get(key)
        if grid is None:
            grid = torch.linspace(0.0, 1.0, num_steps + 1, device=ref.device, dtype=ref.dtype)
            self._time_grid_cache[key] = grid
        return grid

    def _get_time_ones(self, batch_size: int, ref: torch.Tensor) -> torch.Tensor:
        key = (batch_size, ref.device, ref.dtype)
        ones = self._time_ones_cache.get(key)
        if ones is None:
            ones = torch.ones(batch_size, device=ref.device, dtype=ref.dtype)
            self._time_ones_cache[key] = ones
        return ones

    def _sample_prior_grid(
        self, bs: int, n_samples: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Returns [bs, n_samples, state_dim] prior samples."""
        if self.prior_sampling == "random" or self.state_dim != 1:
            return torch.randn(bs, n_samples, self.state_dim, device=device, dtype=dtype) * self.prior_std

        if self.prior_sampling == "qmc_fixed":
            key = (n_samples, device, dtype)
            z = self._qmc_cache.get(key)
            if z is None:
                u = (torch.arange(n_samples, device=device, dtype=dtype) + 0.5) / float(n_samples)
                z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
                if n_samples > 1:
                    z = z / z.std(unbiased=False).clamp_min(1e-8)
                self._qmc_cache[key] = z
            return (z.view(1, n_samples, 1).expand(bs, n_samples, 1).contiguous()) * self.prior_std

        if self.prior_sampling == "qmc_jitter":
            # Stratified quantile sampling: each stratum j draws u in [j/n, (j+1)/n]
            # Unbiased marginal N(0, prior_std^2), dramatically lower variance than iid randn.
            base = torch.arange(n_samples, device=device, dtype=dtype).view(1, n_samples, 1)
            u = (base + torch.rand(bs, n_samples, 1, device=device, dtype=dtype)) / float(n_samples)
            u = u.clamp(1e-5, 1.0 - 1e-5)
            z = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
            return z * self.prior_std

        raise ValueError(f"Unknown prior_sampling: {self.prior_sampling}")

    @staticmethod
    def _eval_model(
        model: nn.Module,
        x: torch.Tensor,
        cond: Optional[torch.Tensor],
        t: torch.Tensor,
        c_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if c_emb is not None:
            return model(x, cond=cond, t=t, c_emb=c_emb)
        return model(x, cond=cond, t=t)

    def _predict_velocity(
        self,
        y: torch.Tensor,
        cond: Optional[torch.Tensor],
        t_tensor: torch.Tensor,
        t_scalar: float,
        c_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pred = self._eval_model(self.model, y, cond, t_tensor, c_emb=c_emb)
        if self.pred_type == "x1":
            denom = max(1.0 - t_scalar, 1e-3)
            return (pred - y) / denom
        return pred

    def _integrate(
        self,
        x_ini: torch.Tensor,
        cond: Optional[torch.Tensor],
        num_steps: int,
        c_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if c_emb is None and cond is not None and hasattr(self.model, "encode_cond"):
            c_emb = self.model.encode_cond(cond)
        time_ones = self._get_time_ones(x_ini.size(0), x_ini)
        y = x_ini
        n_steps = max(1, int(num_steps))
        dt = 1.0 / float(n_steps)

        if self.ode_solver == "euler":
            for step_idx in range(n_steps):
                t0 = step_idx * dt
                v0 = self._predict_velocity(y, cond, time_ones * t0, t0, c_emb=c_emb)
                y = y + dt * v0
            return y
        if self.ode_solver == "midpoint":
            for step_idx in range(n_steps):
                t0 = step_idx * dt
                t_mid = t0 + 0.5 * dt
                v0 = self._predict_velocity(y, cond, time_ones * t0, t0, c_emb=c_emb)
                y_mid = y + 0.5 * dt * v0
                v_mid = self._predict_velocity(y_mid, cond, time_ones * t_mid, t_mid, c_emb=c_emb)
                y = y + dt * v_mid
            return y
        if self.ode_solver == "heun":
            for step_idx in range(n_steps):
                t0 = step_idx * dt
                t1 = min(1.0, (step_idx + 1) * dt)
                v0 = self._predict_velocity(y, cond, time_ones * t0, t0, c_emb=c_emb)
                if self.pred_type == "x1" and t1 > 0.98:
                    # Evaluate endpoint slope slightly before t=1 with consistent y_eval
                    # so (x1_hat - y)/(1 - t) stays singularity-free and exact on straight flows.
                    t1_eval = 0.98 if t0 < 0.98 else (t0 + 0.5 * (t1 - t0))
                    y_eval = y + (t1_eval - t0) * v0
                    v1 = self._predict_velocity(y_eval, cond, time_ones * t1_eval, t1_eval, c_emb=c_emb)
                else:
                    y_pred = y + dt * v0
                    v1 = self._predict_velocity(y_pred, cond, time_ones * t1, t1, c_emb=c_emb)
                y = y + 0.5 * dt * (v0 + v1)
            return y
        raise ValueError(f"Unknown ode_solver: {self.ode_solver}")

    def generate_multiple(
        self,
        cond: torch.Tensor,
        n_samples: int = 10,
        num_steps: int = 5,
        prior_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs = cond.size(0)
        if prior_override is not None:
            x_ini = prior_override.reshape(bs * n_samples, self.state_dim)
        else:
            x_ini = self._sample_prior_grid(bs, n_samples, cond.device, cond.dtype).reshape(
                bs * n_samples, self.state_dim
            )
        if hasattr(self.model, "encode_cond"):
            c_emb = self.model.encode_cond(cond).repeat_interleave(n_samples, dim=0)
            final = self._integrate(x_ini, None, num_steps, c_emb=c_emb)
        else:
            cond_expanded = cond.repeat_interleave(n_samples, dim=0)
            final = self._integrate(x_ini, cond_expanded, num_steps)
        final = self.target_stats.denormalize(final)
        return final.view(bs, n_samples, self.state_dim)

    def _sample_time(
        self,
        bs: int,
        count: int,
        device: torch.device,
        dtype: torch.dtype,
        stratified: bool = True,
    ) -> torch.Tensor:
        if self.time_sampling == "uniform":
            if stratified and count > 1:
                strata = torch.arange(count, device=device, dtype=dtype).view(1, count)
                return (strata + torch.rand(bs, count, device=device, dtype=dtype)) / float(count)
            return torch.rand(bs, count, device=device, dtype=dtype)
        if self.time_sampling == "logit_normal":
            return torch.sigmoid(
                torch.randn(bs, count, device=device, dtype=dtype) * self.logit_normal_std
            ).clamp(1e-4, 1.0 - 1e-4)
        raise ValueError(f"Unknown time_sampling: {self.time_sampling}")

    def _elementwise_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.cfm_loss_type == "mse":
            return F.mse_loss(pred, target, reduction="none")
        if self.cfm_loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.huber_delta, reduction="none")
        raise ValueError(f"Unknown cfm_loss_type: {self.cfm_loss_type}")

    def loss(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        old_model: Optional[nn.Module] = None,
        sample_weights: Optional[torch.Tensor] = None,
        return_stats: bool = False,
    ):
        """Compute variance-reduced Conditional Flow Matching loss.

        Note: target_stats should be updated once per iteration BEFORE the
        epoch loop so all minibatches & old_model share a consistent coordinate frame.
        """
        bs = x.shape[0]
        target = self.target_stats.normalize(x.view(bs, self.state_dim))
        has_encode = hasattr(self.model, "encode_cond")

        # Variance reduction via true same-t antithetic prior pairs (+x0, -x0) and stratified t
        if self.cfm_pairs >= 2:
            half = self.cfm_pairs // 2
            x0_half = torch.randn(bs, half, self.state_dim, device=x.device, dtype=x.dtype) * self.prior_std
            t_half = self._sample_time(bs, half, x.device, x.dtype, stratified=True)
            x0_list = [x0_half, -x0_half]
            t_list = [t_half, t_half]
            if self.cfm_pairs % 2 == 1:
                x0_list.append(
                    torch.randn(bs, 1, self.state_dim, device=x.device, dtype=x.dtype) * self.prior_std
                )
                t_list.append(self._sample_time(bs, 1, x.device, x.dtype, stratified=False))
            x0 = torch.cat(x0_list, dim=1).reshape(bs * self.cfm_pairs, self.state_dim)
            t = torch.cat(t_list, dim=1).reshape(bs * self.cfm_pairs)
            target_rep = target.repeat_interleave(self.cfm_pairs, dim=0)
            if has_encode:
                c_emb_rep = self.model.encode_cond(cond).repeat_interleave(self.cfm_pairs, dim=0)
                cond_rep = None
            else:
                c_emb_rep = None
                cond_rep = cond.repeat_interleave(self.cfm_pairs, dim=0)
            if sample_weights is not None:
                w_rep = sample_weights.view(-1, 1).repeat_interleave(self.cfm_pairs, dim=0)
            else:
                w_rep = None
        else:
            x0 = torch.randn_like(target) * self.prior_std
            t = self._sample_time(bs, 1, x.device, x.dtype, stratified=False).reshape(bs)
            target_rep = target
            if has_encode:
                c_emb_rep = self.model.encode_cond(cond)
                cond_rep = None
            else:
                c_emb_rep = None
                cond_rep = cond
            w_rep = sample_weights.view(-1, 1) if sample_weights is not None else None

        t_col = t.view(-1, 1)
        xt = t_col * target_rep + (1.0 - t_col) * x0
        if self.sigma > 0.0:
            xt = xt + self.sigma * torch.randn_like(xt)

        if self.pred_type == "v":
            reg_target = target_rep - x0
        elif self.pred_type == "x1":
            reg_target = target_rep
        else:
            raise ValueError(f"Unknown pred_type: {self.pred_type}")

        pred_new = self._eval_model(self.model, xt, cond_rep, t, c_emb=c_emb_rep)
        base_loss = self._elementwise_loss(pred_new, reg_target)

        clip_ratio = torch.zeros((), device=x.device, dtype=x.dtype)
        trust_reg = torch.zeros((), device=x.device, dtype=x.dtype)

        if old_model is not None and self.velocity_reg_mode != "none":
            with torch.no_grad():
                if hasattr(old_model, "encode_cond"):
                    old_c_emb = old_model.encode_cond(cond)
                    old_c_emb_rep = (
                        old_c_emb.repeat_interleave(self.cfm_pairs, dim=0)
                        if self.cfm_pairs >= 2
                        else old_c_emb
                    )
                    pred_old = self._eval_model(old_model, xt, None, t, c_emb=old_c_emb_rep)
                else:
                    old_cond_rep = (
                        cond_rep
                        if cond_rep is not None
                        else (cond.repeat_interleave(self.cfm_pairs, dim=0) if self.cfm_pairs >= 2 else cond)
                    )
                    pred_old = self._eval_model(old_model, xt, old_cond_rep, t)
            diff = pred_new - pred_old
            clip_ratio = (diff.abs() > self.velocity_clip_delta).float().mean()
            if self.velocity_reg_mode == "hard_clip":
                pred_clipped = pred_old + torch.clamp(diff, -self.velocity_clip_delta, self.velocity_clip_delta)
                loss_clipped = self._elementwise_loss(pred_clipped, reg_target)
                per_sample = torch.max(base_loss, loss_clipped)
            elif self.velocity_reg_mode == "soft_l2":
                # Smooth trust-region regularizer: no zero-gradient dead zone!
                reg = F.mse_loss(pred_new, pred_old, reduction="none")
                trust_reg = reg.mean().detach()
                per_sample = base_loss + self.velocity_reg_coef * reg
            elif self.velocity_reg_mode == "soft_huber":
                reg = F.huber_loss(pred_new, pred_old, delta=self.velocity_clip_delta, reduction="none")
                trust_reg = reg.mean().detach()
                per_sample = base_loss + self.velocity_reg_coef * reg
            else:
                raise ValueError(f"Unknown velocity_reg_mode: {self.velocity_reg_mode}")
        else:
            per_sample = base_loss

        if w_rep is not None:
            final_loss = (per_sample * w_rep).mean()
        else:
            final_loss = per_sample.mean()

        if not return_stats:
            return final_loss

        stats = {
            "loss_base": base_loss.detach().mean(),
            "trust_reg": trust_reg,
            "clip_ratio": clip_ratio.detach(),
            "target_batch_mean": x.detach().mean(),
            "target_batch_std": x.detach().std(unbiased=False),
            "target_norm_mean": self.target_stats.mean.detach().mean(),
            "target_norm_std": self.target_stats.std().detach().mean(),
        }
        return final_loss, stats
