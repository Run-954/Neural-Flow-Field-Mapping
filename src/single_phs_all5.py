"""Single-base PHS dynamics and causal EMG control in centered radians."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .hopf_phs_bridge import AnchoredHopfPHSDform, Field, field_alignment, phs_velocity
from .unified_model import UKF_QU_GRID, UnifiedHopfFlow

V050_CHECKPOINT = Path(
    "D:/Projects/nffm-worktrees/nffm-v050-unified-framework/runs/v0.5.0_unified_framework/models/s001_3b_unified.pt"
)
V060_CAUSAL_GRU_CHECKPOINT = Path(
    "D:/Projects/nffm-worktrees/nffm-v060-online-causal/runs/v0.6.0_online_causal/models/online_causal_gru.pt"
)
BLEND_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
_SLOW_TAU = 0.30


def load_frozen_v060_causal_gru(checkpoint: Path = V060_CAUSAL_GRU_CHECKPOINT) -> UnifiedHopfFlow:
    """Load the frozen, strictly causal v0.6.0 model on CPU."""
    model = UnifiedHopfFlow()
    model.encoder = nn.GRU(12, 128, batch_first=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def unified_phs_alignment_loss(
    model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, f_auto: Field, g_base_phs: Field,
    z_all5: Tensor, q_all5: Tensor, z_lvl_auto: Tensor, q_lvl_truth: Tensor,
    *, w_dir: float = 1.0, w_spd: float = 0.2, w_anc: float = 10.0, w_reg: float = 1e-3,
    off_cycle_field_weight: float = 1.0,
) -> Tensor:
    """Align the base and all-scene fields and anchor all controlled frames in radians."""
    if off_cycle_field_weight == 1.0:
        # Preserve v0.8.0's frame-weighted objective at the default.
        q_hat, fwd_cos, inv_cos, residual = field_alignment(
            mapping, f_auto, g_base_phs, torch.cat((z_lvl_auto, z_all5)), torch.cat((q_lvl_truth, q_all5)),
            use_speed_warp=True,
        )
        q_hat_all5 = q_hat[len(z_lvl_auto):]
        direction = 1 - (fwd_cos.mean() + inv_cos.mean()) / 2
        speed_mse = residual.square().mean()
    else:
        _, fwd_lvl, inv_lvl, residual_lvl = field_alignment(
            mapping, f_auto, g_base_phs, z_lvl_auto, q_lvl_truth, use_speed_warp=True,
        )
        dir_lvl = 1 - (fwd_lvl.mean() + inv_lvl.mean()) / 2
        spd_lvl = residual_lvl.square().mean()
        direction, speed_mse = dir_lvl, spd_lvl
        if off_cycle_field_weight > 0:
            q_hat_all5, fwd_all5, inv_all5, residual_all5 = field_alignment(
                mapping, f_auto, g_base_phs, z_all5, q_all5, use_speed_warp=True,
            )
            dir_all5 = 1 - (fwd_all5.mean() + inv_all5.mean()) / 2
            spd_all5 = residual_all5.square().mean()
            total_weight = 1 + off_cycle_field_weight
            direction = (dir_lvl + off_cycle_field_weight * dir_all5) / total_weight
            speed_mse = (spd_lvl + off_cycle_field_weight * spd_all5) / total_weight
        else:
            q_hat_all5 = mapping(z_all5)
    anchor_mse = (q_hat_all5 - q_all5).square().mean()
    return (
        w_dir * direction + w_spd * speed_mse
        + w_anc * anchor_mse + w_reg * mapping.deformation_energy(z_all5)
    )


def pushforward_control_velocity(
    model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, q: Tensor, u: Tensor,
) -> Tensor:
    """Push a control [..., 3] through the affine RK4 readout at q [..., 2] in rad/s."""
    z = mapping.inverse(q)
    v_ctrl = model.control_drift(z, u)
    affine = mapping.A.T
    w, dw = z @ affine + mapping.b, v_ctrl @ affine
    linear_in, tanh_in, linear_hidden, tanh_hidden, linear_out = mapping.ode_net

    def ode_with_tangent(points: Tensor, tangent: Tensor) -> tuple[Tensor, Tensor]:
        # The elementwise tanh derivative kernel computes (1 - hidden²) * dh.
        hidden = tanh_in(linear_in(points))
        tangent = torch.ops.aten.tanh_backward(F.linear(tangent, linear_in.weight), hidden)
        hidden = tanh_hidden(linear_hidden(hidden))
        tangent = torch.ops.aten.tanh_backward(F.linear(tangent, linear_hidden.weight), hidden)
        return linear_out(hidden), F.linear(tangent, linear_out.weight)

    # Differentiate each RK4 stage at its own intermediate state.
    step = 1.0 / mapping.ode_steps
    half_step = step / 2
    for _ in range(mapping.ode_steps):
        k1, dk1 = ode_with_tangent(w, dw)
        k2, dk2 = ode_with_tangent(torch.add(w, k1, alpha=half_step), torch.add(dw, dk1, alpha=half_step))
        k3, dk3 = ode_with_tangent(torch.add(w, k2, alpha=half_step), torch.add(dw, dk2, alpha=half_step))
        k4, dk4 = ode_with_tangent(torch.add(w, k3, alpha=step), torch.add(dw, dk3, alpha=step))
        w = torch.add(w, k1 + 2 * (k2 + k3) + k4, alpha=step / 6)
        dw = torch.add(dw, dk1 + 2 * (dk2 + dk3) + dk4, alpha=step / 6)
    return dw


def phs_closed_loop_velocity(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    q: Tensor, u: Tensor, *, alpha_blend: float = 1.0,
) -> Tensor:
    """Evaluate the time-warped base field plus the EMG control velocity in rad/s."""
    v_base = mapping.speed_ratio(q) * phs_velocity(shaper, q)
    if alpha_blend == 0.0:
        return v_base
    return v_base + alpha_blend * pushforward_control_velocity(model, mapping, q, u)


def step_phs_closed_loop(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    q: Tensor, u: Tensor, *, dt: float = 0.01, alpha_blend: float = 1.0, substeps: int = 2,
) -> Tensor:
    """Advance one frame in centered radians with zero-order hold on the control."""
    h = dt / substeps
    for _ in range(substeps):
        v = phs_closed_loop_velocity(shaper, model, mapping, q, u, alpha_blend=alpha_blend)
        q = q + h * phs_closed_loop_velocity(
            shaper, model, mapping, q + (h / 2) * v, u, alpha_blend=alpha_blend,
        )
    return q


def rollout_phs_closed_loop(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, z0: Tensor,
    u_seq: Tensor, *, dt: float = 0.01, alpha_blend: float = 1.0, substeps: int = 2,
) -> Tensor:
    """Integrate frame-0 latent ICs using [T, ..., 3] controls and return q1 through qT."""
    q = mapping(z0)
    frames = []
    for u in u_seq:
        q = step_phs_closed_loop(shaper, model, mapping, q, u, dt=dt, alpha_blend=alpha_blend, substeps=substeps)
        frames.append(q)
    return torch.stack(frames) if frames else q.unsqueeze(0)[:0]


class _PHSUKF:
    """Maintain a float64 position and slow-control posterior per independent stream."""

    def __init__(
        self, shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
        position0: Tensor, q_diag: Tensor, r_var: float, *, dt: float, alpha_blend: float, substeps: int,
        slow_tau: float = _SLOW_TAU, alpha: float = 0.3, beta: float = 2.0, kappa: float = 0.0,
    ) -> None:
        self.shaper, self.model, self.mapping = shaper, model, mapping
        self.dt, self.alpha_blend, self.substeps = dt, alpha_blend, substeps
        self.r_var, self.decay = r_var, math.exp(-dt / slow_tau)
        position0 = position0.double()
        self.state = torch.cat((position0, position0.new_zeros((*position0.shape[:-1], 3))), dim=-1)
        q_diag = q_diag.to(self.state)
        self.process_cov = torch.diag_embed(q_diag)
        self.covariance = self.process_cov.expand(*position0.shape[:-1], 5, 5)
        self.jitter = 1e-6 * torch.eye(5, device=position0.device, dtype=torch.float64)
        self.spread = alpha**2 * (5 + kappa)
        self.mean_weights = q_diag.new_full((11,), 0.5 / self.spread)
        self.mean_weights[0] = 1 - 5 / self.spread
        self.cov_weights = self.mean_weights.clone()
        self.cov_weights[0] += 1 - alpha**2 + beta

    def _sigma_points(self, center: Tensor, covariance: Tensor) -> Tensor:
        offsets = torch.linalg.cholesky(self.spread * covariance + self.jitter).mT
        center = center.unsqueeze(-2)
        return torch.cat((center, center + offsets, center - offsets), dim=-2)

    def update(self, control: Tensor, observation: Tensor | float | None) -> Tensor:
        points = self._sigma_points(self.state, self.covariance)
        slow = points[..., 2:]
        # The frozen transition and readout retain the model's arithmetic dtype.
        position_next = self._transition(
            points[..., :2].to(control), (control.unsqueeze(-2) + slow).to(control),
        )
        propagated = torch.cat((position_next.double(), self.decay * slow), dim=-1)
        state_pred = self.mean_weights @ propagated
        residual = propagated - state_pred.unsqueeze(-2)
        cov_pred = residual.mT @ (self.cov_weights[:, None] * residual) + self.process_cov
        self.state, self.covariance = state_pred, cov_pred
        if observation is not None:
            # Resample after adding process noise, as in the latent v0.6.0 UKF.
            points = self._sigma_points(state_pred, cov_pred)
            hip = self._observe_hip(points, control)
            hip_pred = hip @ self.mean_weights
            hip_residual = hip - hip_pred.unsqueeze(-1)
            weighted_hip = self.cov_weights * hip_residual
            innovation_var = (weighted_hip * hip_residual).sum(dim=-1) + self.r_var
            cross_cov = ((points - state_pred.unsqueeze(-2)) * weighted_hip.unsqueeze(-1)).sum(dim=-2)
            gain = cross_cov / innovation_var.unsqueeze(-1)
            innovation = torch.as_tensor(observation, dtype=torch.float64, device=hip.device) - hip_pred
            self.state = state_pred + gain * innovation.unsqueeze(-1)
            covariance = cov_pred - cross_cov.unsqueeze(-1) * gain.unsqueeze(-2)
            self.covariance = (covariance + covariance.mT) / 2
        return self.state[..., :2].to(control)

    def _transition(self, position: Tensor, control: Tensor) -> Tensor:
        raise NotImplementedError

    def _observe_hip(self, points: Tensor, control: Tensor) -> Tensor:
        raise NotImplementedError


class _PhysicalPHSUKF(_PHSUKF):
    """Use centered hip and knee angles as the UKF position."""

    def _transition(self, position: Tensor, control: Tensor) -> Tensor:
        return step_phs_closed_loop(
            self.shaper, self.model, self.mapping, position, control, dt=self.dt,
            alpha_blend=self.alpha_blend, substeps=self.substeps,
        )

    def _observe_hip(self, points: Tensor, control: Tensor) -> Tensor:
        return points[..., 0]


def _latent_transition(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    z: Tensor, control: Tensor, *, dynamics: str, dt: float, alpha_blend: float, substeps: int,
) -> Tensor:
    if dynamics == "hopf":
        return model.step(z, control)
    if dynamics == "phs_pullback":
        q_next = step_phs_closed_loop(
            shaper, model, mapping, mapping(z), control,
            dt=dt, alpha_blend=alpha_blend, substeps=substeps,
        )
        return mapping.inverse(q_next)
    raise ValueError(f"dynamics must be 'hopf' or 'phs_pullback', got {dynamics!r}")


class _LatentPHSUKF(_PHSUKF):
    """Estimate canonical Hopf coordinates using scalar physical hip observations."""

    def __init__(
        self, shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
        z0: Tensor, q_diag: Tensor, r_var: float, *, dynamics: str, dt: float,
        alpha_blend: float, substeps: int, slow_tau: float = _SLOW_TAU,
    ) -> None:
        super().__init__(
            shaper, model, mapping, z0, q_diag, r_var,
            dt=dt, alpha_blend=alpha_blend, substeps=substeps, slow_tau=slow_tau,
        )
        self.dynamics = dynamics

    def _transition(self, position: Tensor, control: Tensor) -> Tensor:
        return _latent_transition(
            self.shaper, self.model, self.mapping, position, control,
            dynamics=self.dynamics, dt=self.dt, alpha_blend=self.alpha_blend, substeps=self.substeps,
        )

    def _observe_hip(self, points: Tensor, control: Tensor) -> Tensor:
        return self.mapping(points[..., :2].to(control))[..., 0].double()


@torch.no_grad()
def run_phs_closed_loop_ukf(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, z0: Tensor,
    u_seq: Tensor, hip_obs_rad: Tensor, q_diag: Tensor, *, hip_obs_std_deg: float = 2.0,
    dt: float = 0.01, alpha_blend: float = 1.0, substeps: int = 2, slow_tau: float = _SLOW_TAU,
) -> tuple[Tensor, Tensor]:
    """Return filtered q [T, ..., 2] in centered radians and slow controls [T, ..., 3]."""
    ukf = _PhysicalPHSUKF(
        shaper, model, mapping, mapping(z0), q_diag, math.radians(hip_obs_std_deg)**2,
        dt=dt, alpha_blend=alpha_blend, substeps=substeps, slow_tau=slow_tau,
    )
    if hip_obs_rad.shape != u_seq.shape[:-1]:
        raise ValueError(f"hip_obs_rad must have shape {u_seq.shape[:-1]}, got {hip_obs_rad.shape}")
    states = []
    for u, hip in zip(u_seq, hip_obs_rad):
        ukf.update(u, hip)
        states.append(ukf.state)
    trajectory = torch.stack(states) if states else ukf.state.unsqueeze(0)[:0]
    return trajectory[..., :2].to(z0), trajectory[..., 2:]


@torch.no_grad()
def calibrate_phs_ukf_q(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    q_truths: Sequence[Tensor], u_seqs: Sequence[Tensor], *, q_u: float = 0.02,
    dt: float = 0.01, alpha_blend: float = 1.0, substeps: int = 2,
) -> Tensor:
    """Fit process variances from within-step Valid transitions in centered radians."""
    # Truth starts at frame 1. Control at frame t advances the state from t-1 to t.
    previous = torch.cat([q[:-1] for q in q_truths])
    target = torch.cat([q[1:] for q in q_truths])
    control = torch.cat([u[1:] for u in u_seqs])
    prediction = step_phs_closed_loop(
        shaper, model, mapping, previous, control, dt=dt, alpha_blend=alpha_blend, substeps=substeps,
    )
    variance = (target.double() - prediction.double()).var(dim=0, correction=0).clamp_min(1e-5)
    return torch.cat((variance, variance.new_full((3,), q_u)))


@torch.no_grad()
def select_phs_ukf_qu(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    z0: Tensor, q_truths: Sequence[Tensor], u_seqs: Sequence[Tensor],
    *, hip_obs_std_deg: float = 2.0, dt: float = 0.01, substeps: int = 2,
    grid: tuple[float, ...] = UKF_QU_GRID,
) -> tuple[float, Tensor]:
    """Select q_u by mean per-step knee RMSE in degrees over Valid."""
    spatial_var = calibrate_phs_ukf_q(
        shaper, model, mapping, q_truths, u_seqs, dt=dt, substeps=substeps,
    )[:2]
    candidates = torch.stack([
        torch.cat((spatial_var, spatial_var.new_full((3,), q_u))) for q_u in grid
    ])
    # Run the candidate-by-step grid together; padding is excluded from scoring.
    truth = pad_sequence(q_truths)
    controls = pad_sequence(u_seqs)
    n_candidates, n_steps = len(grid), len(q_truths)
    filtered, _ = run_phs_closed_loop_ukf(
        shaper, model, mapping, z0.expand(n_candidates, -1, -1),
        controls.unsqueeze(1).expand(-1, n_candidates, -1, -1),
        truth[..., 0].unsqueeze(1).expand(-1, n_candidates, -1),
        candidates[:, None].expand(-1, n_steps, -1),
        hip_obs_std_deg=hip_obs_std_deg, dt=dt, substeps=substeps,
    )
    error = torch.rad2deg(filtered[..., 1] - truth[..., 1].unsqueeze(1))
    scores = torch.stack([error[:len(q), :, i].square().mean(dim=0).sqrt() for i, q in enumerate(q_truths)])
    best = scores.mean(dim=0).argmin().item()
    return grid[best], candidates[best]


class OnlinePHSStreamingFilter:
    """Stream standardized [12] EMG frames through the causal GRU at 100 Hz."""

    def __init__(
        self, shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
        q_diag: Tensor | None = None, *, hip_obs_std_deg: float = 2.0, dt: float = 0.01,
        alpha_blend: float = 1.0, substeps: int = 2,
    ) -> None:
        if not isinstance(model.encoder, nn.GRU) or model.encoder.bidirectional:
            raise ValueError("OnlinePHSStreamingFilter requires a unidirectional GRU")
        self.shaper, self.model, self.mapping = shaper, model, mapping
        self.q_diag, self.r_var = q_diag, math.radians(hip_obs_std_deg)**2
        self.dt, self.alpha_blend, self.substeps = dt, alpha_blend, substeps

    @torch.no_grad()
    def reset(self, emg_0: Tensor) -> Tensor:
        """Reset from frame zero and return the initial physical position [2] in rad."""
        context, self.hidden = self.model.encoder(emg_0[None, None])
        self.q = self.mapping(self.model.ic_head(context[0, 0]))
        self.ukf = None if self.q_diag is None else _PhysicalPHSUKF(
            self.shaper, self.model, self.mapping, self.q, self.q_diag, self.r_var,
            dt=self.dt, alpha_blend=self.alpha_blend, substeps=self.substeps,
        )
        return self.q

    @torch.no_grad()
    def step(self, emg_t: Tensor, hip_obs_rad_t: Tensor | float | None = None) -> dict[str, Tensor]:
        """Advance one frame and return centered angles and bilateral contact probabilities."""
        context, self.hidden = self.model.encoder(emg_t[None, None], self.hidden)
        control = self.model.u_mean(context[0, 0])
        if self.ukf is None:
            self.q = step_phs_closed_loop(
                self.shaper, self.model, self.mapping, self.q, control, dt=self.dt,
                alpha_blend=self.alpha_blend, substeps=self.substeps,
            )
        else:
            self.q = self.ukf.update(control, hip_obs_rad_t)
        contact = self.model.predict_contact_logits(self.mapping.inverse(self.q)).sigmoid()
        return {"q": self.q, "contact_probs": contact}


def _benchmark_streaming(
    reset: Callable[[Tensor], Tensor], step: Callable[[Tensor, Tensor], dict[str, Tensor]],
    emg: Tensor, hip_obs_rad: Tensor, n_warmup: int, n_iters: int,
) -> dict[str, float]:
    """Time repeated causal prefixes, resetting each time the input step wraps."""
    if len(emg) < 2 or n_warmup < 0 or n_iters < 1:
        raise ValueError("Latency benchmark needs at least two EMG frames and one timed iteration")
    elapsed_ms = []
    for i in range(n_warmup + n_iters):
        frame = 1 + i % (len(emg) - 1)
        if frame == 1:
            reset(emg[0])
        emg_t, observation = emg[frame], hip_obs_rad[frame - 1]
        start = perf_counter()
        step(emg_t, observation)
        if i >= n_warmup:
            elapsed_ms.append((perf_counter() - start) * 1000)
    mean_ms = float(np.mean(elapsed_ms))
    return {
        "mean_ms": mean_ms, "frontend_plus_mean_ms": mean_ms + 5.0,
        **{f"p{p}_ms": float(np.percentile(elapsed_ms, p)) for p in (50, 95, 99)},
    }


@torch.no_grad()
def benchmark_phs_streaming_latency(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, emg: Tensor,
    hip_obs_rad: Tensor, q_diag: Tensor, *, hip_obs_std_deg: float = 2.0, dt: float = 0.01,
    substeps: int = 2, n_warmup: int = 20, n_iters: int = 200,
) -> dict[str, dict[str, float]]:
    """Time each complete inference frame on one CPU thread, excluding step resets."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        results = {}
        for mode, process_q in (("emg_only", None), ("emg_plus_ukf", q_diag)):
            stream = OnlinePHSStreamingFilter(
                shaper, model, mapping, process_q, hip_obs_std_deg=hip_obs_std_deg, dt=dt, substeps=substeps,
            )
            results[mode] = _benchmark_streaming(
                stream.reset, stream.step, emg, hip_obs_rad, n_warmup, n_iters,
            )
        return results
    finally:
        torch.set_num_threads(previous_threads)


@torch.no_grad()
def run_latent_phs_ukf(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, z0: Tensor,
    u_seq: Tensor, hip_obs_rad: Tensor, q_diag: Tensor, *, dynamics: str = "hopf",
    hip_obs_std_deg: float = 2.0, dt: float = 0.01, alpha_blend: float = 1.0,
    substeps: int = 2, slow_tau: float = _SLOW_TAU,
) -> tuple[Tensor, Tensor, Tensor]:
    """Filter [T, ..., 3] controls and centered hip radians, returning (q_rad, z, u_slow)."""
    if hip_obs_rad.shape != u_seq.shape[:-1]:
        raise ValueError(f"hip_obs_rad must have shape {u_seq.shape[:-1]}, got {hip_obs_rad.shape}")
    ukf = _LatentPHSUKF(
        shaper, model, mapping, z0, q_diag, math.radians(hip_obs_std_deg)**2,
        dynamics=dynamics, dt=dt, alpha_blend=alpha_blend, substeps=substeps, slow_tau=slow_tau,
    )
    states = []
    for control, hip in zip(u_seq, hip_obs_rad):
        ukf.update(control, hip)
        states.append(ukf.state)
    trajectory = torch.stack(states) if states else ukf.state.unsqueeze(0)[:0]
    z = trajectory[..., :2].to(z0)
    return mapping(z), z, trajectory[..., 2:]


@torch.no_grad()
def calibrate_latent_phs_ukf_q(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    z_trues: Sequence[Tensor], u_seqs: Sequence[Tensor], *, dynamics: str = "hopf",
    q_u: float = 0.02, dt: float = 0.01, substeps: int = 2,
) -> Tensor:
    """Estimate latent process variance from Valid trajectories [T+1, 2] with frame zero."""
    if not z_trues or len(z_trues) != len(u_seqs):
        raise ValueError("z_trues and u_seqs must contain the same nonzero number of steps")
    for i, (z, control) in enumerate(zip(z_trues, u_seqs)):
        if z.shape != (len(control) + 1, 2) or control.shape != (len(control), 3):
            raise ValueError(f"Valid step {i} must have z [T+1, 2] and controls [T, 3]")
    control = torch.cat(u_seqs)
    if not len(control):
        raise ValueError("Valid latent calibration requires at least one transition")
    prediction = _latent_transition(
        shaper, model, mapping, torch.cat([z[:-1] for z in z_trues]), control,
        dynamics=dynamics, dt=dt, alpha_blend=1.0, substeps=substeps,
    )
    residual = torch.cat([z[1:] for z in z_trues]).double() - prediction.double()
    variance = residual.var(dim=0, correction=0).clamp_min(1e-4)
    return torch.cat((variance, variance.new_full((3,), q_u)))


@torch.no_grad()
def select_latent_phs_ukf_qu(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, z0: Tensor,
    z_trues: Sequence[Tensor], q_truths: Sequence[Tensor], u_seqs: Sequence[Tensor],
    *, dynamics: str = "hopf", hip_obs_std_deg: float = 2.0, dt: float = 0.01,
    substeps: int = 2, grid: tuple[float, ...] = UKF_QU_GRID,
) -> tuple[float, Tensor]:
    """Select the slow-control variance by equal-step Valid knee RMSE in degrees."""
    spatial_var = calibrate_latent_phs_ukf_q(
        shaper, model, mapping, z_trues, u_seqs, dynamics=dynamics, dt=dt, substeps=substeps,
    )[:2]
    candidates = torch.stack([
        torch.cat((spatial_var, spatial_var.new_full((3,), q_u))) for q_u in grid
    ])
    # Evaluate every candidate on the same padded batch. Only native frames enter RMSE.
    truth, controls = pad_sequence(q_truths), pad_sequence(u_seqs)
    n_candidates, n_steps = len(grid), len(q_truths)
    filtered, _, _ = run_latent_phs_ukf(
        shaper, model, mapping, z0.expand(n_candidates, -1, -1),
        controls.unsqueeze(1).expand(-1, n_candidates, -1, -1),
        truth[..., 0].unsqueeze(1).expand(-1, n_candidates, -1),
        candidates[:, None].expand(-1, n_steps, -1),
        dynamics=dynamics, hip_obs_std_deg=hip_obs_std_deg, dt=dt, substeps=substeps,
    )
    error = torch.rad2deg(filtered[..., 1] - truth[..., 1].unsqueeze(1))
    scores = torch.stack([error[:len(q), :, i].square().mean(dim=0).sqrt() for i, q in enumerate(q_truths)])
    best = scores.mean(dim=0).argmin().item()
    return grid[best], candidates[best]


class OnlineLatentPHSUKFFilter:
    """Filter standardized EMG frames [12] and centered hip angles causally at 100 Hz."""

    def __init__(
        self, shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
        q_diag: Tensor, *, dynamics: str = "hopf", hip_obs_std_deg: float = 2.0,
        dt: float = 0.01, alpha_blend: float = 1.0, substeps: int = 2, slow_tau: float = _SLOW_TAU,
    ) -> None:
        if not isinstance(model.encoder, nn.GRU) or model.encoder.bidirectional:
            raise ValueError("OnlineLatentPHSUKFFilter requires a unidirectional GRU")
        if dynamics not in ("hopf", "phs_pullback"):
            raise ValueError(f"dynamics must be 'hopf' or 'phs_pullback', got {dynamics!r}")
        self.shaper, self.model, self.mapping = shaper, model, mapping
        self.q_diag, self.r_var = q_diag, math.radians(hip_obs_std_deg)**2
        self.dynamics, self.dt = dynamics, dt
        self.alpha_blend, self.substeps, self.slow_tau = alpha_blend, substeps, slow_tau

    @torch.no_grad()
    def reset(self, emg_0: Tensor) -> Tensor:
        """Initialize the hidden state and UKF from frame zero and return q [2] in radians."""
        context, self.hidden = self.model.encoder(emg_0[None, None])
        z0 = self.model.ic_head(context[0, 0])
        self.ukf = _LatentPHSUKF(
            self.shaper, self.model, self.mapping, z0, self.q_diag, self.r_var,
            dynamics=self.dynamics, dt=self.dt, alpha_blend=self.alpha_blend,
            substeps=self.substeps, slow_tau=self.slow_tau,
        )
        return self.mapping(z0)

    @torch.no_grad()
    def step(self, emg_t: Tensor, hip_obs_rad_t: Tensor | float) -> dict[str, Tensor]:
        """Assimilate this frame and return angles, latent state, slow bias and contact probabilities."""
        context, self.hidden = self.model.encoder(emg_t[None, None], self.hidden)
        self.control = self.model.u_mean(context[0, 0])
        z = self.ukf.update(self.control, hip_obs_rad_t)
        return {
            "q": self.mapping(z), "z": z, "u_slow": self.ukf.state[..., 2:],
            "contact_probs": self.model.predict_contact_logits(z).sigmoid(),
        }


@torch.no_grad()
def benchmark_latent_phs_latency(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, emg: Tensor,
    hip_obs_rad: Tensor, q_diag_hopf: Tensor, q_diag_pullback: Tensor, *, hip_obs_std_deg: float = 2.0,
    dt: float = 0.01, substeps_pullback: int = 1, n_warmup: int = 20, n_iters: int = 200,
) -> dict[str, dict[str, float]]:
    """Time causal inference on one CPU thread, including contact decoding and excluding reset."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        configurations = [("latent_ukf_hopf_phi", "hopf", q_diag_hopf, 2)]
        configurations.extend(
            (f"latent_ukf_phs_pullback_sub{n}", "phs_pullback", q_diag_pullback, n)
            for n in dict.fromkeys((2, 1, substeps_pullback))
        )
        results = {}
        for mode, dynamics, process_q, substeps in configurations:
            stream = OnlineLatentPHSUKFFilter(
                shaper, model, mapping, process_q, dynamics=dynamics, hip_obs_std_deg=hip_obs_std_deg,
                dt=dt, substeps=substeps,
            )
            results[mode] = _benchmark_streaming(stream.reset, stream.step, emg, hip_obs_rad, n_warmup, n_iters)
        return results
    finally:
        torch.set_num_threads(previous_threads)
