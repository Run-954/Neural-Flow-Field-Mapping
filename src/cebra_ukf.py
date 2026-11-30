from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data import StepSample
from src.model import CPGFlowModel


class ResidualReadin(nn.Module):
    """Calibrate the EMG channels with an initially identity mapping."""

    def __init__(self, in_channels: int = 12, hidden_width: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_width), nn.SiLU(), nn.Linear(hidden_width, in_channels)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, emg: Tensor) -> Tensor:
        return emg + self.mlp(emg)


class MultiSubjectCPGFlow(nn.Module):
    """Share the gait flow and readout across subject-specific EMG adapters."""

    def __init__(self, subjects: list[str], readin_hidden: int = 32) -> None:
        super().__init__()
        self.model = CPGFlowModel()
        self.adapters = nn.ModuleDict({s: ResidualReadin(12, readin_hidden) for s in subjects})

    def adapt_emg(self, emg: Tensor, subjects: list[str]) -> Tensor:
        """Adapt [batch, time, channels] EMG using one subject ID per sequence."""
        return torch.stack([
            self.adapters[subject](sequence) if subject in self.adapters else sequence
            for sequence, subject in zip(emg, subjects)
        ])

    def forward(
        self, emg: Tensor, lengths: Tensor, subjects: list[str], *, sample_u: bool = True
    ) -> dict[str, Tensor]:
        return self.model(self.adapt_emg(emg, subjects), lengths, sample_u=sample_u)


def phase_contrastive_loss(
    z: Tensor, phase: Tensor, mask: Tensor, *, temperature: float = 0.5,
    pos_thresh: float = 0.04, neg_thresh: float = 0.15, max_points: int = 512,
) -> Tensor:
    """Align [batch, time, 2] latent directions by their circular phase."""
    z_flat, p_flat = z[mask], phase[mask]
    if len(p_flat) > max_points:
        indices = torch.linspace(0, len(p_flat) - 1, max_points, device=z.device).round().long()
        z_flat, p_flat = z_flat[indices], p_flat[indices]

    v = F.normalize(z_flat, dim=-1)
    sim = (v @ v.T) / temperature
    diff = (p_flat[:, None] - p_flat[None, :]).abs()
    circ = torch.minimum(diff, 1.0 - diff)
    eye = torch.eye(len(p_flat), dtype=torch.bool, device=z.device)
    pos_mask = (circ <= pos_thresh) & ~eye
    neg_mask = circ >= neg_thresh
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    sim, pos_mask, neg_mask = sim[valid], pos_mask[valid], neg_mask[valid]
    neg_logsumexp = sim.masked_fill(~neg_mask, -torch.inf).logsumexp(dim=1, keepdim=True)
    losses = F.softplus(neg_logsumexp - sim).masked_fill(~pos_mask, 0)
    return (losses.sum(dim=1) / pos_mask.sum(dim=1)).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def run_augmented_ukf(
    model: CPGFlowModel,
    z0: Tensor,
    u_emg: Tensor,
    hip_obs_std: Tensor,
    hip_vel_obs_std: Tensor | None,
    q_diag: Tensor,
    r_diag: Tensor,
    *,
    slow_tau: float = 0.30,
    alpha: float = 0.3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Filter [time, 2] states and [time, ctrl_dim] biases after the initial frame.

    Hip observations use training-standardized angles and their derivatives per second.
    """
    state = torch.cat((z0, torch.zeros_like(u_emg[0]))).double()
    q, r = torch.diag(q_diag.double()), torch.diag(r_diag.double())
    covariance = q
    n = state.numel()
    scale = alpha**2 * (n + kappa)
    mean_weights = state.new_full((2 * n + 1,), 0.5 / scale)
    mean_weights[0] = 1 - n / scale
    cov_weights = mean_weights.clone()
    cov_weights[0] += 1 - alpha**2 + beta
    jitter = 1e-6 * torch.eye(n, dtype=state.dtype, device=state.device)
    decay = math.exp(-model.dt / slow_tau)
    observations = (hip_obs_std[:, None] if hip_vel_obs_std is None
                    else torch.stack((hip_obs_std, hip_vel_obs_std), dim=-1))
    states = []
    for control, observation in zip(u_emg, observations):
        offsets = torch.linalg.cholesky(scale * (covariance + jitter)).T
        sigma = torch.cat((state[None], state + offsets, state - offsets))
        slow = sigma[:, 2:]
        z_next = model.step(sigma[:, :2].to(z0), (control + slow).to(u_emg))
        slow_next = decay * slow
        predicted = torch.cat((z_next, slow_next), dim=-1)
        state_mean = mean_weights @ predicted
        state_delta = predicted - state_mean
        predicted_covariance = (state_delta.T * cov_weights) @ state_delta + q

        hip = model.readout(z_next)[:, 0]
        y = hip[:, None]
        if observations.shape[1] == 2:
            z_after = model.step(z_next, (control + slow_next).to(u_emg))
            velocity = (model.readout(z_after)[:, 0] - hip) / model.dt
            y = torch.stack((hip, velocity), dim=-1)
        y = y.double()
        obs_mean = mean_weights @ y
        obs_delta = y - obs_mean
        innovation_covariance = (obs_delta.T * cov_weights) @ obs_delta + r
        cross_covariance = (state_delta.T * cov_weights) @ obs_delta
        gain = torch.linalg.solve(innovation_covariance, cross_covariance.T).T
        state = state_mean + gain @ (observation - obs_mean)
        covariance = predicted_covariance - gain @ innovation_covariance @ gain.T
        covariance = 0.5 * (covariance + covariance.T)
        states.append(state)

    filtered = torch.stack(states).to(z0)
    return filtered[:, :2], filtered[:, 2:]


@torch.no_grad()
def calibrate_process_q(
    model: MultiSubjectCPGFlow, valid_samples: list[StepSample], subjects: list[str]
) -> Tensor:
    """Fit diagonal process variance from within-step validation transitions."""
    residuals = []
    for sample, subject in zip(valid_samples, subjects):
        # Compare posterior transitions with the mean-control dynamics used by the filter.
        out = model(sample.emg[None], torch.tensor([len(sample.emg)]), [subject], sample_u=True)
        trajectory = torch.cat((out["z0"], out["z_ctrl"][0]))
        predicted = model.model.step(trajectory[:-1], out["u_mean"][0])
        residuals.append(trajectory[1:] - predicted)
    latent_var = torch.cat(residuals).var(dim=0, unbiased=False).clamp_min(1e-4)
    return torch.cat((latent_var, latent_var.new_full((model.model.u_mean.out_features,), 0.02)))
