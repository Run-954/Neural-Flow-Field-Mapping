from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .data import StepSample
from .model import CPGFlowModel

CONTACT_HORIZONS = (0, 2, 5, 10)


class PlanarDiffeoReadout(nn.Module):
    """Map planar states to standardized angles with an affine map and an ODE flow."""

    def __init__(self, hidden_width: int = 32, ode_steps: int = 4) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.eye(2))
        self.b = nn.Parameter(torch.zeros(2))
        self.ode_steps = ode_steps
        self.ode_net = nn.Sequential(
            nn.Linear(2, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, 2),
        )
        nn.init.zeros_(self.ode_net[-1].weight)
        nn.init.zeros_(self.ode_net[-1].bias)

    def _integrate(self, points: Tensor, step: float) -> Tensor:
        """Integrate points shaped [..., 2] with fixed-step RK4."""
        for _ in range(self.ode_steps):
            k1 = self.ode_net(points)
            k2 = self.ode_net(points + (step / 2) * k1)
            k3 = self.ode_net(points + (step / 2) * k2)
            k4 = self.ode_net(points + step * k3)
            points = points + (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return points

    def forward(self, z: Tensor) -> Tensor:
        return self._integrate(z @ self.A.T + self.b, 1.0 / self.ode_steps)

    def inverse(self, y: Tensor) -> Tensor:
        """Integrate the flow backward and solve for the original affine coordinates."""
        w = self._integrate(y, -1.0 / self.ode_steps)
        return torch.linalg.solve(self.A, (w - self.b).unsqueeze(-1)).squeeze(-1)

    def roundtrip_error(self, z: Tensor) -> Tensor:
        """Return the mean Euclidean reconstruction error in latent units."""
        return (self.inverse(self(z)) - z).norm(dim=-1).mean()


class CanonicalCPGFlow(CPGFlowModel):
    """Gait flow with a variant-specific readout and multi-horizon foot contact head."""

    def __init__(
        self,
        variant: str = "3A",
        contact_horizons: tuple[int, ...] = CONTACT_HORIZONS,
        *,
        in_channels: int = 12,
        ctrl_dim: int = 3,
        rnn_width: int = 64,
        hidden_width: int = 32,
        dt: float = 0.01,
        ou_tau: float = 0.15,
        ou_std: float = 1.0,
    ) -> None:
        if variant not in ("v011", "3A", "3B"):
            raise ValueError(f"Unknown gait flow variant {variant!r}; expected v011, 3A, or 3B")
        super().__init__(in_channels, ctrl_dim, rnn_width, hidden_width, dt, ou_tau, ou_std)
        self.variant = variant
        self.use_shape_net = variant != "3B"
        self.contact_horizons = contact_horizons
        if variant == "3B":
            self.diffeo_readout = PlanarDiffeoReadout(hidden_width)
        self.contact_head = nn.Sequential(
            nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * len(contact_horizons))
        )

    def autonomous_drift(self, z: Tensor) -> Tensor:
        if self.use_shape_net:
            return super().autonomous_drift(z)
        omega = F.softplus(self.raw_omega) + 0.5
        gamma = F.softplus(self.raw_gamma) + 0.5
        tangent = torch.stack((-z[..., 1], z[..., 0]), dim=-1)
        radius_sq = z.square().sum(dim=-1, keepdim=True)
        return omega * tangent - gamma * (radius_sq - 1) * z

    def decode(self, z: Tensor) -> Tensor:
        if self.variant == "3A":
            return self.readout_linear(z)
        if self.variant == "3B":
            return self.diffeo_readout(z)
        return super().decode(z)

    def predict_contact_logits(self, z: Tensor) -> Tensor:
        """Return logits [..., horizons, left/right] for each latent state."""
        return self.contact_head(z).unflatten(-1, (len(self.contact_horizons), 2))

    def canonical_transform_3a(self, z_train: Tensor) -> tuple[Tensor, Tensor]:
        """Fit the FINDR row-vector transform and latent mean from training states [N, 2]."""
        _, singular_values, vh = torch.linalg.svd(self.readout_linear.weight.detach())
        iso = vh.T * singular_values[None, :]
        z_mean = z_train.mean(dim=0)
        centered_iso = (z_train - z_mean) @ iso
        covariance = centered_iso.T @ centered_iso / (len(z_train) - 1)
        _, eigenvectors = torch.linalg.eigh(covariance)
        eigenvectors = eigenvectors.flip(dims=(1,))
        eigenvectors[:, 1] *= torch.linalg.det(eigenvectors).sign()
        return iso @ eigenvectors, z_mean


def contact_prediction_loss(
    logits: Tensor, targets: Tensor, mask: Tensor, horizons: tuple[int, ...] = CONTACT_HORIZONS
) -> Tensor:
    """Average BCE across horizons using valid future frames in each padded step."""
    losses = []
    for k, horizon in enumerate(horizons):
        future_mask = mask[:, horizon:]
        aligned_logits = logits[:, :logits.size(1) - horizon, k]
        losses.append(F.binary_cross_entropy_with_logits(
            aligned_logits[future_mask], targets[:, horizon:][future_mask]
        ))
    return torch.stack(losses).mean()


@torch.no_grad()
def calibrate_process_q(
    model: CanonicalCPGFlow, valid_samples: list[StepSample], device: torch.device
) -> Tensor:
    """Estimate latent transition variance from sampled controls on validation steps."""
    emg = pad_sequence([sample.emg for sample in valid_samples], batch_first=True).to(device)
    lengths = torch.tensor([len(sample.emg) for sample in valid_samples])
    output = model(emg, lengths, sample_u=True)
    trajectory = torch.cat((output["z0"][:, None], output["z_ctrl"]), dim=1)
    u_mean = output["u_mean"]
    mask = torch.arange(1, emg.size(1), device=device) < lengths.to(device)[:, None]
    residuals = trajectory[:, 1:][mask] - model.step(trajectory[:, :-1][mask], u_mean[mask])
    latent_variance = residuals.var(dim=0).clamp_min(1e-4)
    return torch.cat((latent_variance, latent_variance.new_full((u_mean.size(-1),), 0.02)))


@torch.no_grad()
def run_augmented_ukf(
    model: CanonicalCPGFlow,
    z0: Tensor,
    u_emg: Tensor,
    hip_obs_std: Tensor,
    q_diag: Tensor,
    r_var: float,
    *,
    slow_tau: float = 0.30,
    alpha: float = 0.3,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Filter one step from z0 using [T, controls] EMG and T standardized hip observations."""
    z = z0.double()
    q_diag = q_diag.double()
    n = q_diag.numel()
    spread = alpha**2 * (n + kappa)
    mean_weights = q_diag.new_full((2 * n + 1,), 0.5 / spread)
    mean_weights[0] = 1 - n / spread
    cov_weights = mean_weights.clone()
    cov_weights[0] += 1 - alpha**2 + beta
    state = torch.cat((z, z.new_zeros(n - 2)))
    process_cov = torch.diag(q_diag)
    covariance = process_cov.clone()
    jitter = 1e-6 * torch.eye(n, dtype=covariance.dtype, device=covariance.device)
    decay = math.exp(-model.dt / slow_tau)

    def sigma_points(center: Tensor, cov: Tensor) -> Tensor:
        offsets = torch.linalg.cholesky(spread * cov + jitter).T
        return torch.cat((center[None], center + offsets, center - offsets))

    filtered = []
    for control, observation in zip(u_emg, hip_obs_std.reshape(-1)):
        points = sigma_points(state, covariance)
        slow = points[:, 2:]
        latent_next = model.step(points[:, :2].to(z0.dtype), (control + slow).to(z0.dtype))
        propagated = torch.cat((latent_next.double(), decay * slow), dim=-1)
        state_pred = mean_weights @ propagated
        residual = propagated - state_pred
        cov_pred = residual.T @ (cov_weights[:, None] * residual) + process_cov

        # Resample the predicted distribution so the hip update includes process noise.
        points = sigma_points(state_pred, cov_pred)
        hip = model.decode(points[:, :2].to(z0.dtype))[:, 0].double()
        hip_pred = mean_weights @ hip
        hip_residual = hip - hip_pred
        weighted_hip = cov_weights * hip_residual
        innovation_var = weighted_hip @ hip_residual + r_var
        cross_cov = (points - state_pred).T @ weighted_hip
        gain = cross_cov / innovation_var
        state = state_pred + gain * (observation - hip_pred)
        covariance = cov_pred - torch.outer(cross_cov, gain)
        covariance = (covariance + covariance.T) / 2
        filtered.append(state)

    states = torch.stack(filtered).to(z0.dtype)
    return states[:, :2], states[:, 2:]
