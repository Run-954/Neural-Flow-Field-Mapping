from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .model import CPGFlowModel
from .unified_data import UnifiedStep

CONTACT_HORIZONS = (0, 2, 5, 10)
BRAID_HORIZONS = (1, 2, 5, 10, 20)
UKF_QU_GRID = (0.002, 0.005, 0.01, 0.02)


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

    def deformation_energy(self, z: Tensor) -> Tensor:
        """Penalize the ODE velocity at the affine image of valid states."""
        return self.ode_net(z @ self.A.T + self.b).square().mean()


class ResidualReadin(nn.Module):
    """Apply a subject-specific residual to standardized EMG."""

    def __init__(self, in_channels: int = 12, hidden_width: int = 32) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_width), nn.SiLU(), nn.Linear(hidden_width, in_channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.mlp(x)


class AffineCalibrator(nn.Module):
    """Calibrate standardized hip and knee angles with six parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.eye(2))
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, y: Tensor) -> Tensor:
        return y @ self.weight.T + self.bias

    def identity_penalty(self) -> Tensor:
        eye = torch.eye(2, device=self.weight.device, dtype=self.weight.dtype)
        return (self.weight - eye).square().sum() + self.bias.square().sum()


class UnifiedHopfFlow(CPGFlowModel):
    """Shared unit-circle Hopf dynamics with subject-specific input and output calibration."""

    def __init__(
        self, subjects: tuple[str, ...] = (), *, in_channels: int = 12, ctrl_dim: int = 3,
        rnn_width: int = 64, hidden_width: int = 32, dt: float = 0.01,
        ou_tau: float = 0.15, ou_std: float = 1.0,
        contact_horizons: tuple[int, ...] = CONTACT_HORIZONS,
    ) -> None:
        # Reuse Phase 1 control, integration and OU KL without allocating its shape/readout nets.
        nn.Module.__init__(self)
        self.dt, self.ou_tau, self.ou_std = dt, ou_tau, ou_std
        self.ctrl_dim = ctrl_dim
        self.in_channels, self.hidden_width = in_channels, hidden_width
        self.contact_horizons = contact_horizons
        self.encoder = nn.GRU(in_channels, rnn_width, bidirectional=True, batch_first=True)
        self.ic_head = nn.Sequential(nn.Linear(2 * rnn_width, hidden_width), nn.Tanh(), nn.Linear(hidden_width, 2))
        self.u_mean = nn.Linear(2 * rnn_width, ctrl_dim)
        self.u_logstd = nn.Linear(2 * rnn_width, ctrl_dim)
        self.raw_omega = nn.Parameter(torch.tensor(math.log(math.expm1(2 * math.pi - 0.5))))
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(3.0 - 0.5))))
        self.ctrl_net = nn.Sequential(nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * ctrl_dim))
        self.diffeo_readout = PlanarDiffeoReadout(hidden_width)
        self.contact_head = nn.Sequential(
            nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * len(contact_horizons)),
        )
        with torch.no_grad():
            self.u_mean.weight.mul_(0.1)
        nn.init.zeros_(self.u_mean.bias)
        nn.init.constant_(self.u_logstd.bias, -1.5)
        self.adapters = nn.ModuleDict({s: ResidualReadin(in_channels, hidden_width) for s in subjects})
        self.calibrators = nn.ModuleDict({s: AffineCalibrator() for s in subjects})

    def add_subject(self, subject: str) -> None:
        """Install identity-initialized adaptation modules on the backbone device and dtype."""
        self.adapters[subject] = ResidualReadin(self.in_channels, self.hidden_width).to(self.raw_omega)
        self.calibrators[subject] = AffineCalibrator().to(self.raw_omega)

    def adapt_emg(self, emg: Tensor, subjects: list[str] | None) -> Tensor:
        """Apply each known subject's read-in to its [time, channels] EMG."""
        if not subjects:
            return emg
        return torch.stack([self.adapters[s](x) if s in self.adapters else x for x, s in zip(emg, subjects)])

    def autonomous_drift(self, z: Tensor) -> Tensor:
        """Evaluate the unit-circle Hopf field in latent units per second."""
        omega = F.softplus(self.raw_omega) + 0.5
        gamma = F.softplus(self.raw_gamma) + 0.5
        tangent = torch.stack((-z[..., 1], z[..., 0]), dim=-1)
        return omega * tangent - gamma * (z.square().sum(dim=-1, keepdim=True) - 1) * z

    def decode(self, z: Tensor, subject: str | None = None) -> Tensor:
        """Map [..., 2] latent states to standardized hip and knee angles."""
        y = self.diffeo_readout(z)
        return self.calibrators[subject](y) if subject in self.calibrators else y

    def decode_batch(self, z: Tensor, subjects: list[str] | None) -> Tensor:
        """Decode [batch, time, 2] and apply per-step subject calibrators."""
        y = self.diffeo_readout(z)
        if not subjects:
            return y
        return torch.stack([self.calibrators[s](step) if s in self.calibrators else step for step, s in zip(y, subjects)])

    def predict_contact_logits(self, z: Tensor) -> Tensor:
        """Return [..., horizons, left/right] logits in horizon order."""
        return self.contact_head(z).unflatten(-1, (len(self.contact_horizons), 2))

    def freeze_for_subject_calibration(self, subject: str) -> list[nn.Parameter]:
        """Make only the named subject's read-in and affine calibration trainable."""
        self.requires_grad_(False)
        adapter = self.adapters[subject].requires_grad_(True)
        calibrator = self.calibrators[subject].requires_grad_(True)
        return [*adapter.parameters(), *calibrator.parameters()]

    def forward(
        self, emg: Tensor, lengths: Tensor, subjects: list[str] | None = None, *, sample_u: bool = True,
    ) -> dict[str, Tensor]:
        """Infer controls and frame-two-aligned predictions from [batch, time, channels]."""
        packed = pack_padded_sequence(self.adapt_emg(emg, subjects), lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        context, _ = pad_packed_sequence(encoded, batch_first=True, total_length=emg.size(1))
        z0 = self.ic_head(context[:, 0])
        mu = self.u_mean(context[:, 1:])
        logstd = self.u_logstd(context[:, 1:]).clamp(-4.0, 1.0)
        u = mu + logstd.exp() * torch.randn_like(mu) if sample_u else mu
        mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]
        controlled, autonomous = [z0], [z0]
        for u_t in u.unbind(dim=1):
            controlled.append(self.step(controlled[-1], u_t))
            autonomous.append(self.step(autonomous[-1]))
        z_ctrl = torch.stack(controlled[1:], dim=1)
        z_auto = torch.stack(autonomous[1:], dim=1)
        return {
            "pred_ctrl": self.decode_batch(z_ctrl, subjects),
            "pred_auto": self.decode_batch(z_auto, subjects),
            "z_ctrl": z_ctrl, "z_auto": z_auto, "z0": z0,
            "u": u, "u_mean": mu, "u_logstd": logstd,
            "kl": self.ou_kl(mu, logstd, mask),
        }


def contact_prediction_loss(
    logits: Tensor, targets: Tensor, mask: Tensor, horizons: tuple[int, ...] = CONTACT_HORIZONS,
) -> Tensor:
    """Average bilateral BCE over horizons and valid future frames in each step."""
    losses = []
    for k, horizon in enumerate(horizons):
        future_mask = mask[:, horizon:]
        if future_mask.any():
            prediction = logits[:, :targets.size(1) - horizon, k][future_mask]
            losses.append(F.binary_cross_entropy_with_logits(prediction, targets[:, horizon:][future_mask]))
    return torch.stack(losses).mean()


def _valid_inputs(
    samples: list[UnifiedStep], device: torch.device, use_subjects: bool,
) -> tuple[Tensor, Tensor, list[str] | None]:
    emg = pad_sequence([sample.emg for sample in samples], batch_first=True).to(device)
    lengths = torch.tensor([len(sample.emg) for sample in samples])
    return emg, lengths, [sample.subject for sample in samples] if use_subjects else None


@torch.no_grad()
def calibrate_process_q(
    model: UnifiedHopfFlow, valid_samples: list[UnifiedStep], device: torch.device,
    *, q_u: float = 0.02, use_subjects: bool = False,
) -> Tensor:
    """Estimate validation transition variance around the mean EMG control."""
    emg, lengths, subjects = _valid_inputs(valid_samples, device, use_subjects)
    output = model(emg, lengths, subjects, sample_u=True)
    trajectory = torch.cat((output["z0"][:, None], output["z_ctrl"]), dim=1)
    mask = torch.arange(1, emg.size(1), device=device) < lengths.to(device)[:, None]
    residuals = trajectory[:, 1:][mask] - model.step(trajectory[:, :-1][mask], output["u_mean"][mask])
    variance = residuals.var(dim=0, correction=0).clamp_min(1e-4)
    return torch.cat((variance, variance.new_full((model.ctrl_dim,), q_u)))

@torch.no_grad()
def run_augmented_ukf(
    model: UnifiedHopfFlow,
    z0: Tensor,
    u_emg: Tensor,
    hip_obs_std: Tensor,
    q_diag: Tensor,
    r_var: float,
    *,
    subject: str | None = None,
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
        hip = model.decode(points[:, :2].to(z0.dtype), subject=subject)[:, 0].double()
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


@torch.no_grad()
def select_ukf_qu(
    model: UnifiedHopfFlow, valid_samples: list[UnifiedStep], angle_stats: dict,
    r_var: float, device: torch.device, *, use_subjects: bool = False,
    grid: tuple[float, ...] = UKF_QU_GRID,
) -> tuple[float, Tensor]:
    """Select control process variance by equal-step validation knee RMSE in degrees."""
    q_diag = calibrate_process_q(model, valid_samples, device, use_subjects=use_subjects)
    output = model(*_valid_inputs(valid_samples, device, use_subjects), sample_u=False)
    knee_sd = float(angle_stats["angle_sd"][1])
    scores = []
    candidates = []
    for q_u in grid:
        candidate = torch.cat((q_diag[:2], q_diag.new_full((model.ctrl_dim,), q_u)))
        errors = []
        for i, sample in enumerate(valid_samples):
            subject = sample.subject if use_subjects else None
            angles = sample.angle_std.to(device)
            z, _ = run_augmented_ukf(
                model, output["z0"][i], output["u_mean"][i, :len(angles)], angles[:, 0],
                candidate, r_var, subject=subject,
            )
            knee_error = (model.decode(z, subject)[:, 1] - angles[:, 1]) * knee_sd
            errors.append(knee_error.square().mean().sqrt().item())
        scores.append(np.mean(errors))
        candidates.append(candidate)
    best = int(np.argmin(scores))
    return grid[best], candidates[best]


def gamma_nll(target: Tensor, drive: Tensor, raw_shape: Tensor) -> Tensor:
    """Return elementwise Gamma NLL with a learned shape per EMG channel."""
    mean = F.softplus(drive) + 1e-6
    shape = F.softplus(raw_shape) + 1e-6
    rate = shape / mean
    return torch.lgamma(shape) - shape * rate.log() - (shape - 1.0) * target.clamp_min(1e-6).log() + rate * target


class GammaBRAIDBranch(nn.Module):
    """Two causal latent predictors with nonlinear autonomous rollouts at 100 Hz."""

    def __init__(
        self, emg_dim: int = 12, beh_dim: int = 2, n1: int = 3, n2: int = 6,
        hidden_width: int = 32, dt: float = 0.01,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.enc1 = nn.GRUCell(emg_dim, n1)
        self.x1_0 = nn.Parameter(torch.zeros(n1))
        self.fw1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.SiLU(), nn.Linear(hidden_width, n1))
        self.cz1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.Tanh(), nn.Linear(hidden_width, beh_dim))
        self.cy1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.SiLU(), nn.Linear(hidden_width, emg_dim))
        self.raw_shape = nn.Parameter(torch.full((emg_dim,), math.log(math.expm1(2.0))))

        self.enc2 = nn.GRUCell(emg_dim + n1, n2)
        self.x2_0 = nn.Parameter(torch.zeros(n2))
        self.fw2 = nn.Sequential(nn.Linear(n2 + n1, hidden_width), nn.SiLU(), nn.Linear(hidden_width, n2))
        self.cy2 = nn.Sequential(nn.Linear(n2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, emg_dim))
        self.cz2_res = nn.Sequential(nn.Linear(n2, hidden_width), nn.Tanh(), nn.Linear(hidden_width, beh_dim))
        for head in (self.cy2, self.cz2_res):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def rollout_stage1(self, emg_in: Tensor) -> tuple[Tensor, dict[int, Tensor]]:
        """Return prior states at t and forecasts at t+h for [batch, time, channels] EMG."""
        state = self.x1_0.expand(emg_in.size(0), -1)
        states = [state]
        for emg_t in emg_in.unbind(dim=1):
            state = self.enc1(emg_t, state)
            states.append(state)
        x1_prev = torch.stack(states[:-1], dim=1)
        state = torch.stack(states[1:], dim=1)
        future = {1: state}
        for h in range(2, max(BRAID_HORIZONS) + 1):
            state = state + self.dt * self.fw1(state)
            if h in BRAID_HORIZONS:
                future[h] = state
        return x1_prev, future

    def rollout_stage2(self, emg_in: Tensor, x1_prev: Tensor, x1_future: dict[int, Tensor]) -> dict[int, Tensor]:
        """Forecast residual states from EMG and Stage 1 states sharing the same source frame."""
        state = self.x2_0.expand(emg_in.size(0), -1)
        states = []
        for inputs in torch.cat((emg_in, x1_prev), dim=-1).unbind(dim=1):
            state = self.enc2(inputs, state)
            states.append(state)
        state = torch.stack(states, dim=1)
        x1 = x1_future[1]
        future = {1: state}
        for h in range(2, max(BRAID_HORIZONS) + 1):
            # Both states in the Euler update are at forecast frame t+h-1.
            state = state + self.dt * self.fw2(torch.cat((state, x1), dim=-1))
            if h in BRAID_HORIZONS:
                future[h] = state
                x1 = x1_future[h]
            else:
                x1 = x1 + self.dt * self.fw1(x1)
        return future

    def predict_emg(self, x1: Tensor, x2: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return the EMG drive and nonnegative mean on the target scale."""
        drive = self.cy1(x1)
        if x2 is not None:
            drive = drive + self.cy2(x2)
        return drive, F.softplus(drive) + 1e-6
