"""Causal Hopf variants and a dimension-independent latent Hip-UKF."""
from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import CPGFlowModel
from .unified_model import CONTACT_HORIZONS, UKF_QU_GRID, PlanarDiffeoReadout, UnifiedHopfFlow

VARIANTS = ("base_2d", "a1_immersion3d", "a2_cylindrical3d", "a3_contact_gate")


class Immersion3DReadout(PlanarDiffeoReadout):
    """Lift planar latent coordinates into a 3D flow before projection."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.A = nn.Parameter(torch.eye(3, 2))
        self.b = nn.Parameter(torch.zeros(3))
        self.ode_steps = 4
        self.ode_net = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3),
        )
        nn.init.zeros_(self.ode_net[-1].weight)
        nn.init.zeros_(self.ode_net[-1].bias)

    def inverse(self, y: Tensor) -> Tensor:
        """Recover planar coordinates from the full 3D point on the lifted plane."""
        w = self._integrate(y, -1 / self.ode_steps)
        return (w - self.b) @ torch.linalg.pinv(self.A).T


class Diffeo3DReadout(nn.Module):
    """Invertible affine map followed by four contractive-residual RK4 steps."""

    def __init__(self) -> None:
        super().__init__()
        self.affine_log = nn.Parameter(torch.zeros(3, 3))
        self.b = nn.Parameter(torch.zeros(3))
        self.ode_steps = 4
        self.ode_net = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 3),
        )
        nn.init.zeros_(self.ode_net[-1].weight)
        nn.init.zeros_(self.ode_net[-1].bias)

    @property
    def A(self) -> Tensor:
        """Matrix exponential preserves a nonsingular, identity-initialized affine map."""
        return torch.linalg.matrix_exp(self.affine_log)

    def _velocity_scale(self) -> Tensor:
        # Frobenius norms bound the spectral norms, so the scaled field is 1-Lipschitz.
        layers = (self.ode_net[0], self.ode_net[2], self.ode_net[4])
        bound = torch.stack([layer.weight.norm() for layer in layers]).prod()
        return bound.clamp_min(1).reciprocal()

    def _increment(self, w: Tensor, step: float, scale: Tensor) -> Tensor:
        h = step * scale
        k1 = self.ode_net(w)
        k2 = self.ode_net(w + h / 2 * k1)
        k3 = self.ode_net(w + h / 2 * k2)
        k4 = self.ode_net(w + h * k3)
        return h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def forward(self, z: Tensor) -> Tensor:
        w = z @ self.A.T + self.b
        scale = self._velocity_scale()
        for _ in range(self.ode_steps):
            w = w + self._increment(w, 1 / self.ode_steps, scale)
        return w

    def inverse(self, y: Tensor) -> Tensor:
        """Seed each inverse step with backward RK4 and refine the discrete inverse."""
        step, scale = 1 / self.ode_steps, self._velocity_scale()
        w = y
        for _ in range(self.ode_steps):
            previous = w + self._increment(w, -step, scale)
            # The RK4 increment has Lipschitz bound exp(1/4)-1 < 1.
            # Backward RK4 alone is not the algebraic inverse of forward RK4.
            for _ in range(16):
                previous = w - self._increment(previous, step, scale)
            w = previous
        return torch.linalg.solve(self.A, (w - self.b).unsqueeze(-1)).squeeze(-1)

    def roundtrip_error(self, z: Tensor) -> Tensor:
        """Mean Euclidean latent reconstruction error."""
        return (self.inverse(self(z)) - z).norm(dim=-1).mean()

    def deformation_energy(self, z: Tensor) -> Tensor:
        return (self._velocity_scale() * self.ode_net(z @ self.A.T + self.b)).square().mean()


class ContactGatedReadout(PlanarDiffeoReadout):
    """Add a contact-conditioned displacement to a planar flow output."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 2), nn.Sigmoid())
        self.delta_net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 2))
        nn.init.zeros_(self.delta_net[-1].weight)
        nn.init.zeros_(self.delta_net[-1].bias)

    def forward(self, z: Tensor, contact: Tensor) -> Tensor:
        return super().forward(z) + self.gate(contact) * self.delta_net(torch.cat((z, contact), dim=-1))

    @torch.no_grad()
    def roundtrip_error(self, z: Tensor) -> Tensor:
        """Check the planar component before the contact-dependent correction."""
        return (self.inverse(super().forward(z)) - z).norm(dim=-1).mean()


class CausalTopologyHopfFlow(CPGFlowModel):
    """Encode [batch, time, 12] and roll out states aligned to frames 1 onward."""

    def __init__(self, variant: str) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown topology variant {variant!r}, expected one of {VARIANTS}")
        nn.Module.__init__(self)
        self.variant = variant
        self.latent_dim = 3 if variant == "a2_cylindrical3d" else 2
        self.ctrl_dim = 3
        self.dt, self.ou_tau, self.ou_std = 0.01, 0.15, 1.0
        self.contact_horizons = CONTACT_HORIZONS
        self.encoder = nn.GRU(12, 128, batch_first=True)
        self.u_mean = nn.Linear(128, 3)
        self.u_logstd = nn.Linear(128, 3)
        with torch.no_grad():
            self.u_mean.weight.mul_(0.1)
        nn.init.zeros_(self.u_mean.bias)
        nn.init.constant_(self.u_logstd.bias, -1.5)
        self.ic_head = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, self.latent_dim))
        self.raw_omega = nn.Parameter(torch.tensor(math.log(math.expm1(2 * math.pi - 0.5))))
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(2.5))))
        self.ctrl_net = nn.Sequential(
            nn.Linear(self.latent_dim, 32), nn.SiLU(), nn.Linear(32, self.latent_dim * self.ctrl_dim),
        )
        self.contact_head = nn.Sequential(nn.Linear(self.latent_dim, 32), nn.SiLU(), nn.Linear(32, 8))
        self.diffeo_readout = {
            "base_2d": PlanarDiffeoReadout, "a1_immersion3d": Immersion3DReadout,
            "a2_cylindrical3d": Diffeo3DReadout, "a3_contact_gate": ContactGatedReadout,
        }[variant]()
        if self.latent_dim == 3:
            self.raw_gamma3 = nn.Parameter(self.raw_gamma.detach().clone())

    def autonomous_drift(self, z: Tensor) -> Tensor:
        planar = UnifiedHopfFlow.autonomous_drift(self, z[..., :2])
        if self.latent_dim == 2:
            return planar
        vertical = -(F.softplus(self.raw_gamma3) + 0.5) * z[..., 2:]
        return torch.cat((planar, vertical), dim=-1)

    def control_drift(self, z: Tensor, u: Tensor) -> Tensor:
        if self.latent_dim == 2:
            return super().control_drift(z, u)
        xy = z[..., :2]
        radial = xy / xy.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        tangent = torch.stack((-radial[..., 1], radial[..., 0]), dim=-1)
        coefficients = self.ctrl_net(z).unflatten(-1, (3, self.ctrl_dim))
        tangential, outward, vertical = (coefficients * u.unsqueeze(-2)).sum(-1).split(1, dim=-1)
        return torch.cat((tangential * tangent + outward * radial, vertical), dim=-1)

    def predict_contact_logits(self, z: Tensor) -> Tensor:
        return self.contact_head(z).unflatten(-1, (len(self.contact_horizons), 2))

    def readout(self, z: Tensor, contact_override: Tensor | None = None) -> Tensor:
        """Return angles and, for A1/A2, the third coordinate supervised by hip velocity."""
        if self.variant == "a3_contact_gate":
            contact = self.predict_contact_logits(z)[..., 0, :].sigmoid()
            return self.diffeo_readout(z, contact if contact_override is None else contact_override)
        if contact_override is not None:
            raise ValueError("Contact override requires the a3_contact_gate variant")
        return self.diffeo_readout(z)

    def decode(self, z: Tensor, contact_override: Tensor | None = None) -> Tensor:
        """Project to standardized hip and knee angles."""
        return self.readout(z, contact_override)[..., :2]

    def forward(self, emg: Tensor, lengths: Tensor, *, sample_u: bool = True) -> dict[str, Tensor]:
        """Initialize from frame 0 and consume only EMG through each output frame."""
        context, _ = self.encoder(emg)
        z0 = self.ic_head(context[:, 0])
        mu = self.u_mean(context[:, 1:])
        logstd = self.u_logstd(context[:, 1:]).clamp(-4.0, 1.0)
        u = mu + logstd.exp() * torch.randn_like(mu) if sample_u else mu
        mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]
        controlled, autonomous = z0, z0
        controlled_states, autonomous_states = [], []
        for control, active in zip(u.unbind(1), mask.unbind(1)):
            active = active[:, None]
            controlled = torch.where(active, self.step(controlled, control), controlled)
            autonomous = torch.where(active, self.step(autonomous), autonomous)
            controlled_states.append(controlled)
            autonomous_states.append(autonomous)
        z_ctrl, z_auto = torch.stack(controlled_states, dim=1), torch.stack(autonomous_states, dim=1)
        return {
            "z0": z0, "z_ctrl": z_ctrl, "z_auto": z_auto, "u": u, "u_mean": mu,
            "read_ctrl": self.readout(z_ctrl), "pred_auto": self.decode(z_auto),
            "kl": self.ou_kl(mu, logstd, mask),
        }


@torch.no_grad()
def run_topology_ukf(
    model: CausalTopologyHopfFlow, z0: Tensor, u_emg: Tensor, hip_obs_std: Tensor,
    q_diag: Tensor, r_var: float, *, contact_override: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return float64 latent and slow-control paths for batched or single steps.

    Inputs use [batch, time, ...] or [time, ...]; contact overrides follow the
    same frame alignment as hip observations and enter both the UKF measurement
    model and, separately via decode, the final readout.
    """
    if r_var <= 0 or q_diag.shape != (model.latent_dim + model.ctrl_dim,):
        raise ValueError("UKF requires positive hip observation variance and one Q diagonal per state")
    if u_emg.shape[:-1] != hip_obs_std.shape or u_emg.shape[:-2] != z0.shape[:-1]:
        raise ValueError("UKF expects z0, controls and hip observations with matching batch and time axes")
    if next(model.parameters()).dtype != torch.float64:
        model = deepcopy(model).double()
    d = model.latent_dim
    z0, u_emg, hip_obs_std = z0.double(), u_emg.double(), hip_obs_std.double()
    q_diag = q_diag.to(z0)
    if contact_override is not None:
        contact_override = contact_override.to(z0)
    n = len(q_diag)
    state = torch.cat((z0, z0.new_zeros((*z0.shape[:-1], model.ctrl_dim))), dim=-1)
    process_cov = torch.diag(q_diag)
    covariance = process_cov.expand(*z0.shape[:-1], n, n)
    jitter = 1e-6 * torch.eye(n, dtype=z0.dtype, device=z0.device)
    # alpha=1, beta=2, kappa=0 gives a nonnegative covariance quadrature.
    mean_weights = z0.new_full((2 * n + 1,), 0.5 / n)
    mean_weights[0] = 0
    cov_weights = mean_weights.clone()
    cov_weights[0] = 2
    decay = math.exp(-model.dt / 0.30)

    def sigma_points(center: Tensor, cov: Tensor) -> Tensor:
        offsets = torch.linalg.cholesky(n * cov).mT
        center = center.unsqueeze(-2)
        return torch.cat((center, center + offsets, center - offsets), dim=-2)

    filtered = []
    for t, (control, observation) in enumerate(zip(u_emg.unbind(-2), hip_obs_std.unbind(-1))):
        points = sigma_points(state, covariance + jitter)
        slow = points[..., d:]
        z_next = model.step(points[..., :d], control.unsqueeze(-2) + slow)
        propagated = torch.cat((z_next, decay * slow), dim=-1)
        state_pred = mean_weights @ propagated
        residual = propagated - state_pred.unsqueeze(-2)
        cov_pred = residual.mT @ (cov_weights[:, None] * residual) + process_cov + jitter

        points = sigma_points(state_pred, cov_pred)
        override = None
        if contact_override is not None:
            override = contact_override[..., t, :].unsqueeze(-2).expand(*points.shape[:-1], 2)
        hip = model.decode(points[..., :d], override)[..., 0]
        hip_pred = hip @ mean_weights
        hip_residual = hip - hip_pred.unsqueeze(-1)
        weighted_hip = cov_weights * hip_residual
        innovation_var = (weighted_hip * hip_residual).sum(-1) + r_var
        cross_cov = ((points - state_pred.unsqueeze(-2)) * weighted_hip.unsqueeze(-1)).sum(-2)
        gain = cross_cov / innovation_var.unsqueeze(-1)
        state = state_pred + gain * (observation - hip_pred).unsqueeze(-1)
        covariance = cov_pred - cross_cov.unsqueeze(-1) * gain.unsqueeze(-2)
        covariance = (covariance + covariance.mT) / 2
        filtered.append(state)

    states = torch.stack(filtered, dim=-2)
    return states[..., :d], states[..., d:]


@torch.no_grad()
def select_topology_ukf_qu(
    model: CausalTopologyHopfFlow, z0: Tensor, controls: Tensor, angles_std: Tensor,
    q_z: Tensor, mask: Tensor, *, knee_sd_deg: float, r_var: float,
    grid: tuple[float, ...] = UKF_QU_GRID,
) -> tuple[float, Tensor, dict[float, float]]:
    """Choose q_u by equal-step Valid knee RMSE using the deployment readout."""
    if next(model.parameters()).dtype != torch.float64:
        model = deepcopy(model).double()
    candidates = {qu: torch.cat((q_z.double(), q_z.new_full((model.ctrl_dim,), qu).double())) for qu in grid}
    scores = {}
    for qu, q_diag in candidates.items():
        z, _ = run_topology_ukf(model, z0, controls, angles_std[..., 0], q_diag, r_var)
        knee_error = (model.decode(z)[..., 1] - angles_std[..., 1]) * knee_sd_deg
        mse = knee_error.square().masked_fill(~mask, 0).sum(-1) / mask.sum(-1)
        scores[qu] = mse.sqrt().mean().item()
    best = min(scores, key=scores.__getitem__)
    return best, candidates[best], scores
