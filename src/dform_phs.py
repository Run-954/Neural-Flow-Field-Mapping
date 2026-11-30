"""Anchored time-warped DFORM between frozen FINDR and hip/knee PHS fields."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import jvp
from torch.nn import functional as F

PHS_SOURCE = Path("D:/Projects/limit_cycle_1p6kmh_cycle047/limit_cycle_1p6kmh_cycle047/src/lc_model.py")
FINDR_ROOT = Path("D:/Projects/cebra-lfads-gait120-v087-v088")
Field = Callable[[Tensor], Tensor]


def load_phs_field(phs_dir: Path) -> tuple[nn.Module, Tensor]:
    """Load the frozen CycleShaper and its native-sign hip/knee center in radians."""
    spec = importlib.util.spec_from_file_location("phase4_lc_model", PHS_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((phs_dir / "train_config.json").read_text(encoding="utf-8"))
    params, model = config["params"], config["model"]
    shaper = module.CycleShaper(
        params["A"], params["B"], model["gamma"], params["R_V"], params["theta"],
        model["tau"], model["k_tau"], model["k_mag1"], model["k_mag2"], model["k_mag3"],
    )
    shaper.set_alpha(model["alpha"])
    shaper.load_state_dict(torch.load(phs_dir / "best_weights.pth", map_location="cpu", weights_only=True))
    return shaper.eval().requires_grad_(False), torch.tensor([params["x_c"], params["y_c"]])


def phs_velocity(shaper: nn.Module, q_centered_rad: Tensor) -> Tensor:
    """Evaluate the PHS field in rad/s on [points, 2] positions with gradients to q."""
    q = q_centered_rad
    phs = shaper.phs
    _, radius_sq = phs.compute_hamiltonian(q)
    grad_h = phs.compute_gradient_H(q)
    damping = phs.compute_damping_R(radius_sq)
    _, shaping, torque = shaper.energy_net(q, q.new_tensor(shaper.alpha), q)
    flow = phs.J - damping - shaper.k_mag1 * shaping
    return (flow @ grad_h.unsqueeze(-1)).squeeze(-1) + shaper.k_mag3 * torque


@dataclass
class FindrStep:
    """One Step on native scored frames, with autonomous states and linear readout."""

    name: str
    latent: Tensor
    baseline_deg: np.ndarray
    truth_deg: np.ndarray
    native_frames: np.ndarray


@dataclass
class FrozenFindr:
    model: nn.Module
    config: dict
    audit: dict

    def prior_velocity(self, z: Tensor) -> Tensor:
        """Return autonomous drift in latent units per second."""
        return self.model.prior_drift(z) / self.model.tau

    @torch.no_grad()
    def trajectories(self) -> dict[str, list[FindrStep]]:
        """Reproduce v0.9.6 full-Step EMG initialization and score frames two onward."""
        from scripts_EMG.run_gait120_v090_scene_autonomous import generate, prepare_trials

        audit = self.audit
        bank, _ = prepare_trials(self.config, audit["trial_groups"], source_statistics=audit)
        steps = {}
        for split, rows in bank.items():
            steps[split] = []
            for name, observed, _, truth in rows:
                angles, _, latent = generate(
                    self.model, observed[None], len(truth),
                    initial_points=self.config["initial_state_frame"],
                )
                baseline = angles[0].numpy() * audit["suffix_angle_sd_deg"] + audit["suffix_angle_mean_deg"]
                start, end = audit["steps"][name]["scored_frame_bounds"]
                steps[split].append(FindrStep(name, latent[0, 1:], baseline, truth, np.arange(start, end + 1)))
        return steps


def load_frozen_findr(findr_dir: Path) -> FrozenFindr:
    """Load the v0.9.6 model with its checkpoint-native 2D linear angle readout."""
    sys.path.append(str(FINDR_ROOT))
    from lfads_torch.gait120_findr import AutonomousFINDR

    resolved = json.loads((findr_dir / "resolved_config.json").read_text(encoding="utf-8"))
    cfg, audit = resolved["config"], resolved["audit"]
    model = AutonomousFINDR(len(audit["channel_order"]), **{key: cfg[key] for key in (
        "state_dim", "rnn_width", "drift_width", "dt_seconds", "tau_seconds",
    )})
    model.loading = nn.Linear(cfg["state_dim"], 2)
    checkpoint = torch.load(findr_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return FrozenFindr(model.eval().requires_grad_(False), cfg, audit)


class AnchoredDFORM(nn.Module):
    """Planar affine anchor followed by a stationary RK4 deformation."""

    def __init__(self, hidden_width: int = 32, ode_steps: int = 4):
        super().__init__()
        self.A = nn.Parameter(torch.eye(2))
        self.b = nn.Parameter(torch.zeros(2))
        self.ode_steps = ode_steps
        self.ode_net = nn.Sequential(
            nn.Linear(2, hidden_width), nn.Tanh(),
            nn.Linear(hidden_width, hidden_width), nn.Tanh(), nn.Linear(hidden_width, 2),
        )
        self.speed_net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.ode_net[-1].weight)
        nn.init.zeros_(self.ode_net[-1].bias)
        nn.init.zeros_(self.speed_net[-1].weight)
        nn.init.constant_(self.speed_net[-1].bias, math.log(math.expm1(0.9)))

    @torch.no_grad()
    def init_from_pairs(self, z_train: Tensor, q_train: Tensor) -> None:
        """Fit the affine map using matching Train frames in latent units and radians."""
        design = torch.cat((z_train, torch.ones_like(z_train[:, :1])), dim=1)
        coefficients = torch.linalg.lstsq(design, q_train).solution
        self.A.copy_(coefficients[:2].T)
        self.b.copy_(coefficients[2])

    def _integrate(self, points: Tensor, step: float) -> Tensor:
        for _ in range(self.ode_steps):
            k1 = self.ode_net(points)
            k2 = self.ode_net(points + step / 2 * k1)
            k3 = self.ode_net(points + step / 2 * k2)
            k4 = self.ode_net(points + step * k3)
            points = points + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return points

    def forward(self, z: Tensor) -> Tensor:
        """Map latent points to centered hip and knee radians."""
        return self._integrate(z @ self.A.T + self.b, 1 / self.ode_steps)

    def inverse(self, q: Tensor) -> Tensor:
        """Reverse the stationary flow and solve the affine map."""
        w = self._integrate(q, -1 / self.ode_steps)
        return torch.linalg.solve(self.A, (w - self.b).unsqueeze(-1)).squeeze(-1)

    def speed_ratio(self, q: Tensor) -> Tensor:
        """Return the positive multiplier of the target field at each q."""
        return F.softplus(self.speed_net(q)) + 0.1


def field_alignment(
    model: AnchoredDFORM, f_field: Field, g_field: Field, z: Tensor, q: Tensor,
    *, use_speed_warp: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return mapped points, forward/inverse cosines and forward residuals in rad/s."""
    q_hat, pushed = jvp(model.forward, (z,), (f_field(z),))
    g_at_q = g_field(q_hat)
    g_at_truth = g_field(q)
    z_hat, pulled = jvp(model.inverse, (q,), (g_at_truth,))
    f_at_z = f_field(z_hat)
    _, pushed_at_truth = jvp(model.forward, (z_hat,), (f_at_z,))
    forward_cosine = (
        F.cosine_similarity(pushed, g_at_q) + F.cosine_similarity(pushed_at_truth, g_at_truth)
    ) / 2
    inverse_cosine = F.cosine_similarity(pulled, f_at_z)
    ratio = model.speed_ratio(q_hat) if use_speed_warp else 1.0
    return q_hat, forward_cosine, inverse_cosine, pushed - ratio * g_at_q


def alignment_loss(
    model: AnchoredDFORM, f_field: Field, g_field: Field, z_pts: Tensor, q_pts: Tensor,
    *, w_dir: float = 1.0, w_spd: float = 0.2, w_anc: float = 5.0,
    w_reg: float = 1e-3, use_speed_warp: bool = True,
) -> Tensor:
    """Combine bidirectional direction, forward speed, frame anchors and deformation energy."""
    q_hat, forward_cosine, inverse_cosine, residual = field_alignment(
        model, f_field, g_field, z_pts, q_pts, use_speed_warp=use_speed_warp,
    )
    loss_dir = 1 - (forward_cosine.mean() + inverse_cosine.mean()) / 2
    loss_spd = residual.square().mean()
    loss_anc = (q_hat - q_pts).square().mean()
    loss_reg = model.ode_net(z_pts @ model.A.T + model.b).square().mean()
    return w_dir * loss_dir + w_spd * loss_spd + w_anc * loss_anc + w_reg * loss_reg
