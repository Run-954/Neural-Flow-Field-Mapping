"""Bridge frozen unified Hopf dynamics and planar no-delay PHS fields."""
from __future__ import annotations

from collections.abc import Callable
from importlib import util
import json
import math
from pathlib import Path
from typing import Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import jvp
from torch.nn import functional as F

from .unified_model import PlanarDiffeoReadout, UnifiedHopfFlow

PHS_SOURCE = Path("D:/Projects/limit_cycle_1p6kmh_cycle047/limit_cycle_1p6kmh_cycle047/src/lc_model.py")
PHS_ROOT = Path("D:/Projects/cebra-lfads-gait120-v100/runs/gait120_v100_reference_bridge")
PHS_DIRS = {"LevelWalking": PHS_ROOT / "run/LevelWalking/phs",
            "StairAscent": PHS_ROOT / "parallel/StairAscent/phs"}
V050_CHECKPOINT = Path(
    "D:/Projects/nffm-v050-unified-framework/runs/v0.5.0_unified_framework/models/s001_3b_unified.pt"
)
Field = Callable[[Tensor], Tensor]


def load_phs_field(phs_dir: Path) -> tuple[nn.Module, Tensor]:
    """Load the frozen CycleShaper and its native-sign hip/knee center in radians."""
    spec = util.spec_from_file_location("phase6_lc_model", PHS_SOURCE)
    module = util.module_from_spec(spec)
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
    """Evaluate the no-delay PHS field in rad/s at differentiable [..., 2] positions."""
    q = q_centered_rad.reshape(-1, 2)
    phs = shaper.phs
    _, radius_sq = phs.compute_hamiltonian(q)
    grad_h = phs.compute_gradient_H(q)
    damping = phs.compute_damping_R(radius_sq)
    # CycleShaper.forward detaches the shaping network's position input.
    _, shaping, torque = shaper.energy_net(q, q.new_tensor(shaper.alpha), q)
    flow = phs.J - damping - shaper.k_mag1 * shaping
    velocity = (flow @ grad_h.unsqueeze(-1)).squeeze(-1) + shaper.k_mag3 * torque
    return velocity.reshape_as(q_centered_rad)


def load_frozen_v050_hopf(checkpoint: Path = V050_CHECKPOINT) -> UnifiedHopfFlow:
    """Load the single-subject unified v0.5.0 model on CPU for deterministic inference."""
    model = UnifiedHopfFlow()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


class SceneEffectiveField:
    """Evaluate Hopf drift with the scene's Train-only phase-conditioned controls."""

    def __init__(self, model: UnifiedHopfFlow, z_ctrl: Tensor, u_mean: Tensor) -> None:
        self.model = model
        with torch.no_grad():
            self.coef = torch.linalg.lstsq(self._basis(z_ctrl), u_mean).solution

    @staticmethod
    def _basis(z: Tensor) -> Tensor:
        theta = torch.atan2(z[..., 1], z[..., 0]).unsqueeze(-1)
        harmonics = theta * torch.arange(1, 5, device=z.device, dtype=z.dtype)
        pairs = torch.stack((harmonics.cos(), harmonics.sin()), dim=-1).flatten(-2)
        return torch.cat((torch.ones_like(theta), pairs), dim=-1)

    def __call__(self, z: Tensor) -> Tensor:
        """Return the effective drift at [..., 2] latent positions."""
        u = self._basis(z) @ self.coef
        return self.model.autonomous_drift(z) + self.model.control_drift(z, u)


class ReadoutRadWrapper(nn.Module):
    """Express the native standardized-angle diffeomorphism in centered radians."""

    def __init__(self, model: UnifiedHopfFlow, angle_mean: Tensor, angle_sd: Tensor, phs_center: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("angle_mean", torch.as_tensor(angle_mean))
        self.register_buffer("angle_sd", torch.as_tensor(angle_sd))
        self.register_buffer("phs_center", phs_center)

    def forward(self, z: Tensor) -> Tensor:
        deg = self.model.diffeo_readout(z) * self.angle_sd + self.angle_mean
        return torch.deg2rad(deg) - self.phs_center

    def inverse(self, q: Tensor) -> Tensor:
        std = (torch.rad2deg(q + self.phs_center) - self.angle_mean) / self.angle_sd
        return self.model.diffeo_readout.inverse(std)

    def speed_ratio(self, q: Tensor) -> Tensor:
        return torch.ones_like(q[..., :1])


class AnchoredHopfPHSDform(PlanarDiffeoReadout):
    """Map latent states to PHS radians with an affine anchor and four RK4 steps."""

    def __init__(self, hidden_width: int = 32) -> None:
        super().__init__(hidden_width=hidden_width, ode_steps=4)
        self.speed_net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.speed_net[-1].weight)
        nn.init.constant_(self.speed_net[-1].bias, math.log(math.expm1(0.9)))

    @torch.no_grad()
    def init_from_pairs(self, z_train: Tensor, q_train: Tensor) -> None:
        """Fit the affine anchor from paired Train frames [N, 2]."""
        design = torch.cat((z_train, torch.ones_like(z_train[:, :1])), dim=1)
        coefficients = torch.linalg.lstsq(design, q_train).solution
        self.A.copy_(coefficients[:2].T)
        self.b.copy_(coefficients[2])

    def speed_ratio(self, q: Tensor) -> Tensor:
        """Return a positive time multiplier shaped [..., 1]."""
        return F.softplus(self.speed_net(q)) + 0.1


BridgeMapping = Union[ReadoutRadWrapper, AnchoredHopfPHSDform]


def field_alignment(
    mapping: BridgeMapping, f_field: Field, g_field: Field, z: Tensor, q: Tensor,
    *, use_speed_warp: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return mapped points, forward/inverse cosines and forward residuals in rad/s."""
    q_hat, pushed = jvp(mapping.forward, (z,), (f_field(z),))
    g_at_q = g_field(q_hat)
    g_at_truth = g_field(q)
    z_hat, pulled = jvp(mapping.inverse, (q,), (g_at_truth,))
    f_at_z = f_field(z_hat)
    _, pushed_at_truth = jvp(mapping.forward, (z_hat,), (f_at_z,))
    forward_cosine = (
        F.cosine_similarity(pushed, g_at_q, dim=-1)
        + F.cosine_similarity(pushed_at_truth, g_at_truth, dim=-1)
    ) / 2
    inverse_cosine = F.cosine_similarity(pulled, f_at_z, dim=-1)
    ratio = mapping.speed_ratio(q_hat) if use_speed_warp else 1.0
    return q_hat, forward_cosine, inverse_cosine, pushed - ratio * g_at_q


def alignment_loss(
    model: AnchoredHopfPHSDform, f_field: Field, g_field: Field, z_pts: Tensor, q_pts: Tensor,
    *, w_dir: float = 1.0, w_spd: float = 0.2, w_anc: float = 5.0,
    w_reg: float = 1e-3, use_speed_warp: bool = True,
) -> Tensor:
    """Combine bidirectional direction, speed residual, frame anchors and deformation."""
    q_hat, forward_cosine, inverse_cosine, residual = field_alignment(
        model, f_field, g_field, z_pts, q_pts, use_speed_warp=use_speed_warp,
    )
    direction = 1 - (forward_cosine.mean() + inverse_cosine.mean()) / 2
    anchor = (q_hat - q_pts).square().mean()
    return (
        w_dir * direction + w_spd * residual.square().mean() + w_anc * anchor
        + w_reg * model.deformation_energy(z_pts)
    )


def cycle_area(points: np.ndarray) -> float:
    """Return the signed shoelace area with implicit closure."""
    hip, knee = points.T
    return float((hip @ np.roll(knee, -1) - knee @ np.roll(hip, -1)) / 2)


def rollout_phs_from_emg_ic(
    shaper: nn.Module, mapping: BridgeMapping, z0: Tensor, n_frames: int,
    *, dt: float = 0.01, use_speed_warp: bool = True,
) -> Tensor:
    """Integrate from z0 in four RK4 substeps per frame, returning q1 through qN in rad."""
    def velocity(q: Tensor) -> Tensor:
        ratio = mapping.speed_ratio(q) if use_speed_warp else 1.0
        return ratio * phs_velocity(shaper, q)

    q = mapping(z0)
    step = dt / 4
    frames = []
    for _ in range(n_frames):
        for _ in range(4):
            k1 = velocity(q)
            k2 = velocity(q + step / 2 * k1)
            k3 = velocity(q + step / 2 * k2)
            k4 = velocity(q + step * k3)
            q = q + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        frames.append(q)
    return torch.stack(frames)
