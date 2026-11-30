from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.data import SCENES
from src.model import CPGFlowModel

SUBJECTS = ("S001", "S002", "S003", "S004", "S014")
Field = Callable[[Tensor], Tensor]


def subject_allscenes_groups(subject: str) -> dict[str, list[str]]:
    """Split each scene by whole trial for one subject."""
    return {
        split: [f"{subject}/{scene}/Trial{i:02d}" for scene in SCENES for i in trials]
        for split, trials in (("train", range(1, 4)), ("valid", (4,)), ("test", (5,)))
    }


class PlanarDiffeo(nn.Module):
    """Affine map followed by an RK4 approximation of a time-one planar flow."""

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

    def _integrate(self, z: Tensor, dt: float) -> Tensor:
        for _ in range(self.ode_steps):
            k1 = self.ode_net(z)
            k2 = self.ode_net(z + 0.5 * dt * k1)
            k3 = self.ode_net(z + 0.5 * dt * k2)
            k4 = self.ode_net(z + dt * k3)
            z = z + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z

    def forward(self, z: Tensor) -> Tensor:
        return self._integrate(z @ self.A.T + self.b, 1.0 / self.ode_steps)

    def inverse(self, y: Tensor) -> Tensor:
        w = self._integrate(y, -1.0 / self.ode_steps)
        return torch.linalg.solve(self.A, (w - self.b).unsqueeze(-1)).squeeze(-1)

    def roundtrip_error(self, z: Tensor) -> Tensor:
        return (self.inverse(self(z)) - z).norm(dim=-1).mean()


class CanonicalFlowSubject(CPGFlowModel):
    """Subject-specific flow with either a linear or a diffeomorphic readout."""

    def __init__(self, variant: str = "3A", *, hidden_width: int = 32) -> None:
        if variant not in ("3A", "3B"):
            raise ValueError(f"Expected variant 3A or 3B, got {variant!r}")
        super().__init__(hidden_width=hidden_width)
        self.variant = variant
        self.use_shape_net = variant == "3A"
        del self.readout_mlp
        if not self.use_shape_net:
            del self.shape_net
            del self.readout_linear
            self.diffeo_readout = PlanarDiffeo(hidden_width)

    def autonomous_drift(self, z: Tensor) -> Tensor:
        if self.use_shape_net:
            return super().autonomous_drift(z)
        omega = F.softplus(self.raw_omega) + 0.5
        gamma = F.softplus(self.raw_gamma) + 0.5
        tangent = torch.stack((-z[..., 1], z[..., 0]), dim=-1)
        return omega * tangent - gamma * (z.square().sum(dim=-1, keepdim=True) - 1) * z

    def decode(self, z: Tensor) -> Tensor:
        if self.use_shape_net:
            return self.readout_linear(z)
        return self.diffeo_readout(z)

    def canonical_transform_3a(self, z_train: Tensor) -> tuple[Tensor, Tensor]:
        """Derive row-vector FINDR coordinates from the readout and training states [T, 2]."""
        _, singular_values, vh = torch.linalg.svd(self.readout_linear.weight.detach())
        m_iso = vh.T * singular_values[None, :]
        z_mean = z_train.mean(dim=0)
        centered = (z_train - z_mean) @ m_iso
        _, eigvecs = torch.linalg.eigh(centered.T @ centered)
        eigvecs = eigvecs.flip(dims=(1,))
        eigvecs = eigvecs * torch.stack((eigvecs.new_ones(()), torch.linalg.det(eigvecs).sign()))
        return m_iso @ eigvecs, z_mean


def make_canonical_field(model: CanonicalFlowSubject, z_train: Tensor) -> tuple[Field, Field, Field]:
    """Return the latent-to-canonical map, its inverse, and the transformed drift."""
    if model.variant == "3B":
        def identity(z: Tensor) -> Tensor:
            return z

        return identity, identity, model.autonomous_drift

    transform, z_mean = model.canonical_transform_3a(z_train)
    transform_inv = torch.linalg.inv(transform)

    def to_canon(z: Tensor) -> Tensor:
        return (z - z_mean) @ transform

    def from_canon(zc: Tensor) -> Tensor:
        return zc @ transform_inv + z_mean

    def canon_drift(zc: Tensor) -> Tensor:
        return model.autonomous_drift(from_canon(zc)) @ transform

    return to_canon, from_canon, canon_drift


class PlanarFieldAligner(PlanarDiffeo):
    """Planar field map with a positive speed ratio in source coordinates."""

    def __init__(self) -> None:
        super().__init__()
        self.speed_net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.speed_net[-1].weight)
        nn.init.constant_(self.speed_net[-1].bias, math.log(math.expm1(0.9)))

    def speed_ratio(self, q: Tensor) -> Tensor:
        return F.softplus(self.speed_net(q)) + 0.1

    @torch.no_grad()
    def init_from_pairs(self, z_src: Tensor, z_dst: Tensor) -> None:
        """Fit the affine map from paired anchors of shape [anchors, 2]."""
        design = torch.cat((z_src, torch.ones_like(z_src[:, :1])), dim=1)
        coefficients = torch.linalg.lstsq(design, z_dst).solution
        self.A.copy_(coefficients[:2].T)
        self.b.copy_(coefficients[2])


def scene_phase_anchors(
    trajectories: list[tuple[str, Tensor, Tensor]], n_bins: int = 36
) -> dict[tuple[str, int], Tensor]:
    """Average canonical [T, 2] states in each occupied scene and phase bin."""
    anchors = {}
    for scene in SCENES:
        scene_steps = [(z, phase) for name, z, phase in trajectories if name == scene]
        if not scene_steps:
            continue
        z, phase = (torch.cat(items) for items in zip(*scene_steps))
        for k in range(n_bins):
            in_bin = (phase >= k / n_bins) & (phase < (k + 1) / n_bins)
            if in_bin.any():
                anchors[scene, k] = z[in_bin].mean(dim=0)
    return anchors


def _field_pair(
    mapping: Field, f_src: Field, f_dst: Field, points: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    mapped, pushed = torch.func.jvp(mapping, (points,), (f_src(points),))
    return mapped, pushed, f_dst(mapped)


@torch.no_grad()
def evaluate_field_alignment(
    aligner: PlanarFieldAligner, f_src: Field, f_dst: Field, z_src_pts: Tensor,
    z_dst_pts: Tensor, src_anchors: Tensor, dst_anchors: Tensor,
) -> dict[str, float]:
    """Score bidirectional drift agreement and source-to-target anchor error."""
    _, pushed, dst_velocity = _field_pair(aligner, f_src, f_dst, z_src_pts)
    _, pulled, src_velocity = _field_pair(aligner.inverse, f_dst, f_src, z_dst_pts)
    forward = F.cosine_similarity(pushed, dst_velocity, dim=-1).mean().item()
    inverse = F.cosine_similarity(pulled, src_velocity, dim=-1).mean().item()
    return {
        "forward_cosine": forward,
        "inverse_cosine": inverse,
        "dform_similarity": 0.5 * (forward + inverse),
        "anchor_l2": (aligner(src_anchors) - dst_anchors).norm(dim=-1).mean().item(),
        "roundtrip_err": aligner.roundtrip_error(z_src_pts).item(),
    }


def fit_subject_alignment(
    f_src: Field, f_dst: Field, train_src_pts: Tensor, train_dst_pts: Tensor,
    train_src_anc: Tensor, train_dst_anc: Tensor, *, mode: str, steps: int = 300,
    lr: float = 5e-3,
) -> PlanarFieldAligner:
    """Fit one directed field map using only training trajectories and anchors."""
    aligner = PlanarFieldAligner().to(train_src_pts)
    aligner.init_from_pairs(train_src_anc, train_dst_anc)
    if mode == "affine":
        return aligner
    if mode != "dform":
        raise ValueError(f"Expected mode affine or dform, got {mode!r}")

    optimizer = torch.optim.Adam(aligner.parameters(), lr=lr)
    for _ in range(steps):
        src = train_src_pts[torch.randperm(len(train_src_pts), device=train_src_pts.device)[:512]]
        dst = train_dst_pts[torch.randperm(len(train_dst_pts), device=train_dst_pts.device)[:512]]
        optimizer.zero_grad()
        _, pushed, dst_velocity = _field_pair(aligner, f_src, f_dst, src)
        mapped_back, pulled, src_velocity = _field_pair(aligner.inverse, f_dst, f_src, dst)
        direction = 1 - 0.5 * (
            F.cosine_similarity(pushed, dst_velocity, dim=-1).mean()
            + F.cosine_similarity(pulled, src_velocity, dim=-1).mean()
        )
        # A positive ratio r satisfying push(f_src) = r * f_dst implies pull(f_dst) = f_src / r.
        speed = 0.5 * (
            F.mse_loss(pushed, aligner.speed_ratio(src) * dst_velocity)
            + F.mse_loss(pulled, src_velocity / aligner.speed_ratio(mapped_back))
        )
        anchors = F.mse_loss(aligner(train_src_anc), train_dst_anc)
        deformation = aligner.ode_net(src @ aligner.A.T + aligner.b).square().mean()
        (direction + 0.2 * speed + 2.0 * anchors + 1e-3 * deformation).backward()
        nn.utils.clip_grad_norm_(aligner.parameters(), 5.0)
        optimizer.step()
    return aligner
