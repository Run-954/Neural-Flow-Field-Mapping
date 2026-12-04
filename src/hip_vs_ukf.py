from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from .causal_flow import CausalUnifiedHopfFlow
from .online_capstone import SOURCE_POOL_16, SubjectStreamingFilter
from .unified_data import UnifiedStep

V060_S001_CKPT = Path(
    "D:/Projects/nffm-worktrees/nffm-v060-online-causal/runs/v0.6.0_online_causal/models/online_causal_gru.pt"
)
V070_N16_CKPT = Path(
    "D:/Projects/nffm-worktrees/nffm-v070-online-capstone/runs/v0.7.0_online_capstone/models/online_causal_n16.pt"
)
DT_S = 0.01
DROPOUT_FRAMES = 30
NOISE_REPEATS = 5
STRESS_MODES = ("clean", "noise_5deg", "dropout_300ms", "offset_10deg")
AngleStats = dict[str, np.ndarray]


class DirectHipMLP(nn.Module):
    """Map standardized hip angle and its backward difference to standardized knee."""

    def __init__(self, dt: float = DT_S) -> None:
        super().__init__()
        self.dt = dt
        self.readout = nn.Sequential(
            nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1),
        )

    def forward(self, hip_std: Tensor) -> Tensor:
        """Map [batch, time] scalar hip to [batch, time] scalar knee."""
        velocity = hip_std.diff(dim=1, prepend=hip_std[:, :1]) / self.dt
        features = torch.stack((hip_std, 0.1 * velocity), dim=-1)
        return self.readout(features).squeeze(-1)


class DirectHipGRU(nn.Module):
    """Map scalar hip history to standardized knee with a 128-unit causal GRU."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.GRU(1, 128, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, hip_std: Tensor) -> Tensor:
        """Map [batch, time] scalar hip to [batch, time] scalar knee."""
        context, _ = self.encoder(hip_std.unsqueeze(-1))
        return self.readout(context).squeeze(-1)


def load_frozen_models() -> tuple[CausalUnifiedHopfFlow, CausalUnifiedHopfFlow]:
    """Strictly restore the original CPU model architectures and freeze their weights."""
    s001 = CausalUnifiedHopfFlow(encoder_type="causal_gru")
    n16 = CausalUnifiedHopfFlow(SOURCE_POOL_16, encoder_type="causal_gru")
    for model, checkpoint in ((s001, V060_S001_CKPT), (n16, V070_N16_CKPT)):
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False)
    return s001, n16


def corrupt_hip_obs(hip_deg: np.ndarray, mode: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a numeric encoder trace and a boolean measurement mask at 100 Hz."""
    if mode not in STRESS_MODES:
        raise ValueError(f"Unknown hip stress mode {mode!r}; expected one of {STRESS_MODES}")
    if hip_deg.ndim != 1 or not len(hip_deg):
        raise ValueError(f"Expected a nonempty [time] hip angle trace, got {hip_deg.shape}")
    corrupted = hip_deg.astype(np.float64, copy=True)
    valid = np.ones(len(hip_deg), dtype=bool)
    if mode == "noise_5deg":
        corrupted += np.random.default_rng(seed).normal(0.0, 5.0, len(hip_deg))
    elif mode == "dropout_300ms":
        # Reserve a preceding sample to hold, even when a short step clips the outage.
        lo = max(1, len(hip_deg) // 2 - DROPOUT_FRAMES // 2)
        hi = min(len(hip_deg), len(hip_deg) // 2 + DROPOUT_FRAMES // 2)
        corrupted[lo:hi] = hip_deg[lo - 1]
        valid[lo:hi] = False
    elif mode == "offset_10deg":
        corrupted += 10.0
    return corrupted, valid


class DropoutAwareStreamingUKF(SubjectStreamingFilter):
    """Keep the 5D UKF prediction active during a missing hip measurement."""

    @torch.no_grad()
    def step(self, emg_t: Tensor, hip_obs_std_t: Tensor | None = None) -> dict[str, Tensor]:
        """Advance one frame and omit only the measurement update during dropout."""
        if hip_obs_std_t is not None:
            return super().step(emg_t, hip_obs_std_t)

        # Same unscented prediction as OnlineStreamingFilter._update_ukf.
        control = self.model.u_mean(self._encode_frame(emg_t))
        points = self._sigma_points(self.state, self.covariance)
        slow = points[:, 2:]
        latent_next = self.model.step(points[:, :2].to(control), (control + slow).to(control))
        propagated = torch.cat((latent_next.double(), self.decay * slow), dim=-1)
        state_pred = self.mean_weights @ propagated
        residual = propagated - state_pred
        cov_pred = residual.T @ (self.cov_weights[:, None] * residual) + self.process_cov
        self.state = state_pred
        self.covariance = (cov_pred + cov_pred.T) / 2
        z = self.state[:2].to(control)
        return {
            "z": z,
            "angle_std": self.model.decode(z),
            "contact_probs": self.model.predict_contact_logits(z).sigmoid(),
        }


@torch.no_grad()
def run_ukf_with_dropout(
    model: CausalUnifiedHopfFlow, sample: UnifiedStep, stats: AngleStats,
    q_diag: Tensor, r_var: float, hip_std_obs: np.ndarray | Tensor, valid_mask: np.ndarray,
    *, subject: str | None = None,
) -> np.ndarray:
    """Return physical [scored time, hip/knee] angles, starting at native frame two."""
    emg = sample.emg.to(model.raw_omega)
    hip = torch.as_tensor(hip_std_obs).to(emg)
    expected_shape = (len(emg) - 1,)
    if hip.shape != expected_shape or valid_mask.shape != expected_shape:
        raise ValueError(f"{sample.name}: expected hip and mask shapes {expected_shape}")
    stream = DropoutAwareStreamingUKF(model, q_diag, r_var, subject=subject)
    stream.reset(emg[0])
    predictions = torch.stack([
        stream.step(frame, obs if is_valid else None)["angle_std"]
        for frame, obs, is_valid in zip(emg[1:], hip, valid_mask)
    ]).cpu().numpy()
    return predictions * stats["angle_sd"] + stats["angle_mean"]


def _direct_batch(samples: list[UnifiedStep]) -> tuple[Tensor, Tensor]:
    angles = pad_sequence([sample.angle_std for sample in samples], batch_first=True)
    lengths = torch.tensor([len(sample.angle_std) for sample in samples])
    return angles, torch.arange(angles.size(1)) < lengths[:, None]


def _direct_loss(model: nn.Module, batch: tuple[Tensor, Tensor]) -> Tensor:
    angles, mask = batch
    error = model(angles[:, :, 0]) - angles[:, :, 1]
    velocity_error = error.diff(dim=1)[mask[:, 1:]] / DT_S
    return error[mask].square().mean() + 0.5 * velocity_error.square().mean()


def train_direct(
    model: nn.Module, train: list[UnifiedStep], valid: list[UnifiedStep], *,
    steps: int, batch_size: int | None, seed: int, eval_every: int = 1,
) -> dict[str, float | int]:
    """Fit clean native steps with masked angle and velocity MSE, restoring best Valid weights."""
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)
    valid_batch = _direct_batch(valid)
    full_batch = _direct_batch(train) if batch_size is None else None
    best_loss = float("inf")
    best_step = 0
    for step in range(1, steps + 1):
        model.train()
        batch = full_batch
        if batch is None:
            indices = rng.choice(len(train), size=min(batch_size, len(train)), replace=False)
            batch = _direct_batch([train[i] for i in indices])
        optimizer.zero_grad()
        _direct_loss(model, batch).backward()
        optimizer.step()

        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                valid_loss = _direct_loss(model, valid_batch).item()
            if valid_loss < best_loss:
                best_loss, best_step = valid_loss, step
                best_state = deepcopy(model.state_dict())
    if best_step == 0:
        raise RuntimeError(f"{type(model).__name__}: expected at least one finite Valid loss")
    model.load_state_dict(best_state)
    return {"best_step": best_step, "valid_loss": best_loss}


@torch.no_grad()
def fit_direct_zero_offset(
    model: nn.Module, level_train: list[UnifiedStep], source_level_hip_mean_std: float,
) -> tuple[float, float]:
    """Match Level Train hip means and add the mean knee residual after hip correction."""
    angles, mask = _direct_batch(level_train)
    hip = angles[:, :, 0]
    offset_hip = float(hip[mask].mean()) - source_level_hip_mean_std
    residual = angles[:, :, 1] - model(hip - offset_hip)
    return offset_hip, float(residual[mask].mean())
