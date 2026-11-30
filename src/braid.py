from __future__ import annotations

import math

import torch
from scipy import signal
from torch import Tensor, nn
from torch.nn import functional as F

HORIZONS = (1, 2, 5, 10, 20)


def causal_envelope_100hz(emg_rect: Tensor, cutoff_hz: float = 5.0, fs: float = 100.0) -> Tensor:
    """Filter one [time, channels] rectified step with a causal fourth-order low-pass.

    The SOS filter starts at zero state for each step and retains its delay.
    """
    sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    envelope = signal.sosfilt(sos, emg_rect.detach().cpu().numpy(), axis=0).clip(min=0.0)
    return torch.as_tensor(envelope, dtype=torch.float32, device=emg_rect.device)


def gamma_nll(target: Tensor, drive: Tensor, raw_shape: Tensor) -> Tensor:
    """Return elementwise Gamma NLL with a learned shape per EMG channel."""
    mean = F.softplus(drive) + 1e-6
    shape = F.softplus(raw_shape) + 1e-6
    rate = shape / mean
    return torch.lgamma(shape) - shape * rate.log() - (shape - 1.0) * target.clamp_min(1e-6).log() + rate * target


class NonlinearBRAID(nn.Module):
    """Two causal latent predictors with nonlinear autonomous rollouts at 100 Hz."""

    def __init__(
        self, emg_dim: int = 12, beh_dim: int = 2, n1: int = 3, n2: int = 6,
        hidden_width: int = 32, emg_loss_mode: str = "gamma", dt: float = 0.01,
    ) -> None:
        super().__init__()
        self.emg_loss_mode = emg_loss_mode
        self.dt = dt
        self.enc1 = nn.GRUCell(emg_dim, n1)
        self.x1_0 = nn.Parameter(torch.zeros(n1))
        self.fw1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.SiLU(), nn.Linear(hidden_width, n1))
        self.cz1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.Tanh(), nn.Linear(hidden_width, beh_dim))
        self.cy1 = nn.Sequential(nn.Linear(n1, hidden_width), nn.SiLU(), nn.Linear(hidden_width, emg_dim))
        if emg_loss_mode == "gamma":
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
        for h in range(2, max(HORIZONS) + 1):
            state = state + self.dt * self.fw1(state)
            if h in HORIZONS:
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
        for h in range(2, max(HORIZONS) + 1):
            # Both states in the Euler update are at forecast frame t+h-1.
            state = state + self.dt * self.fw2(torch.cat((state, x1), dim=-1))
            if h in HORIZONS:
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
        mean = F.softplus(drive)
        if self.emg_loss_mode == "gamma":
            mean = mean + 1e-6
        return drive, mean
