from __future__ import annotations

import math
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .unified_data import UnifiedStep
from .unified_model import CONTACT_HORIZONS, UnifiedHopfFlow


class CausalDilatedTCN(nn.Module):
    """Encode [batch, time, channels] with a 15-frame causal receptive field."""

    def __init__(self, in_channels: int = 12, hidden_channels: int = 128) -> None:
        super().__init__()
        kernel_size = 3
        dilations = (1, 2, 4)
        self.left_pads = tuple((kernel_size - 1) * dilation for dilation in dilations)
        self.receptive_field = 1 + sum(self.left_pads)
        # Zero history must stay zero at every layer to match batch padding at startup.
        self.convs = nn.ModuleList(
            nn.Conv1d(channels, hidden_channels, kernel_size, dilation=dilation, bias=False)
            for channels, dilation in zip((in_channels, hidden_channels, hidden_channels), dilations)
        )
        self.input_residual = nn.Conv1d(in_channels, hidden_channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        for layer, (conv, pad) in enumerate(zip(self.convs, self.left_pads)):
            residual = self.input_residual(x) if layer == 0 else x
            x = residual + F.silu(conv(F.pad(x, (pad, 0))))
        return x.transpose(1, 2)

    def stream_step(self, emg_t: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        """Append one [channels] frame to zero-initialized [1, 15, channels] history."""
        history = torch.cat((history[:, 1:], emg_t[None, None]), dim=1)
        return self(history)[0, -1], history


class CausalUnifiedHopfFlow(UnifiedHopfFlow):
    """Keep the unified Hopf dynamics and replace only the EMG encoder."""

    def __init__(
        self, subjects: tuple[str, ...] = (), *, in_channels: int = 12, ctrl_dim: int = 3,
        rnn_width: int = 64, hidden_width: int = 32, dt: float = 0.01,
        ou_tau: float = 0.15, ou_std: float = 1.0,
        contact_horizons: tuple[int, ...] = CONTACT_HORIZONS, encoder_type: str = "causal_gru",
    ) -> None:
        super().__init__(
            subjects, in_channels=in_channels, ctrl_dim=ctrl_dim, rnn_width=rnn_width,
            hidden_width=hidden_width, dt=dt, ou_tau=ou_tau, ou_std=ou_std,
            contact_horizons=contact_horizons,
        )
        self.encoder_type = encoder_type
        if encoder_type == "causal_gru":
            self.encoder = nn.GRU(in_channels, 2 * rnn_width, batch_first=True)
        elif encoder_type == "causal_tcn":
            self.encoder = CausalDilatedTCN(in_channels, 2 * rnn_width)
        elif encoder_type != "bigru":
            raise ValueError(f"Unsupported encoder_type {encoder_type!r}; expected causal_gru, causal_tcn or bigru")

    def encode(self, emg: Tensor, lengths: Tensor) -> Tensor:
        """Encode padded [batch, time, channels] EMG into per-frame context."""
        if self.encoder_type == "causal_tcn":
            return self.encoder(emg)
        packed = pack_padded_sequence(emg, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        context, _ = pad_packed_sequence(encoded, batch_first=True, total_length=emg.size(1))
        return context

    def forward(
        self, emg: Tensor, lengths: Tensor, subjects: list[str] | None = None, *, sample_u: bool = True,
    ) -> dict[str, Tensor]:
        """Infer z0 at the first frame and decode transitions from the second frame."""
        context = self.encode(self.adapt_emg(emg, subjects), lengths)
        z0 = self.ic_head(context[:, 0])
        mu = self.u_mean(context[:, 1:])
        logstd = self.u_logstd(context[:, 1:]).clamp(-4.0, 1.0)
        u = mu + logstd.exp() * torch.randn_like(mu) if sample_u else mu
        mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]
        controlled, autonomous = [z0], [z0]
        for u_t in u.unbind(dim=1):
            controlled.append(self.step(controlled[-1], u_t))
            autonomous.append(self.step(autonomous[-1]))
        z_ctrl = torch.stack(controlled, dim=1)[:, 1:]
        z_auto = torch.stack(autonomous, dim=1)[:, 1:]
        return {
            "context": context, "pred_ctrl": self.decode_batch(z_ctrl, subjects),
            "pred_auto": self.decode_batch(z_auto, subjects),
            "z_ctrl": z_ctrl, "z_auto": z_auto, "z0": z0,
            "u": u, "u_mean": mu, "u_logstd": logstd,
            "kl": self.ou_kl(mu, logstd, mask),
        }


class OnlineStreamingFilter:
    """Run causal encoding and optional hip-angle UKF on one 100 Hz stream."""

    def __init__(
        self, model: CausalUnifiedHopfFlow, q_diag: Tensor, r_var: float, *,
        slow_tau: float = 0.30, alpha: float = 0.3, beta: float = 2.0, kappa: float = 0.0,
    ) -> None:
        if model.encoder_type == "bigru":
            raise ValueError("OnlineStreamingFilter requires causal_gru or causal_tcn")
        self.model = model
        self.r_var = r_var
        self.decay = math.exp(-model.dt / slow_tau)
        q_diag = q_diag.to(device=model.raw_omega.device, dtype=torch.float64)
        n = q_diag.numel()
        self.spread = alpha**2 * (n + kappa)
        self.mean_weights = q_diag.new_full((2 * n + 1,), 0.5 / self.spread)
        self.mean_weights[0] = 1 - n / self.spread
        self.cov_weights = self.mean_weights.clone()
        self.cov_weights[0] += 1 - alpha**2 + beta
        self.process_cov = torch.diag(q_diag)
        self.jitter = 1e-6 * torch.eye(n, device=q_diag.device, dtype=q_diag.dtype)

    def _encode_frame(self, emg_t: Tensor) -> Tensor:
        if self.model.encoder_type == "causal_tcn":
            context, self.history = self.model.encoder.stream_step(emg_t, self.history)
            return context
        context, self.hidden = self.model.encoder(emg_t[None, None], self.hidden)
        return context[0, 0]

    @torch.no_grad()
    def reset(self, emg_0: Tensor) -> Tensor:
        """Initialize the encoder and UKF from frame zero and return latent z0 [2]."""
        if self.model.encoder_type == "causal_tcn":
            self.history = emg_0.new_zeros(1, self.model.encoder.receptive_field, emg_0.numel())
        else:
            self.hidden = None
        z0 = self.model.ic_head(self._encode_frame(emg_0))
        self.state = torch.cat((z0.double(), self.process_cov.new_zeros(self.model.ctrl_dim)))
        self.covariance = self.process_cov.clone()
        return z0

    def _sigma_points(self, state: Tensor, covariance: Tensor) -> Tensor:
        offsets = torch.linalg.cholesky(self.spread * covariance + self.jitter).T
        return torch.cat((state[None], state + offsets, state - offsets))

    def _update_ukf(self, control: Tensor, observation: Tensor) -> Tensor:
        # Match run_augmented_ukf while retaining the posterior across calls.
        points = self._sigma_points(self.state, self.covariance)
        slow = points[:, 2:]
        latent_next = self.model.step(points[:, :2].to(control), (control + slow).to(control))
        propagated = torch.cat((latent_next.double(), self.decay * slow), dim=-1)
        state_pred = self.mean_weights @ propagated
        residual = propagated - state_pred
        cov_pred = residual.T @ (self.cov_weights[:, None] * residual) + self.process_cov

        points = self._sigma_points(state_pred, cov_pred)
        hip = self.model.decode(points[:, :2].to(control))[:, 0].double()
        hip_pred = self.mean_weights @ hip
        hip_residual = hip - hip_pred
        weighted_hip = self.cov_weights * hip_residual
        innovation_var = weighted_hip @ hip_residual + self.r_var
        cross_cov = (points - state_pred).T @ weighted_hip
        gain = cross_cov / innovation_var
        self.state = state_pred + gain * (observation.reshape(()) - hip_pred)
        covariance = cov_pred - torch.outer(cross_cov, gain)
        self.covariance = (covariance + covariance.T) / 2
        return self.state[:2].to(control)

    @torch.no_grad()
    def step(self, emg_t: Tensor, hip_obs_std_t: Tensor | None = None) -> dict[str, Tensor]:
        """Advance one EMG frame with an optional scalar standardized hip observation."""
        control = self.model.u_mean(self._encode_frame(emg_t))
        if hip_obs_std_t is None:
            z = self.model.step(self.state[:2].to(control), control)
            self.state[:2] = z
        else:
            z = self._update_ukf(control, hip_obs_std_t)
        return {
            "z": z, "angle_std": self.model.decode(z),
            "contact_probs": self.model.predict_contact_logits(z).sigmoid(),
        }


@torch.no_grad()
def benchmark_streaming_latency(
    model: CausalUnifiedHopfFlow, sample: UnifiedStep, q_diag: Tensor, r_var: float, *,
    n_warmup: int = 20, n_iters: int = 200,
) -> dict[str, dict[str, float]]:
    """Measure one complete streaming step per timed iteration on a single CPU thread."""
    cpu_model = deepcopy(model).cpu().eval()
    emg, hip = sample.emg.cpu(), sample.angle_std[:, 0].cpu()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        stream = OnlineStreamingFilter(cpu_model, q_diag, r_var)
        results = {}
        for mode in ("emg_only", "emg_plus_ukf"):
            elapsed_ms = []
            for i in range(n_warmup + n_iters):
                frame = 1 + i % (len(emg) - 1)
                if frame == 1:
                    stream.reset(emg[0])
                emg_t = emg[frame]
                hip_t = hip[frame - 1] if mode == "emg_plus_ukf" else None
                start = perf_counter()
                stream.step(emg_t, hip_t)
                elapsed = (perf_counter() - start) * 1000
                if i >= n_warmup:
                    elapsed_ms.append(elapsed)
            results[mode] = {
                "mean_ms": float(np.mean(elapsed_ms)),
                **{f"p{p}_ms": float(np.percentile(elapsed_ms, p)) for p in (50, 95, 99)},
            }
        return results
    finally:
        torch.set_num_threads(previous_threads)
