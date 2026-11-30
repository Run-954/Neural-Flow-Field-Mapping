from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CPGFlowModel(nn.Module):
    """Infer step-wise controls for a two-dimensional gait flow."""

    def __init__(
        self,
        in_channels: int = 12,
        ctrl_dim: int = 3,
        rnn_width: int = 64,
        hidden_width: int = 32,
        dt: float = 0.01,
        ou_tau: float = 0.15,
        ou_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.dt = dt
        self.ou_tau = ou_tau
        self.ou_std = ou_std
        self.encoder = nn.GRU(in_channels, rnn_width, bidirectional=True, batch_first=True)
        self.ic_head = nn.Sequential(nn.Linear(2 * rnn_width, hidden_width), nn.Tanh(), nn.Linear(hidden_width, 2))
        self.u_mean = nn.Linear(2 * rnn_width, ctrl_dim)
        self.u_logstd = nn.Linear(2 * rnn_width, ctrl_dim)
        self.raw_omega = nn.Parameter(torch.tensor(math.log(math.expm1(2 * math.pi - 0.5))))
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(math.expm1(3.0 - 0.5))))
        self.shape_net = nn.Sequential(nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2))
        self.ctrl_net = nn.Sequential(nn.Linear(2, hidden_width), nn.SiLU(), nn.Linear(hidden_width, 2 * ctrl_dim))
        self.readout_linear = nn.Linear(2, 2)
        self.readout_mlp = nn.Sequential(nn.Linear(2, hidden_width), nn.Tanh(), nn.Linear(hidden_width, 2))
        nn.init.zeros_(self.readout_mlp[-1].weight)
        nn.init.zeros_(self.readout_mlp[-1].bias)
        with torch.no_grad():
            self.u_mean.weight.mul_(0.1)
        nn.init.zeros_(self.u_mean.bias)
        nn.init.constant_(self.u_logstd.bias, -1.5)
        nn.init.zeros_(self.shape_net[-1].weight)
        nn.init.zeros_(self.shape_net[-1].bias)

    def autonomous_drift(self, z: Tensor) -> Tensor:
        """Evaluate the autonomous velocity field at states shaped [..., 2]."""
        omega = F.softplus(self.raw_omega) + 0.5
        gamma = F.softplus(self.raw_gamma) + 0.5
        tangent = torch.stack((-z[..., 1], z[..., 0]), dim=-1)
        radius_sq = z.square().sum(dim=-1, keepdim=True)
        return omega * tangent - gamma * (radius_sq - 1) * z + self.shape_net(z)

    def control_drift(self, z: Tensor, u: Tensor) -> Tensor:
        """Map controls [..., ctrl_dim] to local tangential and radial velocities."""
        e_r = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        e_t = torch.stack((-e_r[..., 1], e_r[..., 0]), dim=-1)
        b_t, b_r = self.ctrl_net(z).chunk(2, dim=-1)
        return (b_t * u).sum(dim=-1, keepdim=True) * e_t + (b_r * u).sum(dim=-1, keepdim=True) * e_r

    def step(self, z: Tensor, u: Tensor | None = None) -> Tensor:
        """Advance one RK2 midpoint step with a constant control over dt seconds."""
        def drift(state: Tensor) -> Tensor:
            autonomous = self.autonomous_drift(state)
            return autonomous if u is None else autonomous + self.control_drift(state, u)

        k1 = drift(z)
        return z + self.dt * drift(z + 0.5 * self.dt * k1)

    def ou_kl(self, mu: Tensor, logstd: Tensor, mask: Tensor) -> Tensor:
        """Average the factorized posterior KL per valid transition, then per step."""
        alpha = math.exp(-self.dt / self.ou_tau)
        v0 = self.ou_std**2
        v_step = -math.expm1(-2 * self.dt / self.ou_tau) * v0
        s2 = (2 * logstd).exp()
        kl_initial = (mu[:, :1].square() + s2[:, :1]) / v0 + math.log(v0)
        transition_sq = (mu[:, 1:] - alpha * mu[:, :-1]).square()
        kl_next = (transition_sq + s2[:, 1:] + alpha**2 * s2[:, :-1]) / v_step + math.log(v_step)
        kl = 0.5 * (torch.cat((kl_initial, kl_next), dim=1) - 1 - 2 * logstd).sum(dim=-1)
        return (kl.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).mean()

    def decode(self, z: Tensor) -> Tensor:
        """Map latent states [..., 2] to standardized hip and knee angles."""
        return self.readout_linear(z) + self.readout_mlp(z)

    def forward(self, emg: Tensor, lengths: Tensor, *, sample_u: bool = True) -> dict[str, Tensor]:
        """Decode [batch, time, channels] EMG into states and predictions from frame two."""
        packed = pack_padded_sequence(emg, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        context, _ = pad_packed_sequence(encoded, batch_first=True, total_length=emg.size(1))
        z0 = self.ic_head(context[:, 0])
        mu = self.u_mean(context[:, 1:])
        logstd = self.u_logstd(context[:, 1:]).clamp(-4.0, 1.0)
        u = mu + logstd.exp() * torch.randn_like(mu) if sample_u else mu
        mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]
        controlled = [z0]
        autonomous = [z0]
        for u_t in u.unbind(dim=1):
            controlled.append(self.step(controlled[-1], u_t))
            autonomous.append(self.step(autonomous[-1]))
        z_ctrl = torch.stack(controlled, dim=1)[:, 1:]
        z_auto = torch.stack(autonomous, dim=1)[:, 1:]
        return {
            "pred_ctrl": self.decode(z_ctrl),
            "pred_auto": self.decode(z_auto),
            "z_ctrl": z_ctrl,
            "z_auto": z_auto,
            "z0": z0,
            "u": u,
            "u_mean": mu,
            "u_logstd": logstd,
            "kl": self.ou_kl(mu, logstd, mask),
        }
