import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.canonical_models import (
    CONTACT_HORIZONS, CanonicalCPGFlow, contact_prediction_loss, run_augmented_ukf,
)
from src.contact import binary_auroc, contact_metrics, load_step_contact
from src.data import prepare_splits


def test_real_step_contact() -> None:
    bank, _ = prepare_splits({"train": ["S001/LevelWalking/Trial01"]})
    sample = next(step for step in bank["train"] if step.name.endswith("/Step01"))
    contact = load_step_contact(sample)
    assert contact.shape == (len(sample.angle_deg), 2)
    assert contact.dtype == torch.float32
    assert set(contact.unique().tolist()) == {0.0, 1.0}
    stance_ratios = contact.mean(dim=0)
    assert ((0.4 < stance_ratios) & (stance_ratios < 0.85)).all()
    assert contact.any(dim=-1).all()


def test_3a_linear_readout_and_canonical_transform() -> None:
    model = CanonicalCPGFlow("3A")
    generator = torch.Generator().manual_seed(3)
    z_train = torch.randn(48, 2, generator=generator) * torch.tensor([2.0, 0.5]) + 1.5
    z = torch.randn(16, 2, generator=generator)
    with torch.no_grad():
        model.readout_linear.weight.copy_(torch.tensor([[1.4, 0.3], [-0.5, 0.8]]))
        model.readout_mlp[-1].bias.fill_(10)
        assert model.use_shape_net
        torch.testing.assert_close(model.decode(z), model.readout_linear(z), rtol=0, atol=0)
        transform, center = model.canonical_transform_3a(z_train)
        z_canon = (z - center) @ transform
        weight = model.readout_linear.weight
        torch.testing.assert_close(transform @ transform.T, weight.T @ weight)
        canonical_cov = torch.cov(((z_train - center) @ transform).T)
        assert canonical_cov[0, 0] > canonical_cov[1, 1]
        assert canonical_cov[0, 1].abs() < 1e-5
        readout_canon = torch.linalg.solve(transform, weight.T)
        reconstructed = z_canon @ readout_canon + model.decode(center)
        assert (reconstructed - model.decode(z)).abs().max() < 1e-5


def test_3b_hopf_and_diffeomorphic_readout() -> None:
    torch.manual_seed(4)
    model = CanonicalCPGFlow("3B")
    points = torch.randn(3, 12, 2)
    with torch.no_grad():
        model.shape_net[-1].bias.fill_(10)
        model.diffeo_readout.A.copy_(torch.tensor([[0.9, 0.3], [-0.2, 1.1]]))
        model.diffeo_readout.b.fill_(0.2)
        model.diffeo_readout.ode_net[-1].weight.normal_(std=0.1)
        assert not model.use_shape_net
        omega = F.softplus(model.raw_omega) + 0.5
        gamma = F.softplus(model.raw_gamma) + 0.5
        tangent = torch.stack((-points[..., 1], points[..., 0]), dim=-1)
        torch.testing.assert_close(
            model.autonomous_drift(points), omega * tangent - gamma * (points.square().sum(-1, True) - 1) * points
        )
        assert model.diffeo_readout.roundtrip_error(points) < 1e-4


def test_contact_loss_shifts_targets_and_masks_padding() -> None:
    logits = torch.zeros(2, 16, len(CONTACT_HORIZONS), 2, requires_grad=True)
    targets = (torch.arange(16)[:, None] % 3 == torch.arange(2)).float().expand(2, -1, -1)
    mask = torch.arange(16) < torch.tensor([[16], [12]])
    loss = contact_prediction_loss(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    for k, horizon in enumerate(CONTACT_HORIZONS):
        future_mask = mask[:, horizon:]
        n_pairs = future_mask.sum()
        expected = (0.5 - targets[:, horizon:]) / (2 * n_pairs * len(CONTACT_HORIZONS))
        expected = expected.masked_fill(~future_mask[..., None], 0)
        torch.testing.assert_close(logits.grad[:, :16 - horizon, k], expected)
        assert not logits.grad[:, 16 - horizon:, k].any()


@pytest.mark.parametrize("variant", ("3A", "3B"))
def test_augmented_ukf(variant: str) -> None:
    torch.manual_seed(5)
    model = CanonicalCPGFlow(variant)
    z0 = torch.tensor([0.8, 0.2])
    u_emg = torch.randn(18, 3) * 0.1
    hip_obs_std = torch.linspace(0.4, -0.4, len(u_emg))
    q_diag = torch.tensor([1e-4, 1e-4, 0.02, 0.02, 0.02])
    z_filt, u_slow = run_augmented_ukf(model, z0, u_emg, hip_obs_std, q_diag, 0.04)
    assert z_filt.shape == (len(u_emg), 2)
    assert u_slow.shape == u_emg.shape
    assert z_filt.isfinite().all() and u_slow.isfinite().all()
    shifted_z, _ = run_augmented_ukf(model, z0, u_emg, hip_obs_std + 0.25, q_diag, 0.04)
    assert not torch.allclose(shifted_z, z_filt)


def test_contact_metrics_use_average_ranks_and_joint_states() -> None:
    truth = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    probs = np.array([[0.1, 0.4], [0.2, 0.7], [0.2, 0.7], [0.9, 0.8]])
    assert binary_auroc(truth[:, 0], probs[:, 0]) == 0.875
    assert np.isnan(binary_auroc(np.zeros(4), probs[:, 0]))
    assert contact_metrics(truth, probs) == pytest.approx(
        {"accuracy": 0.75, "f1": (2 / 3 + 4 / 5) / 2, "auroc": 0.875, "config_acc": 0.75}
    )
