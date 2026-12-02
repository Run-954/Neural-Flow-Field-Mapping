import math
from functools import partial
from pathlib import Path

import pytest
import torch

from src.hopf_phs_bridge import PHS_DIRS, AnchoredHopfPHSDform, load_phs_field, phs_velocity
from src.single_phs_all5 import (
    V050_CHECKPOINT, V060_CAUSAL_GRU_CHECKPOINT, OnlineLatentPHSUKFFilter,
    calibrate_latent_phs_ukf_q, load_frozen_v060_causal_gru, run_latent_phs_ukf, step_phs_closed_loop,
    unified_phs_alignment_loss,
)


@pytest.fixture(scope="module")
def frozen_fields():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        shaper, _ = load_phs_field(PHS_DIRS["LevelWalking"])
        yield shaper, load_frozen_v060_causal_gru()
    finally:
        torch.set_num_threads(previous_threads)


@pytest.fixture
def mapping():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        layer = AnchoredHopfPHSDform()
    with torch.no_grad():
        layer.A.copy_(torch.tensor([[0.38, 0.04], [-0.06, 0.42]]))
    return layer.eval().requires_grad_(False)


def test_weighted_phs_alignment_loss_is_finite_and_differentiable(frozen_fields, mapping):
    shaper, model = frozen_fields
    z_lvl = torch.tensor([[0.8, 0.6], [0.6, -0.8]])
    z_all5 = torch.cat((z_lvl * 1.2, torch.tensor([[-0.8, 0.4]])))
    with torch.no_grad():
        q_lvl = mapping(z_lvl) - 0.025
        q_all5 = mapping(z_all5) + 0.05
    mapping.requires_grad_(True)
    loss = unified_phs_alignment_loss(
        model, mapping, model.autonomous_drift, partial(phs_velocity, shaper),
        z_all5, q_all5, z_lvl, q_lvl, w_anc=100.0, off_cycle_field_weight=0.05,
    )
    assert loss.ndim == 0 and loss.isfinite()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mapping.parameters())


@torch.no_grad()
def check_streaming_and_causality(frozen_fields, mapping, dynamics):
    shaper, model = frozen_fields
    mapping.ode_net[-1].weight.fill_(0.015)
    emg = torch.randn(7, 12, generator=torch.Generator().manual_seed(82))
    batch = model(emg[None], torch.tensor([len(emg)]), sample_u=False)
    z0, controls = batch["z0"][0], batch["u_mean"][0]
    z_true = torch.cat((z0[None], batch["z_ctrl"][0]))
    hip = mapping(z_true[1:])[:, 0] + torch.linspace(-0.02, 0.03, len(controls))
    q_diag = calibrate_latent_phs_ukf_q(shaper, model, mapping, [z_true], [controls], dynamics=dynamics)
    one_step = model.step(z_true[:-1], controls)
    if dynamics == "phs_pullback":
        one_step = mapping.inverse(step_phs_closed_loop(shaper, model, mapping, mapping(z_true[:-1]), controls))
    expected_var = (z_true[1:].double() - one_step.double()).var(dim=0, correction=0).clamp_min(1e-4)
    torch.testing.assert_close(q_diag[:2], expected_var, atol=0, rtol=0)

    batch_q, batch_z, batch_slow = run_latent_phs_ukf(
        shaper, model, mapping, z0.expand(2, -1), controls[:, None].expand(-1, 2, -1),
        hip[:, None].expand(-1, 2), q_diag, dynamics=dynamics,
    )
    stream = OnlineLatentPHSUKFFilter(shaper, model, mapping, q_diag, dynamics=dynamics)

    def run_stream(emg_seq, hip_seq):
        torch.testing.assert_close(stream.reset(emg_seq[0]), mapping(z0), atol=1e-7, rtol=0)
        rows = [stream.step(frame, observation) for frame, observation in zip(emg_seq[1:], hip_seq)]
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}

    original = run_stream(emg, hip)
    changed_emg, changed_hip = emg.clone(), hip.clone()
    changed_emg[3:] += 1.5
    changed_hip[2:] -= 0.1
    changed = run_stream(changed_emg, changed_hip)
    expected = {
        "q": batch_q[:, 0], "z": batch_z[:, 0], "u_slow": batch_slow[:, 0],
        "contact_probs": model.predict_contact_logits(batch_z[:, 0]).sigmoid(),
    }
    for key, value in expected.items():
        torch.testing.assert_close(original[key], value, atol=math.radians(1e-3), rtol=0)
        torch.testing.assert_close(original[key][:2], changed[key][:2], atol=0, rtol=0)
    assert not torch.allclose(original["q"][2:], changed["q"][2:])


def test_latent_ukf_hopf_streaming_matches_batch_and_is_causal(frozen_fields, mapping):
    check_streaming_and_causality(frozen_fields, mapping, "hopf")


def test_latent_ukf_phs_pullback_streaming_matches_batch_and_is_causal(frozen_fields, mapping):
    check_streaming_and_causality(frozen_fields, mapping, "phs_pullback")


@torch.no_grad()
def test_latent_ukf_observes_hip_through_shared_phi(frozen_fields, mapping):
    shaper, model = frozen_fields
    z0 = torch.tensor([0.42, -0.25])
    control = torch.zeros(1, 3)
    hip = mapping(model.step(z0, control))[:, 0]
    q_diag = torch.tensor([0.015, 0.01, 0.005, 0.005, 0.005], dtype=torch.float64)

    def filter_at(observation):
        return run_latent_phs_ukf(shaper, model, mapping, z0, control, observation, q_diag)

    q, z, _ = filter_at(hip)
    offset_rad = 0.075
    mapping.b[0] += offset_rad  # The default deformation is identity, so the observation shifts exactly.
    q_offset, z_offset, _ = filter_at(hip)
    assert z_offset[0, 0] < z[0, 0]
    assert 0 < q_offset[0, 0] - q[0, 0] < offset_rad
    torch.testing.assert_close(q_offset, mapping(z_offset), atol=0, rtol=0)

    # Moving the measurement by the same amount restores the innovation and posterior.
    q_shifted, z_shifted, _ = filter_at(hip + offset_rad)
    torch.testing.assert_close(z_shifted, z, atol=1e-6, rtol=0)
    torch.testing.assert_close(q_shifted - q, torch.tensor([[offset_rad, 0.0]]), atol=1e-6, rtol=0)


def test_v080_and_v081_checkpoint_paths_exist():
    root = Path("D:/Projects/nffm-worktrees")
    expected = (
        root / "nffm-v050-unified-framework/runs/v0.5.0_unified_framework/models/s001_3b_unified.pt",
        root / "nffm-v060-online-causal/runs/v0.6.0_online_causal/models/online_causal_gru.pt",
    )
    assert (V050_CHECKPOINT, V060_CAUSAL_GRU_CHECKPOINT) == expected
    for checkpoint in expected:
        assert checkpoint.is_file(), f"Missing frozen backbone checkpoint: {checkpoint}"
