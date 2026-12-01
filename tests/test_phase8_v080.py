from functools import partial
import math

import pytest
import torch

from src.hopf_phs_bridge import (
    PHS_DIRS, AnchoredHopfPHSDform, load_phs_field, phs_velocity,
    rollout_phs_from_emg_ic,
)
from src.single_phs_all5 import (
    OnlinePHSStreamingFilter, load_frozen_v060_causal_gru, pushforward_control_velocity,
    rollout_phs_closed_loop, run_phs_closed_loop_ukf, unified_phs_alignment_loss,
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
        torch.manual_seed(8)
        layer = AnchoredHopfPHSDform()
    with torch.no_grad():
        layer.A.copy_(torch.tensor([[0.38, 0.04], [-0.06, 0.42]]))
        layer.ode_net[-1].weight.fill_(0.015)
        layer.speed_net[-1].bias.add_(0.2)
    return layer


def test_load_v060_causal_gru_and_causality(frozen_fields):
    _, model = frozen_fields
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert (model.encoder.input_size, model.encoder.hidden_size, model.encoder.bidirectional) == (12, 128, False)
    emg = torch.randn(1, 8, 12, generator=torch.Generator().manual_seed(8))
    changed = emg.clone()
    changed[:, 4:] += 3
    original = model(emg, torch.tensor([8]), sample_u=False)
    perturbed = model(changed, torch.tensor([8]), sample_u=False)
    torch.testing.assert_close(original["z0"], perturbed["z0"], rtol=0, atol=0)
    for key in ("u_mean", "z_ctrl", "pred_ctrl"):
        torch.testing.assert_close(original[key][:, :3], perturbed[key][:, :3], rtol=0, atol=0)
    assert not torch.allclose(original["u_mean"][:, 3:], perturbed["u_mean"][:, 3:])


@torch.no_grad()
def test_pushforward_velocity_matches_chain_rule(frozen_fields, mapping):
    _, model = frozen_fields
    generator = torch.Generator().manual_seed(9)
    eps = 1e-3
    for shape in ((), (11,), (2, 11)):
        q = 0.2 * torch.randn(*shape, 2, generator=generator)
        u = torch.randn(*shape, 3, generator=generator)
        z = mapping.inverse(q)
        v = model.control_drift(z, u)
        _, reference = torch.func.jvp(mapping.forward, (z,), (v,))
        finite_diff = (mapping(z + eps * v) - mapping(z - eps * v)) / (2 * eps)
        pushed = pushforward_control_velocity(model, mapping, q, u)
        assert pushed.shape == q.shape
        torch.testing.assert_close(pushed, reference, atol=1e-6, rtol=0)
        torch.testing.assert_close(pushed, finite_diff, atol=1e-4, rtol=0)


@torch.no_grad()
def test_alpha_zero_matches_pure_phs_rollout(frozen_fields, mapping):
    shaper, model = frozen_fields
    z0 = torch.tensor([0.3, -0.2])
    u_seq = torch.zeros(10, 3)
    actual = rollout_phs_closed_loop(shaper, model, mapping, z0, u_seq, alpha_blend=0.0)
    changed = rollout_phs_closed_loop(shaper, model, mapping, z0, u_seq + 20, alpha_blend=0.0)
    torch.testing.assert_close(actual, changed, rtol=0, atol=0)

    # Independent RK2 calculation plus comparison to the repository's RK4 reference.
    def velocity(q):
        return mapping.speed_ratio(q) * phs_velocity(shaper, q)

    q = mapping(z0)
    for expected in actual:
        for _ in range(2):
            q = q + 0.005 * velocity(q + 0.0025 * velocity(q))
        torch.testing.assert_close(expected, q, rtol=0, atol=0)
    rk4 = rollout_phs_from_emg_ic(shaper, mapping, z0, len(u_seq))
    torch.testing.assert_close(actual, rk4, atol=2e-4, rtol=0)


@torch.no_grad()
def test_online_phs_streaming_matches_batch_and_is_causal(frozen_fields, mapping):
    shaper, model = frozen_fields
    emg = torch.randn(5, 12, generator=torch.Generator().manual_seed(10))
    output = model(emg[None], torch.tensor([len(emg)]), sample_u=False)
    z0, u_seq = output["z0"][0], output["u_mean"][0]
    q_diag = torch.tensor([1e-4, 3e-4, 0.005, 0.005, 0.005], dtype=torch.float64)
    batch = rollout_phs_closed_loop(shaper, model, mapping, z0, u_seq)
    hip = batch[:, 0] + torch.linspace(-0.02, 0.03, len(batch))
    filtered, _ = run_phs_closed_loop_ukf(shaper, model, mapping, z0, u_seq, hip, q_diag)
    future = emg.clone()
    future[3:] += 1.5

    for process_q, expected in ((None, batch), (q_diag, filtered)):
        stream = OnlinePHSStreamingFilter(shaper, model, mapping, process_q)

        def stream_step(emg_seq):
            torch.testing.assert_close(stream.reset(emg_seq[0]), mapping(z0), atol=1e-7, rtol=0)
            rows = [stream.step(frame, obs if process_q is not None else None)
                    for frame, obs in zip(emg_seq[1:], hip)]
            return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}

        original, changed = stream_step(emg), stream_step(future)
        torch.testing.assert_close(original["q"], expected, atol=math.radians(1e-3), rtol=0)
        contact = model.predict_contact_logits(mapping.inverse(expected)).sigmoid()
        torch.testing.assert_close(original["contact_probs"], contact, atol=1e-5, rtol=0)
        for key in original:
            torch.testing.assert_close(original[key][:2], changed[key][:2], atol=0, rtol=0)
        assert not torch.allclose(original["q"][2:], changed["q"][2:])


def test_unified_phs_loss_finite_and_differentiable(frozen_fields, mapping):
    shaper, model = frozen_fields
    phase = torch.linspace(0, 2 * math.pi, 25)[:-1]
    cycle = torch.stack((phase.cos(), phase.sin()), dim=-1)
    z_all5 = cycle * torch.linspace(0.75, 1.35, len(cycle))[:, None]
    with torch.no_grad():
        q_all5 = mapping(z_all5) + 0.05
        q_lvl = mapping(cycle) - 0.025
    loss = unified_phs_alignment_loss(
        model, mapping, model.autonomous_drift, partial(phs_velocity, shaper),
        z_all5, q_all5, cycle, q_lvl,
    )
    assert loss.ndim == 0 and loss.isfinite()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mapping.parameters())
    for frozen in (shaper, model):
        assert all(not p.requires_grad and p.grad is None for p in frozen.parameters())
