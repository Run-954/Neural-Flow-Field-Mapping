from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
import torch
from torch import Tensor

from src.causal_flow import CausalDilatedTCN, CausalUnifiedHopfFlow, OnlineStreamingFilter, benchmark_streaming_latency
from src.unified_data import UnifiedStep
from src.unified_model import run_augmented_ukf


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread() -> Iterator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def sample() -> UnifiedStep:
    generator = torch.Generator().manual_seed(21)
    emg = torch.randn(40, 12, generator=generator)
    angles = torch.randn(39, 2, generator=generator)
    return UnifiedStep(
        name="S001/LevelWalking/Trial05/Step01", subject="S001", scene="LevelWalking",
        emg=emg, emg_rect=emg.abs(), angle_std=angles, angle_deg=angles.numpy(),
        contact=torch.zeros(39, 2), phase=torch.arange(40) / 40,
    )


@pytest.fixture
def q_diag() -> Tensor:
    return torch.tensor([0.001, 0.001, 0.005, 0.005, 0.005])


@pytest.mark.parametrize("encoder_type", ("causal_gru", "causal_tcn", "bigru"))
@torch.no_grad()
def test_future_perturbation(encoder_type: str) -> None:
    torch.manual_seed(12)
    model = CausalUnifiedHopfFlow(encoder_type=encoder_type).eval()
    emg = torch.randn(2, 40, 12)
    lengths = torch.tensor([40, 32])
    perturbed = emg.clone()
    perturbed[:, 20:] += 5.0
    original = model(emg, lengths, sample_u=False)
    changed = model(perturbed, lengths, sample_u=False)
    for key, end in (("context", 20), ("u_mean", 19), ("z_ctrl", 19), ("pred_ctrl", 19)):
        before, after = original[key][:, :end], changed[key][:, :end]
        if encoder_type == "bigru":
            assert (after - before).abs().max().item() > 1e-6, key
        else:
            torch.testing.assert_close(before, after, atol=1e-6, rtol=0)


@torch.no_grad()
def test_tcn_streaming_context_matches_batch(sample: UnifiedStep) -> None:
    torch.manual_seed(13)
    model = CausalDilatedTCN().eval()
    history = sample.emg.new_zeros(1, model.receptive_field, 12)
    contexts = []
    for frame in sample.emg:
        context, history = model.stream_step(frame, history)
        contexts.append(context)
    batch = model(sample.emg[None])[0]
    assert model.receptive_field == 15
    assert batch.shape == (40, 128)
    assert (batch - torch.stack(contexts)).abs().max().item() < 1e-5


@pytest.mark.parametrize("encoder_type", ("causal_gru", "causal_tcn"))
@torch.no_grad()
def test_streaming_matches_batch(encoder_type: str, sample: UnifiedStep, q_diag: Tensor) -> None:
    torch.manual_seed(14)
    model = CausalUnifiedHopfFlow(encoder_type=encoder_type).eval()
    r_var = 0.04
    batch = model(sample.emg[None], torch.tensor([len(sample.emg)]), sample_u=False)
    hip = sample.angle_std[:, 0]
    z_ukf, _ = run_augmented_ukf(model, batch["z0"][0], batch["u_mean"][0], hip, q_diag, r_var)
    stream = OnlineStreamingFilter(model, q_diag, r_var)
    for observations, expected_z, expected_angles in (
        ([None] * len(hip), batch["z_ctrl"][0], batch["pred_ctrl"][0]),
        (hip, z_ukf, model.decode(z_ukf)),
    ):
        torch.testing.assert_close(stream.reset(sample.emg[0]), batch["z0"][0], atol=1e-6, rtol=0)
        rows = [stream.step(frame, obs) for frame, obs in zip(sample.emg[1:], observations)]
        for key, expected in (
            ("z", expected_z), ("angle_std", expected_angles),
            ("contact_probs", model.predict_contact_logits(expected_z).sigmoid()),
        ):
            actual = torch.stack([row[key] for row in rows])
            assert actual.shape == expected.shape
            assert (actual - expected).abs().max().item() < 1e-4, key


@torch.no_grad()
def test_pure_hopf_and_diffeo_roundtrip() -> None:
    torch.manual_seed(15)
    model = CausalUnifiedHopfFlow()
    assert not hasattr(model, "shape_net")
    z = torch.tensor([[1.0, 0.0], [0.0, 0.5]])
    expected = torch.tensor([[0.0, 2 * math.pi], [-math.pi, 1.125]])
    torch.testing.assert_close(model.autonomous_drift(z), expected)
    # Exercise a nonidentity affine and nonlinear readout.
    model.diffeo_readout.A.copy_(torch.tensor([[0.8, 0.2], [-0.1, 1.2]]))
    model.diffeo_readout.ode_net[-1].weight.normal_(std=0.05)
    assert model.diffeo_readout.roundtrip_error(torch.randn(32, 2)).item() < 1e-4


@pytest.mark.parametrize("encoder_type", ("causal_gru", "causal_tcn"))
def test_streaming_latency_is_finite(encoder_type: str, sample: UnifiedStep, q_diag: Tensor) -> None:
    torch.manual_seed(16)
    model = CausalUnifiedHopfFlow(encoder_type=encoder_type)
    results = benchmark_streaming_latency(model, sample, q_diag, 0.04, n_warmup=2, n_iters=10)
    assert set(results) == {"emg_only", "emg_plus_ukf"}
    for stats in results.values():
        assert set(stats) == {"mean_ms", "p50_ms", "p95_ms", "p99_ms"}
        assert all(math.isfinite(value) and value > 0 for value in stats.values())
        assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"]
