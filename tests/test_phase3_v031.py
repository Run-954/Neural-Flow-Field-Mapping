import numpy as np
import pytest
import torch
from scipy import io

from src.braid import NonlinearBRAID, gamma_nll
from src.data import RAW_CACHE, prepare_splits
from src.frontend_ablation import (
    FRONTENDS, corrupt_emg_batch, extract_trial_rect, prepare_frontend_splits, zero_phase_ref_envelope,
)


@pytest.mark.parametrize("frontend", FRONTENDS)
def test_frontend_alignment_on_s001_trial01(frontend: str) -> None:
    groups = {"train": ["S001/LevelWalking/Trial01"]}
    baseline, _ = prepare_splits(groups)
    bank, stats = prepare_frontend_splits(groups, frontend)
    raw = io.loadmat(RAW_CACHE / "S001_LevelWalking_Trial01.mat", simplify_cells=True)
    rect, spf = extract_trial_rect(raw["emg_raw"], stats["raw_emg_mean"], frontend)
    raw_steps = sorted(raw["steps"], key=lambda step: int(step["target_frame"][0]))
    assert len(bank["train"]) == len(baseline["train"]) == len(raw_steps)
    for sample, original, raw_step in zip(bank["train"], baseline["train"], raw_steps):
        n_frames = len(original.emg)
        assert sample.name == original.name
        assert sample.emg_rect.shape == (n_frames, 12)
        assert torch.isfinite(sample.emg_rect).all() and (sample.emg_rect >= 0).all()
        assert sample.angle_deg.shape == (n_frames - 1, 2)
        np.testing.assert_array_equal(sample.angle_deg, original.angle_deg)
        local_start = int(raw_step["target_frame"][0]) - int(raw["total_frame"][0])
        for frame in (0, n_frames - 1):
            end = (local_start + frame) * spf
            window = rect[end + np.arange(1 - spf, 1)]
            expected = (np.minimum(window, stats["rect_p999"]) / stats["rect_p95"]).mean(axis=0)
            np.testing.assert_allclose(sample.emg_rect[frame].numpy(), expected, rtol=1e-6)
        if frontend == "filtered_50ms":
            torch.testing.assert_close(sample.emg_rect, original.emg_rect, rtol=0, atol=0)
            torch.testing.assert_close(sample.emg, original.emg, rtol=0, atol=0)


def test_corruptions_preserve_padding_and_match_snr() -> None:
    lengths = torch.tensor([800, 675, 550, 425])
    mask = torch.arange(800) < lengths[:, None]
    emg = torch.rand(4, 800, 12, generator=torch.Generator().manual_seed(1)) + 0.1
    emg[~mask] = 0
    original = emg.clone()
    assert corrupt_emg_batch(emg, lengths, "clean", seed=0) is emg
    for mode, expected_snr in (("snr10", 10.0), ("snr5", 5.0)):
        corrupted = corrupt_emg_batch(emg, lengths, mode, seed=42)
        noise = corrupted[mask] - emg[mask]
        measured_snr = 10 * torch.log10(emg[mask].square().mean(dim=0) / noise.square().mean(dim=0))
        assert ((measured_snr - expected_snr).abs() <= 1.5).all()
        assert torch.count_nonzero(corrupted[~mask]) == 0
        assert torch.equal(corrupted, corrupt_emg_batch(emg, lengths, mode, seed=42))

    dropped = corrupt_emg_batch(emg, lengths, "drop2", seed=42)
    assert dropped.shape == emg.shape
    for step, original_step, length in zip(dropped, emg, lengths):
        is_dropped = (step[:length] == 0).all(dim=0)
        assert is_dropped.sum() == 2
        assert torch.equal(step[:, ~is_dropped], original_step[:, ~is_dropped])
    assert torch.count_nonzero(dropped[~mask]) == 0
    assert torch.equal(emg, original)


def test_reference_envelope_and_gamma_forward() -> None:
    emg_rect = torch.rand(64, 12, generator=torch.Generator().manual_seed(2))
    reference = zero_phase_ref_envelope(emg_rect.numpy())
    assert reference.shape == emg_rect.shape and reference.dtype == np.float32
    assert np.isfinite(reference).all() and (reference >= 0).all()

    torch.manual_seed(2)
    model = NonlinearBRAID(emg_loss_mode="gamma")
    emg_in = emg_rect.unsqueeze(0)
    previous, stage1 = model.rollout_stage1(emg_in)
    stage2 = model.rollout_stage2(emg_in, previous, stage1)
    for horizon in (2, 10):
        target = emg_in[:, horizon:]
        state1 = stage1[horizon][:, :-horizon]
        for state2 in (None, stage2[horizon][:, :-horizon]):
            drive, mean = model.predict_emg(state1, state2)
            loss = gamma_nll(target, drive, model.raw_shape)
            assert mean.shape == loss.shape == target.shape
            assert torch.isfinite(mean).all() and torch.isfinite(loss).all()
