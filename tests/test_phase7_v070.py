from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import savemat
from torch import Tensor

from src.causal_flow import CausalUnifiedHopfFlow
from src.data import CACHE_SCENES, CHANNELS, SCENES
from src.online_capstone import (
    SubjectStreamingFilter, adapt_with_dropout, fit_static_zero_offset, install_zero_offset_calibrator,
    prepare_multisubject_pool_any, subject_trc_path_any,
)
from src.unified_data import UnifiedStep
from src.unified_model import run_augmented_ukf


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("use_ukf", (False, True))
@torch.no_grad()
def test_subject_stream_matches_batch_and_cannot_see_future(use_ukf: bool) -> None:
    torch.manual_seed(7)
    subject = "S014"
    model = CausalUnifiedHopfFlow((subject,), rnn_width=8, hidden_width=8).eval()
    model.adapters[subject].mlp[-1].weight.normal_(std=0.2)
    model.calibrators[subject].weight.copy_(torch.tensor([[1.15, 0.3], [-0.2, 0.85]]))
    model.calibrators[subject].bias.copy_(torch.tensor([0.4, -0.3]))
    model.diffeo_readout.ode_net[-1].weight.normal_(std=0.05)
    emg = torch.randn(32, len(CHANNELS))
    hip = torch.randn(len(emg) - 1)
    q_diag = torch.tensor([0.001, 0.001, 0.005, 0.005, 0.005])
    r_var = 0.04
    batch = model(emg[None], torch.tensor([len(emg)]), [subject], sample_u=False)
    z = batch["z_ctrl"][0]
    if use_ukf:
        z, _ = run_augmented_ukf(
            model, batch["z0"][0], batch["u_mean"][0], hip, q_diag, r_var, subject=subject,
        )
    expected = {
        "z": z,
        "angle_std": model.decode(z, subject) if use_ukf else batch["pred_ctrl"][0],
        "contact_probs": model.predict_contact_logits(z).sigmoid(),
    }
    stream = SubjectStreamingFilter(model, q_diag if use_ukf else None, r_var, subject=subject)

    def predict(frames: Tensor, observations: Tensor) -> dict[str, Tensor]:
        z0 = stream.reset(frames[0])
        torch.testing.assert_close(z0, batch["z0"][0], atol=1e-6, rtol=0)
        inputs = observations if use_ukf else [None] * len(observations)
        rows = [stream.step(frame, obs) for frame, obs in zip(frames[1:], inputs)]
        return {key: torch.stack([row[key] for row in rows]) for key in expected}

    actual = predict(emg, hip)
    changed_emg, changed_hip = emg.clone(), hip.clone()
    changed_emg[16:] += 8.0
    changed_hip[15:] -= 4.0
    changed = predict(changed_emg, changed_hip)
    for key, reference in expected.items():
        assert (actual[key] - reference).abs().max() < 1e-4, key
        assert torch.equal(actual[key][:15], changed[key][:15]), key
    assert (actual["angle_std"][15:] - changed["angle_std"][15:]).abs().max() > 1e-4


@torch.no_grad()
def test_static_offset_uses_valid_frames_and_preserves_source_weights() -> None:
    torch.manual_seed(8)
    subject = "S014"
    model = CausalUnifiedHopfFlow(("S001", subject), rnn_width=8, hidden_width=8).eval()
    model.adapters[subject].mlp[-1].bias.fill_(0.8)
    model.calibrators[subject].bias.fill_(2.0)
    offset = torch.tensor([1.25, -0.9])
    samples = []
    for i, n_frames in enumerate((12, 20), start=1):
        emg = torch.randn(n_frames, len(CHANNELS))
        pred = model(emg[None], torch.tensor([n_frames]), sample_u=False)["pred_ctrl"][0]
        truth = pred + offset
        samples.append(UnifiedStep(
            name=f"{subject}/LevelWalking/Trial{i:02d}/Step01", subject=subject, scene="LevelWalking",
            emg=emg, emg_rect=emg.abs(), angle_std=truth, angle_deg=truth.numpy(),
            contact=torch.zeros(len(truth), 2), phase=torch.arange(n_frames) / n_frames,
        ))
    source_state = {
        key: value.clone() for key, value in model.state_dict().items()
        if not key.startswith((f"adapters.{subject}.", f"calibrators.{subject}."))
    }

    fitted = fit_static_zero_offset(model, samples)
    assert fitted.shape == (2,)
    torch.testing.assert_close(fitted, offset, atol=1e-4, rtol=0)
    install_zero_offset_calibrator(model, subject, fitted)
    assert torch.equal(model.calibrators[subject].weight, torch.eye(2))
    for sample in samples:
        pred = model(sample.emg[None], torch.tensor([len(sample.emg)]), [subject], sample_u=False)
        torch.testing.assert_close(pred["pred_ctrl"][0], sample.angle_std, atol=1e-4, rtol=0)
        assert torch.equal(model.adapters[subject](sample.emg), sample.emg)
    for key, value in source_state.items():
        assert torch.equal(model.state_dict()[key], value), key


@torch.no_grad()
def test_adapter_dropout_bypasses_both_private_modules_only_during_training() -> None:
    torch.manual_seed(9)
    subjects = ["S001", "S002"]
    model = CausalUnifiedHopfFlow(tuple(subjects), rnn_width=8, hidden_width=8)
    for subject in subjects:
        model.adapters[subject].mlp[-1].bias.fill_(0.8)
        model.calibrators[subject].bias.fill_(2.0)
    emg = torch.randn(2, 16, len(CHANNELS))
    lengths = torch.tensor([16, 14])
    shared = model(emg, lengths, sample_u=False)
    dropped = adapt_with_dropout(model, emg, lengths, subjects, adapter_dropout=1.0, sample_u=False)
    model.eval()
    adapted = adapt_with_dropout(model, emg, lengths, subjects, adapter_dropout=1.0, sample_u=False)
    for key in ("context", "pred_ctrl"):
        torch.testing.assert_close(dropped[key], shared[key], atol=1e-6, rtol=0)
        assert (adapted[key] - shared[key]).abs().max() > 0.01


def test_multisubject_pool_resolves_s021_and_normalizes_each_subject(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    subjects = ("S001", "S021")
    time = np.arange(1600)[:, None]
    channels = np.arange(1, len(CHANNELS) + 1)
    native_rows = "\n".join("\t".join([str(frame), "0"] + ["0"] * 12) for frame in range(13))
    for subject, first, scale, offset in (("S001", 1, 1, 0), ("S021", 21, 4, 80)):
        for scene in SCENES:
            directory = CACHE_SCENES.get(scene, scene)
            for trial in range(1, 6):
                name = f"Trial{trial:02d}"
                emg = scale * channels * np.sin(time / 17 + trial) + offset + (100 if trial > 3 else 0)
                motion = np.column_stack((np.arange(13), np.arange(13) * 2)) + offset
                savemat(cache / f"{subject}_{directory}_{name}.mat", {
                    "emg_raw": emg, "total_frame": [0, 79],
                    "steps": {"target_frame": [55, 67], "motion_deg": motion},
                })
                trc = (tmp_path / f"Gait120_{first:03d}_to_{first + 9:03d}" / subject
                       / "MotionCapture" / directory / "TRC" / name / "Step01.trc")
                trc.parent.mkdir(parents=True)
                trc.write_text("1\n2\n3\nFrame#\tTime\tLHEE\t\t\tLTOE\t\t\tRHEE\t\t\tRTOE\t\t\n5\n"
                               + native_rows, encoding="utf-8")

    resolved = subject_trc_path_any("S021/RampAscent/Trial05/Step01", tmp_path)
    assert resolved == tmp_path / "Gait120_021_to_030/S021/MotionCapture/SlopeAscent/TRC/Trial05/Step01.trc"
    bank, stats = prepare_multisubject_pool_any(subjects, cache=cache, gait_root=tmp_path)
    assert {split: len(samples) for split, samples in bank.items()} == {"train": 30, "valid": 10, "test": 10}
    assert all(sample.contact.shape == (12, 2) and sample.contact.all() for sample in bank["test"])
    for subject in subjects:
        train_emg = torch.cat([sample.emg for sample in bank["train"] if sample.subject == subject])
        torch.testing.assert_close(train_emg.mean(0), torch.zeros(len(CHANNELS)), atol=1e-6, rtol=0)
        torch.testing.assert_close(train_emg.std(0, correction=0), torch.ones(len(CHANNELS)), atol=1e-6, rtol=0)
    np.testing.assert_allclose(stats["angle_mean"], [46.5, 53.0])
    pooled_angles = torch.cat([sample.angle_std for sample in bank["train"]])
    torch.testing.assert_close(pooled_angles.std(0, correction=0), torch.ones(2), atol=1e-6, rtol=0)
    for sample in bank["test"]:
        np.testing.assert_allclose(sample.angle_std.numpy() * stats["angle_sd"] + stats["angle_mean"],
                                   sample.angle_deg, atol=1e-5)
