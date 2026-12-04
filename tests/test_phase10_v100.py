from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import src.cross_dataset as cross
from src.cross_dataset import CrossDatasetHopfFlow, CrossDatasetStreamingFilter, contact_event_phase_loss, load_gait9_pool
from src.unified_model import run_augmented_ukf


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_cross_dataset_readin_and_strict_causality() -> None:
    torch.manual_seed(10)
    model = CrossDatasetHopfFlow(("S001", "Lv"), adapter_dropout=1.0).eval()
    assert model.encoder.input_size == 32
    assert model.encoder.hidden_size == 128
    assert not model.encoder.bidirectional
    emg = torch.randn(2, 24, 14)
    lengths = torch.tensor([22, 24])
    subjects, datasets = ["S001", "Lv"], ["gait120", "gait9"]
    modified = emg.clone()
    modified[:, 12:] += 7
    modified[0, :, 12:] += 10  # The Gait120 projection ignores channel padding.
    original = model(emg, lengths, subjects, dataset=datasets, sample_u=False)
    changed = model(modified, lengths, subjects, dataset=datasets, sample_u=False)
    for key in ("z_ctrl", "pred_ctrl", "u_mean"):
        torch.testing.assert_close(original[key][:, :11], changed[key][:, :11], rtol=0, atol=0)
    assert not torch.allclose(original["pred_ctrl"][:, 11:20], changed["pred_ctrl"][:, 11:20])
    for index, dataset in enumerate(datasets):
        channels = cross.DATASET_CHANNELS[dataset]
        separate = model(emg[index:index + 1, :, :channels], lengths[index:index + 1],
                         [subjects[index]], dataset=dataset, sample_u=False)
        torch.testing.assert_close(original["pred_ctrl"][index], separate["pred_ctrl"][0])
    with torch.no_grad():
        model.adapters["Lv"].mlp[-1].bias.fill_(0.7)
        model.calibrators["Lv"].bias.fill_(1.3)
        model.train()
        dropped = model(emg, lengths, subjects, dataset=datasets, sample_u=False)
        shared = model(emg, lengths, dataset=datasets, sample_u=False)
        torch.testing.assert_close(dropped["z_ctrl"], shared["z_ctrl"])
        torch.testing.assert_close(dropped["pred_ctrl"], shared["pred_ctrl"])
        model.eval()
        private = model(emg, lengths, subjects, dataset=datasets, sample_u=False)
        assert not torch.allclose(private["z_ctrl"][1], shared["z_ctrl"][1])
        assert not torch.allclose(private["pred_ctrl"][1], shared["pred_ctrl"][1])


def test_contact_event_phase_loss_detects_hs_and_to_and_differentiates() -> None:
    contact = torch.tensor([[[1., 0.], [0., 1.], [1., 1.], [1., 0.], [0., 1.]]])
    mask = torch.tensor([[True, True, True, True, False]])
    z = torch.tensor([[[0., 1.], [0., 2.], [-1., 1.], [1., 1.], [-1., 0.]]], requires_grad=True)
    toe_off = torch.tensor([0., 2.], requires_grad=True)
    loss = contact_event_phase_loss(z, contact, mask, toe_off)
    torch.testing.assert_close(loss, torch.tensor(1 - 0.5 / np.sqrt(2), dtype=torch.float32))
    loss.backward()
    assert z.grad[0, 1].norm() > 0 and z.grad[0, 3].norm() > 0
    assert torch.count_nonzero(z.grad[0, [0, 2, 4]]) == 0
    assert toe_off.grad.norm() > 0

    perfect = torch.tensor([[[0., 1.], [2., 0.], [-1., 1.], [0., 3.], [-1., 0.]]])
    assert contact_event_phase_loss(perfect, contact, mask, toe_off).item() == 0
    assert contact_event_phase_loss(z, contact * 0, mask, toe_off).item() == 0
    only_hs = torch.tensor([[True, True, False, False, False]])
    assert contact_event_phase_loss(z, contact, only_hs, toe_off).item() == 1


def test_gait9_loader_aligns_sign_and_real_grf_contact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    aligned_path, normalized_path = tmp_path / "DataAligned.mat", tmp_path / "DataNormalized.mat"
    monkeypatch.setattr(cross, "GAIT9_ALIGNED", aligned_path)
    monkeypatch.setattr(cross, "GAIT9_NORMALIZED", normalized_path)
    n_joint, n_grf = 500, 625
    n_emg = n_joint * 20
    joint_frames = np.arange(n_joint)
    hip = 8 + joint_frames * 0.1
    knee = 25 + joint_frames * 0.2
    angles = np.zeros((18, n_joint))
    angles[[0, 6]] = np.deg2rad(np.stack((hip, knee)))
    emg = np.random.default_rng(10).normal(size=(15, n_emg))
    emg[14] = np.nan
    grf = np.zeros((2, n_grf))
    grf[0, :38] = 120
    grf[1, :35] = 600
    grf[1, 35:55] = 20  # Above 15 N but below the relative right-foot threshold.
    grf[1, 55:75] = 60
    starts = np.arange(1, 422, 70)
    ends = starts + 59
    with h5py.File(aligned_path, "w") as aligned, h5py.File(normalized_path, "w") as norm:
        for mode, condition in (("treadmill", "S2x0"), ("slope", "ascent")):
            group = aligned.create_group(f"DataAligned/Lv/{mode}")
            group["Jointangle"] = angles
            group["GRF"] = grf
            group["EMG"] = emg if mode == "treadmill" else emg[:, ::2]
            boundary = norm.create_group(f"DataNormalized/Lv/R/{mode}/{condition}/GRF")
            boundary["start"], boundary["end"] = starts, ends

    stats = {"angle_mean": np.array([7.0, -5.0]), "angle_sd": np.array([3.0, 4.0])}
    normalization = {}
    pool = load_gait9_pool(stats, subjects=("Lv",), normalization=normalization)
    assert [len(pool[split]) for split in cross.SPLITS] == [4, 1, 2]
    first = pool["train"][0]
    assert first.emg.shape == (60, 14) and first.name == "Lv/treadmill/S2x0/Step001"
    expected_angles = np.stack((hip[:60], -knee[:60]), axis=-1)
    np.testing.assert_allclose(first.angle_deg, expected_angles)
    np.testing.assert_allclose(first.angle_std, (expected_angles - stats["angle_mean"]) / stats["angle_sd"],
                               atol=1e-6)
    grf_indices = np.rint(np.arange(60) * (n_grf / n_joint)).astype(int)
    np.testing.assert_array_equal(first.contact, (grf[:, grf_indices].T > [15, 48]).astype(float))
    fitted = normalization["Lv"]
    indices = np.maximum(np.arange(60)[:, None] * 20 + np.arange(-19, 1), 0)
    causal = (np.minimum(np.abs(emg[:14, indices].transpose(1, 2, 0) - fitted["raw_emg_mean"]),
                         fitted["rect_p999"]) / fitted["rect_p95"]).mean(axis=1)
    np.testing.assert_allclose(first.emg, (np.log1p(causal) - fitted["emg_mean"]) / fitted["emg_sd"],
                               atol=1e-6)
    with h5py.File(aligned_path, "r+") as aligned:
        aligned["DataAligned/Lv/treadmill/EMG"][:14, 280 * 20:] = 1e6
    changed_stats = {}
    changed = load_gait9_pool(stats, subjects=("Lv",), normalization=changed_stats)
    for key, value in fitted.items():
        np.testing.assert_array_equal(value, changed_stats["Lv"][key])
    torch.testing.assert_close(first.emg, changed["train"][0].emg)


@torch.no_grad()
def test_cross_dataset_streaming_matches_batch() -> None:
    torch.manual_seed(11)
    model = CrossDatasetHopfFlow(("S014", "Lv")).eval()
    q_diag = torch.tensor([0.001, 0.002, 0.005, 0.005, 0.005])
    r_var = 0.04
    for dataset, subject in (("gait120", "S014"), ("gait9", "Lv")):
        model.adapters[subject].mlp[-1].weight.normal_(std=0.1)
        model.calibrators[subject].bias.normal_(std=0.25)
        emg = torch.randn(16, cross.DATASET_CHANNELS[dataset])
        hip = torch.randn(15)
        batch = model(emg[None], torch.tensor([16]), [subject], dataset=dataset, sample_u=False)
        for use_ukf in (False, True):
            stream = CrossDatasetStreamingFilter(
                model, q_diag if use_ukf else None, r_var, dataset=dataset, subject=subject,
            )
            z0 = stream.reset(emg[0])
            torch.testing.assert_close(z0, batch["z0"][0])
            observations = hip if use_ukf else [None] * len(hip)
            rows = [stream.step(frame, obs) for frame, obs in zip(emg[1:], observations)]
            z = batch["z_ctrl"][0]
            if use_ukf:
                assert stream.state.shape == (5,) and stream.state.dtype == torch.float64
                z, _ = run_augmented_ukf(model, batch["z0"][0], batch["u_mean"][0],
                                         hip, q_diag, r_var, subject=subject)
            torch.testing.assert_close(torch.stack([row["z"] for row in rows]), z, atol=1e-5, rtol=0)
            torch.testing.assert_close(torch.stack([row["angle_std"] for row in rows]), model.decode(z, subject),
                                       atol=1e-5, rtol=0)
            torch.testing.assert_close(torch.stack([row["contact_probs"] for row in rows]),
                                       model.predict_contact_logits(z).sigmoid())
