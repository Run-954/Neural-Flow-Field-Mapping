from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from src import scaling
from src.data import RAW_CACHE, SCENES
from src.unified_data import _load_trial, _step_frames, subject_groups
from src.unified_model import UKF_QU_GRID, UnifiedHopfFlow


@pytest.mark.parametrize("subject, group", [
    ("S001", "Gait120_001_to_010"),
    ("S014", "Gait120_011_to_020"),
    ("S021", "Gait120_021_to_030"),
])
def test_contact_uses_native_trc_group(subject: str, group: str) -> None:
    trial = f"{subject}/LevelWalking/Trial01"
    name = f"{trial}/Step01"
    path = scaling.subject_trc_path_any(name)
    assert path.is_file()
    assert path.relative_to(scaling.GAIT120_ROOT).parts[0] == group
    _, _, angles = next(_step_frames(_load_trial(trial, RAW_CACHE)))
    contact = scaling.load_step_contact_any(name, len(angles))
    assert contact.shape == (len(angles), 2)
    assert set(contact.unique().tolist()) == {0.0, 1.0}


def test_pool_shares_train_angles_and_keeps_subject_emg_independent() -> None:
    subjects = ("S001", "S021")
    bank, shared = scaling.prepare_multisubject_pool(subjects)
    train_angles = np.concatenate([sample.angle_deg for sample in bank["train"]])
    np.testing.assert_allclose(shared["angle_mean"], train_angles.mean(axis=0))
    np.testing.assert_allclose(shared["angle_sd"], train_angles.std(axis=0))

    for subject in subjects:
        groups = subject_groups(subject)
        standalone, stats = scaling.prepare_subject_splits_any(groups)
        for split, pooled_steps in bank.items():
            actual = [sample for sample in pooled_steps if sample.subject == subject]
            assert [sample.name for sample in actual] == [sample.name for sample in standalone[split]]
            assert {sample.name.rsplit("/", 1)[0] for sample in actual} == set(groups[split])
            for sample, expected in zip(actual, standalone[split]):
                torch.testing.assert_close(sample.emg, expected.emg, rtol=0, atol=0)
                torch.testing.assert_close(sample.angle_std, torch.from_numpy(
                    (expected.angle_deg - shared["angle_mean"]) / shared["angle_sd"],
                ))
        train_emg = torch.cat([step.emg for step in standalone["train"]])
        torch.testing.assert_close(train_emg.mean(dim=0), torch.zeros_like(train_emg[0]), atol=1e-5, rtol=0)
        assert not np.array_equal(stats["angle_mean"], shared["angle_mean"])


@torch.no_grad()
def test_adapter_dropout_bypasses_both_modules_only_during_training() -> None:
    torch.manual_seed(7)
    model = UnifiedHopfFlow(("S001",))
    model.adapters["S001"].mlp[-1].bias.fill_(1)
    model.calibrators["S001"].bias.fill_(2)
    emg = torch.randn(2, 24, 12)
    lengths = torch.tensor([24, 20])
    subjects = ["S001", "S001"]
    shared = model(emg, lengths, ["", ""], sample_u=False)
    adapted = model(emg, lengths, subjects, sample_u=False)

    dropped = scaling.adapt_with_dropout(
        model.train(), emg, lengths, subjects, adapter_dropout=1.0, sample_u=False,
    )
    evaluated = scaling.adapt_with_dropout(
        model.eval(), emg, lengths, subjects, adapter_dropout=1.0, sample_u=False,
    )
    assert not torch.allclose(shared["z0"], adapted["z0"])
    torch.testing.assert_close(dropped["pred_ctrl"], shared["pred_ctrl"])
    torch.testing.assert_close(evaluated["pred_ctrl"], adapted["pred_ctrl"])


def test_tiny_training_and_scenario_a_freeze_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = Namespace(
        device="cpu", seed=0, frontend="rect_only_5ms", grad_steps=2, batch_size=2, eval_every=1,
        calib_epochs=2, lr=1e-3, calib_lr=3e-3, adapter_dropout=0.25, contact_weight=0.04,
        diffeo_reg=1e-3, kl_max=0.05, vel_weight=5.0, auto_weight=0.2, hip_obs_std_deg=2.0,
    )
    subjects = ("S001",)
    groups = {
        "train": ["S001/LevelWalking/Trial01"],
        "valid": ["S001/LevelWalking/Trial04"],
    }
    bank, stats = scaling.prepare_subject_splits_any(groups, args.frontend)
    selection = scaling.train_scaling_tier(1, subjects, bank["train"][:3], bank["valid"][:2], args, tmp_path)
    assert selection["best_step"] in (1, 2)
    assert np.isfinite(selection["valid_loss"])
    checkpoint = tmp_path / "models" / "source_n1.pt"
    source_state = torch.load(checkpoint, weights_only=True)

    models = []

    def capture_model(source_subjects: tuple[str, ...]) -> UnifiedHopfFlow:
        model = UnifiedHopfFlow(source_subjects)
        models.append(model)
        return model

    monkeypatch.setattr(scaling, "UnifiedHopfFlow", capture_model)
    target = "S021"
    result = scaling.evaluate_target_scenario_a(checkpoint, subjects, target, stats, args)
    model, = models
    for name, parameter in model.named_parameters():
        if name in source_state:
            assert not parameter.requires_grad
            torch.testing.assert_close(parameter, source_state[name], rtol=0, atol=0)
        else:
            assert name.startswith((f"adapters.{target}.", f"calibrators.{target}."))
            assert parameter.requires_grad
    assert torch.count_nonzero(model.calibrators[target].bias) > 0
    assert result["target_splits"]["train"] == subject_groups(target, ("LevelWalking",))["train"]
    assert result["target_splits"]["valid"] == [f"{target}/LevelWalking/Trial04"]
    assert result["target_splits"]["test"] == subject_groups(target)["test"]
    assert result["calib_level_ukf"]["ukf"]["q_u"] in UKF_QU_GRID
    for mode in ("zero_shot", "calib_level", "calib_level_ukf"):
        for region in (*SCENES, "seen_level", "unseen_4scenes", "macro"):
            rmse = np.asarray(result[mode]["kinematics"][region]["rmse_deg"])
            assert rmse.shape == (2,) and np.isfinite(rmse).all()
            for horizon in ("h0", "h10"):
                contact = result[mode]["contact"][horizon][region]
                assert 0 <= contact["f1"] <= 1
                assert 0 <= contact["auroc"] <= 1
