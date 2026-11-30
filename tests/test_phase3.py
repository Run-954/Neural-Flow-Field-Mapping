import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.run_phase3 import Batch, set_trainable_stage, stage_loss
from src.braid import HORIZONS, NonlinearBRAID, causal_envelope_100hz, gamma_nll
from src.data import SCENES


def test_braid_causality_and_gamma_nll() -> None:
    torch.manual_seed(0)
    model = NonlinearBRAID()
    emg = torch.rand(2, 36, 12)
    modified = emg.clone()
    modified[:, 20:] += 10
    with torch.no_grad():
        prev, x1 = model.rollout_stage1(emg)
        prev_modified, x1_modified = model.rollout_stage1(modified)
        x2 = model.rollout_stage2(emg, prev, x1)
        x2_modified = model.rollout_stage2(modified, prev_modified, x1_modified)
    assert tuple(x1) == tuple(x2) == HORIZONS
    assert torch.equal(prev[:, :20], prev_modified[:, :20])
    for h in HORIZONS:
        assert x1[h].shape == (2, 36, 3)
        assert x2[h].shape == (2, 36, 6)
        assert torch.equal(x1[h][:, :20], x1_modified[h][:, :20])
        assert torch.equal(x2[h][:, :20], x2_modified[h][:, :20])
    envelope = causal_envelope_100hz(emg[0])
    assert envelope.dtype == torch.float32 and envelope.shape == emg[0].shape
    assert (envelope >= 0).all()
    assert torch.equal(envelope[:20], causal_envelope_100hz(modified[0])[:20])

    drive = torch.randn_like(emg, requires_grad=True)
    target = emg.clone()
    target[:, 0] = 0
    loss = gamma_nll(target, drive, model.raw_shape)
    assert loss.shape == target.shape and loss.isfinite().all()
    loss.mean().backward()
    assert drive.grad.isfinite().all() and torch.count_nonzero(drive.grad)
    assert model.raw_shape.grad.isfinite().all() and torch.count_nonzero(model.raw_shape.grad)


def test_stage_freezing_isolation() -> None:
    torch.manual_seed(0)
    model = NonlinearBRAID()
    batch = Batch(torch.randn(2, 32, 12), torch.rand(2, 32, 12), torch.randn(2, 31, 2), torch.tensor([32, 25]))
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    active = set_trainable_stage(model, "stage2_emg")
    expected = {name for name in before if name.split(".")[0] in ("x2_0", "enc2", "fw2", "cy2")}
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == expected
    optimizer = torch.optim.Adam(active, lr=2e-3)
    for _ in range(2):
        optimizer.zero_grad()
        stage_loss(model, batch, "stage2_emg").backward()
        optimizer.step()
    for name, parameter in model.named_parameters():
        if name not in expected:
            assert parameter.grad is None
            assert torch.equal(parameter, before[name])
    assert not torch.equal(model.cy2[-1].weight, before["cy2.2.weight"])


def test_phase3_smoke_cli(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_phase3.py", "--emg-loss", "both", "--smoke", "--outdir", str(tmp_path)],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for artifact in (
        "summary.json", "fig1_braid_emg.png", "fig2_braid_kinematics.png",
        "best_gamma.pt", "best_envelope.pt", "trajectories_gamma.npz", "trajectories_envelope.npz",
    ):
        assert (tmp_path / artifact).stat().st_size > 0

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["epochs"] == 2
    assert set(summary["modes"]) == {"gamma", "envelope"}
    for mode, results in summary["modes"].items():
        assert set(results["validation"]) == {
            "stage1_behavior", "stage1_emg", "stage2_emg", "stage2_behavior_residual",
        }
        for selection in results["validation"].values():
            assert selection["best_epoch"] in (1, 2)
            assert np.isfinite(selection["valid_loss"])
        assert set(results["test"]) == {"h2", "h10"}
        for variants in results["test"].values():
            assert set(variants) == {"stage1", "stage1_stage2"}
            for scenes in variants.values():
                assert set(scenes) == {*SCENES, "macro"}
                for metrics in scenes.values():
                    assert {"emg_r2", "rmse_deg", "r2", "lag_ms", "jerk_rms_deg_s3"} <= metrics.keys()
                    assert ("gamma_nll" if mode == "gamma" else "envelope_rmse") in metrics
                    assert all(np.isfinite(values).all() for values in metrics.values())
