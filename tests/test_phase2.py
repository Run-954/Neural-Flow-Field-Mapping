import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.cebra_ukf import ResidualReadin, phase_contrastive_loss, run_augmented_ukf
from src.model import CPGFlowModel


def test_phase_contrastive_loss_and_ukf_finite() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    phase = torch.tensor([[0.99, 0.01, 0.24, 0.26, 0.49, 0.51, 0.74, 0.76, 0.0]])
    mask = torch.tensor([[True] * 8 + [False]])
    angle = 2 * torch.pi * phase
    z = torch.stack((angle.cos(), angle.sin()), dim=-1).requires_grad_()
    loss = phase_contrastive_loss(z, phase, mask)
    assert loss.isfinite() and loss > 0
    loss.backward()
    assert z.grad.isfinite().all() and z.grad.abs().sum() > 0
    assert z.grad[0, -1].eq(0).all()

    model = CPGFlowModel().eval()
    controls = torch.zeros(32, 3)
    true_z0 = torch.tensor([0.8, 0.6])
    estimated_z0 = torch.tensor([0.3, 0.9])
    true_z, predicted_z = true_z0, estimated_z0
    hip, velocity, unfiltered_hip = [], [], []
    with torch.no_grad():
        for u in controls:
            true_z = model.step(true_z, u)
            predicted_z = model.step(predicted_z, u)
            hip_t = model.readout(true_z)[0]
            hip.append(hip_t)
            velocity.append((model.readout(model.step(true_z, u))[0] - hip_t) / model.dt)
            unfiltered_hip.append(model.readout(predicted_z)[0])
        hip_obs = torch.stack(hip)
        open_rmse = (torch.stack(unfiltered_hip) - hip_obs).square().mean().sqrt()
        for vel_obs, r_diag in ((None, torch.full((1,), 1e-8)), (torch.stack(velocity), torch.full((2,), 1e-8))):
            z_filt, slow = run_augmented_ukf(
                model, estimated_z0, controls, hip_obs, vel_obs,
                torch.tensor([1e-3, 1e-3, 0.02, 0.02, 0.02]), r_diag,
            )
            assert z_filt.shape == (len(controls), 2)
            assert slow.shape == controls.shape
            assert z_filt.isfinite().all() and slow.isfinite().all()
            filtered_rmse = (model.readout(z_filt)[:, 0] - hip_obs).square().mean().sqrt()
            assert filtered_rmse < 0.5 * open_rmse


def run_smoke(mode: str, outdir: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_phase2.py", "--mode", mode, "--smoke", "--outdir", str(outdir)],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("summary.json", "best.pt", "trajectories.npz"):
        assert (outdir / name).stat().st_size > 0
    return json.loads((outdir / "summary.json").read_text(encoding="utf-8"))


def test_phase2_s001_smoke_cli(tmp_path: Path) -> None:
    summary = run_smoke("s001_ablation", tmp_path)
    for name in ("fig1_ukf_knee_trajectories.png", "fig2_ukf_metrics.png"):
        assert (tmp_path / name).stat().st_size > 0
    assert set(summary["source_runs"]) == {"0.0", "0.1"}
    best = summary["source_runs"][str(summary["best_cebra_weight"])]["test"]
    assert set(best) == {
        "autonomous", "autonomous_ukf_hip_vel", "controlled", "controlled_ukf_hip", "controlled_ukf_hip_vel"
    }
    for run in summary["source_runs"].values():
        assert run["best_epoch"] in (1, 2)
        for modes in run["test"].values():
            assert len(modes) == 6
            for metrics in modes.values():
                assert all(np.isfinite(values).all() for values in metrics.values())


def test_phase2_multisubject_smoke_cli(tmp_path: Path) -> None:
    summary = run_smoke("multisubject", tmp_path)
    subject = "S014"
    assert set(summary["test"]) == {subject}
    assert set(summary["trials"]["calibration"]) == {f"{subject}/LevelWalking/Trial{i:02d}" for i in range(3, 6)}
    assert set(summary["trials"]["calibration"]).isdisjoint(summary["trials"]["test"])
    audit = summary["test"][subject]
    checkpoint = torch.load(tmp_path / "best.pt", weights_only=True)
    adapter = ResidualReadin()
    updated = set(audit["updated_parameters"])
    assert updated
    assert updated <= {f"adapters.{subject}.{name}" for name, _ in adapter.named_parameters()}
    assert not any(name.startswith(f"adapters.{subject}.") for name in checkpoint["source"])
    adapter.load_state_dict(checkpoint["calibrated_adapters"][subject])
    emg = torch.cat((torch.zeros(1, 12), torch.eye(12)))
    assert not torch.equal(adapter(emg), emg)
    for mode in ("zero_shot", "scenario_a", "scenario_a_ukf"):
        assert set(audit[mode]) == {"LevelWalking", "RampAscent", "macro"}
        for metrics in audit[mode].values():
            assert all(np.isfinite(values).all() for values in metrics.values())
