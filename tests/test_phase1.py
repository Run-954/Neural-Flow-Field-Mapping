import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model import CPGFlowModel


def test_model_shapes_and_autonomous_stability() -> None:
    torch.manual_seed(0)
    model = CPGFlowModel()
    with torch.no_grad():
        output = model(torch.randn(3, 17, 12), torch.tensor([13, 17, 9]))
        for field in ("pred_ctrl", "pred_auto", "z_ctrl", "z_auto"):
            assert output[field].shape == (3, 16, 2)
        for field in ("u", "u_mean", "u_logstd"):
            assert output[field].shape == (3, 16, 3)
        assert output["z0"].shape == (3, 2)
        assert output["kl"].ndim == 0
        assert all(value.isfinite().all() for value in output.values())

        states = torch.tensor([[0.2, 0.0], [1.4, -0.8]])
        for _ in range(500):
            states = model.step(states)
        radii = states.norm(dim=-1)
        assert ((0.5 <= radii) & (radii <= 1.5)).all()


def test_ou_kl_properties() -> None:
    mu = torch.full((2, 4, 3), 0.25)
    logstd = torch.full_like(mu, -0.75)
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    model = CPGFlowModel()
    assert model.ou_kl(mu, logstd, mask) >= 0
    torch.testing.assert_close(
        model.ou_kl(torch.zeros_like(mu[:, :1]), torch.zeros_like(logstd[:, :1]), mask[:, :1]),
        torch.zeros(()),
    )

    independent_prior = CPGFlowModel(ou_tau=1e-6)
    torch.testing.assert_close(
        independent_prior.ou_kl(torch.zeros_like(mu), torch.zeros_like(logstd), mask), torch.zeros(())
    )


@pytest.mark.parametrize(
    ("split_mode", "split_args", "test_splits"),
    [
        ("all5", (), ("test",)),
        ("leave_one_out", ("--split-mode", "leave_one_out"), ("test_seen", "test_unseen")),
    ],
)
def test_phase1_smoke_cli(
    tmp_path: Path, split_mode: str, split_args: tuple[str, ...], test_splits: tuple[str, ...]
) -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_phase1.py", "--smoke", "--outdir", str(tmp_path), *split_args],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for artifact in ("summary.json", "best.pt", "trajectories.npz"):
        assert (tmp_path / artifact).stat().st_size > 0
    for figure in ("fig1_trajectories", "fig2_flow_and_control"):
        assert (tmp_path / f"{figure}.png").stat().st_size > 0
        qa = json.loads((tmp_path / f"{figure}.png-qa.json").read_text(encoding="utf-8"))
        assert qa["dpi"] == 400
        assert qa["alignment_verdict"] == "PASS"
        assert qa["clipped_text"] == []

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["split_mode"] == split_mode
    assert summary["best_epoch"] in (1, 2)
    for split in test_splits:
        for mode in ("autonomous", "controlled"):
            for metrics in summary[split][mode].values():
                assert all(np.isfinite(values).all() for values in metrics.values())
    assert len(summary["u_mean"]) == 5
    for metrics in summary["u_mean"].values():
        assert all(np.isfinite(values).all() for values in metrics.values())
