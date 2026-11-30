import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from src.dform_phs import AnchoredDFORM, alignment_loss, load_phs_field, phs_velocity


def test_anchored_dform_invertibility_and_jvp() -> None:
    torch.manual_seed(0)
    model = AnchoredDFORM()
    z = torch.randn(32, 2)
    # A reflection is required when the latent and target cycles wind oppositely.
    affine = torch.tensor([[0.8, 0.2], [0.1, -0.7]])
    q = z @ affine.T + torch.tensor([0.1, -0.2])
    model.init_from_pairs(z, q)
    torch.testing.assert_close(model(z), q)
    torch.testing.assert_close(model.speed_ratio(q), torch.ones_like(q[:, :1]))
    with torch.no_grad():
        model.ode_net[-1].weight.normal_(std=0.1)
    assert (model.inverse(model(z)) - z).norm(dim=-1).max() < 1e-4

    def field(points: torch.Tensor) -> torch.Tensor:
        return torch.stack((-points[:, 1], points[:, 0]), dim=1)

    loss = alignment_loss(model, field, field, z, q)
    loss.backward()
    for parameters in ((model.A,), (model.b,), model.ode_net.parameters(), model.speed_net.parameters()):
        grads = [parameter.grad for parameter in parameters]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)
        assert any(torch.count_nonzero(grad) for grad in grads)


def test_phs_velocity_matches_original_shaper() -> None:
    phs_dir = Path("D:/Projects/cebra-lfads-gait120-v100/runs/gait120_v100_reference_bridge/run/LevelWalking/phs")
    shaper, _ = load_phs_field(phs_dir)
    q = torch.tensor([[0.0, 0.0], [0.2, -0.3], [-0.4, 0.5]], requires_grad=True)
    with torch.no_grad():
        expected = shaper(0.0, torch.cat((q, q), dim=1))[:, :2]
        assert (phs_velocity(shaper, q) - expected).abs().max() < 1e-5
    gradient, = torch.autograd.grad(phs_velocity(shaper, q).square().sum(), q)
    assert torch.isfinite(gradient).all() and gradient.norm() > 0


def test_phase4_smoke_cli(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/run_phase4.py", "--smoke", "--outdir", str(tmp_path)],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("fig1_dform_phase_alignment.png", "fig2_dform_trajectories.png"):
        assert (tmp_path / name).stat().st_size > 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["smoke"] and summary["epochs"] == 5
    assert set(summary["scenes"]) == {"LevelWalking", "StairAscent"}
    for scene in summary["scenes"].values():
        assert scene["phs_to_findr_period_ratio"] > 0
        assert set(scene["methods"]) == {
            "unanchored_dform", "anchored_dir_only", "anchored_timewarped", "frozen_linear_readout",
        }
        for name, metrics in scene["methods"].items():
            assert len(metrics["per_step"]) == 2
            assert all("/Trial05/" in step for step in metrics["per_step"])
            assert {"rmse_deg", "r2", "lag_ms", "jerk_rms_deg_s3"} <= metrics["held_out_angles"].keys()
            if name != "frozen_linear_readout":
                assert {
                    "forward_cosine", "inverse_cosine", "speed_residual_rmse_deg_s",
                    "round_trip_max_latent", "chirality_matches", "mean_speed_ratio",
                } <= metrics["field_alignment"].keys()

    def assert_finite_metrics(value: object) -> None:
        if isinstance(value, dict):
            for item in value.values():
                assert_finite_metrics(item)
        elif isinstance(value, list):
            for item in value:
                assert_finite_metrics(item)
        else:
            assert isinstance(value, (int, float)) and math.isfinite(value)

    assert_finite_metrics(summary)
