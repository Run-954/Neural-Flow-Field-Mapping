"""Run the S001 Phase 4 anchored time-warped DFORM ablations."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import torch
from torch import Tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append("C:/Users/26472/.codex/skills/nature-figure/scripts")
from user_paper_style import COLORS, configure_paper_style, save_paper_png

from src.dform_phs import (
    FINDR_ROOT, AnchoredDFORM, Field, alignment_loss, field_alignment,
    load_frozen_findr, load_phs_field, phs_velocity,
)
from src.metrics import motion_metrics, summarize_by_scene

FINDR_DIRS = {
    "LevelWalking": FINDR_ROOT / "runs/gait120_v096_s001_seed0/run/LevelWalking",
    "StairAscent": FINDR_ROOT / "runs/gait120_v096_s001_seed0_remaining_scenes/run/StairAscent",
}
PHS_ROOT = Path("D:/Projects/cebra-lfads-gait120-v100/runs/gait120_v100_reference_bridge")
PHS_DIRS = {
    "LevelWalking": PHS_ROOT / "run/LevelWalking/phs",
    "StairAscent": PHS_ROOT / "parallel/StairAscent/phs",
}
SCENE_TITLES = {"LevelWalking": "Level walking", "StairAscent": "Stair ascent"}
ABLATIONS = {
    "unanchored_dform": dict(w_anc=0.0, w_spd=0.2, use_speed_warp=False),
    "anchored_dir_only": dict(w_anc=5.0, w_spd=0.0, use_speed_warp=False),
    "anchored_timewarped": dict(w_anc=5.0, w_spd=0.2, use_speed_warp=True),
}


def fit_alignment(
    f: Field, g: Field, train: tuple[Tensor, Tensor], valid: tuple[Tensor, Tensor],
    weights: dict[str, float | bool], epochs: int, lr: float, seed: int,
) -> tuple[AnchoredDFORM, int]:
    """Fit on Trial01–03 and select the epoch by the same objective on Trial04."""
    torch.manual_seed(seed)
    model = AnchoredDFORM()
    if weights["w_anc"]:
        model.init_from_pairs(*train)
    else:
        torch.nn.init.orthogonal_(model.A)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        alignment_loss(model, f, g, *train, **weights).backward()
        with torch.no_grad():
            previous_affine = model.A.clone()
            optimizer.step()
            # Preserve the winding selected by the affine initialization.
            same_orientation = torch.linalg.det(model.A) * torch.linalg.det(previous_affine) > 0
            model.A.copy_(torch.where(same_orientation, model.A, previous_affine))
            score = alignment_loss(model, f, g, *valid, **weights).item()
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


def cycle_area(points: np.ndarray) -> float:
    """Signed shoelace area with implicit closure of one Step."""
    hip, knee = points.T
    return float((hip @ np.roll(knee, -1) - knee @ np.roll(hip, -1)) / 2)


@torch.no_grad()
def autonomous_cycle(field: Field, start: Tensor, dt: float) -> tuple[float, np.ndarray]:
    """Measure the native period from late peaks in the widest coordinate of a free orbit."""
    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        return field(torch.as_tensor(state, dtype=start.dtype)[None])[0].double().numpy()

    times = np.arange(0.0, 20.0, dt)
    result = solve_ivp(rhs, (times[0], times[-1]), start.numpy(), t_eval=times,
                       rtol=1e-6, atol=1e-7, max_step=0.05)
    tail = result.y[:, result.t >= 12].T
    coordinate = tail[:, np.ptp(tail, axis=0).argmax()]
    peaks, _ = find_peaks(coordinate, distance=round(0.35 / dt), prominence=0.02)
    start_idx, end_idx = peaks[-2:]
    return float(np.median(np.diff(peaks)) * dt), tail[start_idx:end_idx + 1]


@torch.no_grad()
def evaluate_alignment(
    model: AnchoredDFORM, f: Field, g: Field, z: Tensor, q: Tensor, center: Tensor,
    *, use_speed_warp: bool,
) -> tuple[np.ndarray, dict]:
    """Evaluate mapped angles and physical field agreement on one held-out Step."""
    q_hat, forward_cosine, inverse_cosine, residual = field_alignment(
        model, f, g, z, q, use_speed_warp=use_speed_warp,
    )
    prediction = torch.rad2deg(q_hat + center).numpy()
    truth = torch.rad2deg(q + center).numpy()
    return prediction, {
        "forward_cosine": forward_cosine.mean().item(),
        "inverse_cosine": inverse_cosine.mean().item(),
        "speed_residual_rmse_deg_s": torch.rad2deg(residual.square().mean(0).sqrt()).tolist(),
        "round_trip_max_latent": (model.inverse(q_hat) - z).norm(dim=-1).max().item(),
        "chirality_matches": bool(np.sign(cycle_area(prediction)) == np.sign(cycle_area(truth))),
        "mean_speed_ratio": model.speed_ratio(q_hat).mean().item() if use_speed_warp else 1.0,
    }


def run_scene(scene: str, epochs: int, lr: float, seed: int) -> tuple[dict, list[dict], np.ndarray]:
    """Run all ablations using frozen assets and the original disjoint Trial roles."""
    findr = load_frozen_findr(FINDR_DIRS[scene])
    steps = findr.trajectories()
    shaper, center = load_phs_field(PHS_DIRS[scene])
    f, g = findr.prior_velocity, partial(phs_velocity, shaper)
    dt = findr.config["dt_seconds"]
    pairs = {}
    for split in ("train", "valid"):
        z = torch.cat([row.latent for row in steps[split]])
        q = torch.deg2rad(torch.tensor(np.concatenate([row.truth_deg for row in steps[split]]),
                                       dtype=z.dtype)) - center
        pairs[split] = z, q

    with np.load(PHS_DIRS[scene] / "target_cycle.npz") as target:
        q_start = torch.tensor([target["target_q1"][0], target["target_q2"][0]], dtype=center.dtype)
    findr_period, _ = autonomous_cycle(f, pairs["train"][0][0], dt)
    phs_period, phs_cycle = autonomous_cycle(g, q_start, dt)
    report = {
        "findr_period_s": findr_period,
        "phs_period_s": phs_period,
        "phs_to_findr_period_ratio": phs_period / findr_period,
        "methods": {},
    }
    test_steps = steps["test"]
    plot_steps = [{
        "time_s": (row.native_frames - test_steps[0].native_frames[0]) * dt,
        "truth": row.truth_deg,
        "frozen_linear_readout": row.baseline_deg,
    } for row in test_steps]
    baseline = {row.name: motion_metrics(row.truth_deg, row.baseline_deg, fs=1 / dt) for row in test_steps}
    report["methods"]["frozen_linear_readout"] = {
        "per_step": baseline,
        "held_out_angles": summarize_by_scene([dict(scene=scene, **score) for score in baseline.values()])[scene],
        "chirality_matches": all(np.sign(cycle_area(row.baseline_deg)) == np.sign(cycle_area(row.truth_deg))
                                 for row in test_steps),
    }
    for name, weights in ABLATIONS.items():
        model, epoch = fit_alignment(f, g, pairs["train"], pairs["valid"], weights, epochs, lr, seed)
        angle_scores, field_scores = {}, {}
        for row, plot_row in zip(test_steps, plot_steps):
            q = torch.deg2rad(torch.as_tensor(row.truth_deg, dtype=row.latent.dtype)) - center
            prediction, field_scores[row.name] = evaluate_alignment(
                model, f, g, row.latent, q, center, use_speed_warp=weights["use_speed_warp"],
            )
            angle_scores[row.name] = motion_metrics(row.truth_deg, prediction, fs=1 / dt)
            plot_row[name] = prediction
        field_summary = summarize_by_scene([dict(scene=scene, **score) for score in field_scores.values()])[scene]
        field_summary["round_trip_max_latent"] = max(score["round_trip_max_latent"] for score in field_scores.values())
        field_summary["chirality_matches"] = all(score["chirality_matches"] for score in field_scores.values())
        field_summary["mean_speed_ratio"] = float(np.average(
            [field_scores[row.name]["mean_speed_ratio"] for row in test_steps],
            weights=[len(row.latent) for row in test_steps],
        ))
        report["methods"][name] = {
            "selected_epoch": epoch,
            "held_out_angles": summarize_by_scene([dict(scene=scene, **score) for score in angle_scores.values()])[scene],
            "field_alignment": field_summary,
            "per_step": {step: dict(angles=angle_scores[step], field_alignment=field_scores[step]) for step in angle_scores},
        }
    return report, plot_steps, np.rad2deg(phs_cycle + center.numpy())


def plot_results(plot_data: dict[str, tuple[list[dict], np.ndarray]], outdir: Path) -> None:
    """Render held-out native frames and the independently integrated PHS cycle."""
    configure_paper_style()
    n_scenes = len(plot_data)
    phase, phase_axes = plt.subplots(1, n_scenes, figsize=(11.0, 5.2), squeeze=False)
    traces, trace_axes = plt.subplots(2, n_scenes, figsize=(12.0, 6.2), squeeze=False, sharex="col")
    phase.subplots_adjust(left=0.12, right=0.94, bottom=0.15, top=0.81, wspace=0.34)
    traces.subplots_adjust(left=0.10, right=0.96, bottom=0.12, top=0.84, wspace=0.32, hspace=0.20)
    primary = ("anchored_timewarped", "Anchored time-warped DFORM", COLORS["primary"], "-")
    truth = ("truth", "Measured", COLORS["truth"], "-")
    phase_styles = (
        truth, ("phs", "PHS limit cycle", COLORS["tertiary"], "--"),
        ("unanchored_dform", "Unanchored DFORM", COLORS["secondary"], ":"), primary,
    )
    trace_styles = (
        truth, ("frozen_linear_readout", "Frozen 0.9.6 linear readout", COLORS["tertiary"], "--"),
        ("unanchored_dform", "Unanchored DFORM", COLORS["secondary"], "-"), primary,
    )
    for col, (scene, (steps, phs_cycle)) in enumerate(plot_data.items()):
        ax = phase_axes[0, col]
        ax.set(title=SCENE_TITLES[scene], xlabel="Hip angle (°)", ylabel="Knee flexion (°)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_box_aspect(1)
        ax.text(0, 1.04, chr(97 + col), transform=ax.transAxes, fontweight="bold", fontsize=16)
        for name, label, color, ls in phase_styles:
            paths = [phs_cycle] if name == "phs" else [step[name] for step in steps]
            for idx, path in enumerate(paths):
                hip, knee = path[:, 0], -path[:, 1]
                ax.plot(hip, knee, color=color, ls=ls, lw=2.4, label=label if idx == 0 else "_nolegend_")
                if idx == 0:
                    i = len(path) // 3
                    ax.annotate("", xy=(hip[i + 3], knee[i + 3]), xytext=(hip[i], knee[i]),
                                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8))
        for joint, axis_title in enumerate(("Hip angle (°)", "Knee flexion (°)")):
            axis = trace_axes[joint, col]
            axis.set_ylabel(axis_title)
            axis.text(0, 1.04, chr(97 + joint * n_scenes + col), transform=axis.transAxes,
                      fontweight="bold", fontsize=16)
            for name, label, color, ls in trace_styles:
                for idx, step in enumerate(steps):
                    axis.plot(step["time_s"], step[name][:, joint] * (1 - 2 * joint), color=color,
                              ls=ls, lw=2.4, label=label if idx == 0 else "_nolegend_")
        trace_axes[0, col].set_title(SCENE_TITLES[scene])
        trace_axes[1, col].set_xlabel("Time (s)")
    phase.legend(*phase_axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    traces.legend(*trace_axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    save_paper_png(phase, outdir / "fig1_dform_phase_alignment.png")
    save_paper_png(traces, outdir / "fig2_dform_trajectories.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=tuple(FINDR_DIRS), default=list(FINDR_DIRS))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("runs/v0.4.0_phase4_dform_phs"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 and not args.smoke:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)
    epochs = 5 if args.smoke else args.epochs
    summary = {"epochs": epochs, "seed": args.seed, "lr": args.lr, "smoke": args.smoke, "scenes": {}}
    plot_data = {}
    for scene in args.scenes:
        report, steps, cycle = run_scene(scene, epochs, args.lr, args.seed)
        summary["scenes"][scene] = report
        plot_data[scene] = steps, cycle
    args.outdir.mkdir(parents=True, exist_ok=True)
    with (args.outdir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    plot_results(plot_data, args.outdir)


if __name__ == "__main__":
    main()
