"""Evaluate the frozen S001 unified Hopf flow against two physical PHS fields."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch
from torch import Tensor, nn
from torch.func import jvp
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append("C:/Users/26472/.codex/skills/nature-figure/scripts")
from user_paper_style import COLORS, configure_paper_style, save_paper_png

from src.hopf_phs_bridge import (
    PHS_DIRS, V050_CHECKPOINT, AnchoredHopfPHSDform, BridgeMapping, Field,
    ReadoutRadWrapper, SceneEffectiveField, alignment_loss, cycle_area,
    field_alignment, load_frozen_v050_hopf, load_phs_field, phs_velocity,
    rollout_phs_from_emg_ic,
)
from src.metrics import motion_metrics
from src.unified_data import FRONTENDS, UnifiedStep, prepare_subject_splits, subject_groups
from src.unified_model import UnifiedHopfFlow

NATIVE = "native_3b_readout"
AUTO = "dform_auto_to_phs"
CTRL = "dform_ctrl_to_phs"
ROLLOUT = "phs_ic_rollout"
SCENE_TITLES = {"LevelWalking": "Level walking", "StairAscent": "Stair ascent"}


@dataclass
class BridgeStep:
    """Latent state, controls and frame-two-aligned truth for one native 100 Hz step."""

    name: str
    z0: Tensor
    z_ctrl: Tensor
    z_auto: Tensor
    u_mean: Tensor
    q_truth: Tensor
    angle_deg: np.ndarray


@torch.no_grad()
def extract_steps(model: UnifiedHopfFlow, samples: list[UnifiedStep], center: Tensor) -> list[BridgeStep]:
    """Extract native trajectories and infer rollout ICs from a separate one-frame input."""
    lengths = torch.tensor([len(sample.emg) for sample in samples])
    emg = pad_sequence([sample.emg for sample in samples], batch_first=True)
    output = model(emg, lengths, sample_u=False)
    # The training encoder is bidirectional, so a full-step context would leak future EMG.
    first_context, _ = model.encoder(emg[:, :1])
    initial_states = model.ic_head(first_context[:, 0])
    steps = []
    for i, sample in enumerate(samples):
        n_frames = len(sample.angle_deg)
        q_truth = torch.deg2rad(torch.from_numpy(sample.angle_deg)) - center
        steps.append(BridgeStep(
            sample.name, initial_states[i], output["z_ctrl"][i, :n_frames], output["z_auto"][i, :n_frames],
            output["u_mean"][i, :n_frames], q_truth, sample.angle_deg,
        ))
    return steps


def fit_mapping(
    f: Field, g: Field, train: tuple[Tensor, Tensor], valid: tuple[Tensor, Tensor],
    epochs: int, lr: float, seed: int,
) -> tuple[AnchoredHopfPHSDform, int]:
    """Fit on Train frames and select the epoch by the same objective on Valid."""
    torch.manual_seed(seed)
    mapping = AnchoredHopfPHSDform()
    mapping.init_from_pairs(*train)
    orientation = torch.linalg.det(mapping.A.detach()).sign()
    optimizer = torch.optim.Adam(mapping.parameters(), lr=lr)
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        alignment_loss(mapping, f, g, *train).backward()
        with torch.no_grad():
            previous_affine = mapping.A.clone()
            optimizer.step()
            # Reject any affine update that changes the Train anchor's orientation.
            same_orientation = torch.linalg.det(mapping.A) * orientation > 0
            mapping.A.copy_(torch.where(same_orientation, mapping.A, previous_affine))
            score = alignment_loss(mapping, f, g, *valid).item()
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(mapping.state_dict())
    mapping.load_state_dict(best_state)
    return mapping.eval().requires_grad_(False), best_epoch


def score_prediction(
    mapping: BridgeMapping, z: Tensor, prediction: Tensor, alignment: tuple[Tensor, Tensor, Tensor, Tensor],
    step: BridgeStep, center: Tensor, dt: float,
) -> tuple[np.ndarray, dict]:
    """Summarize one step with RMS velocity-vector magnitude and max latent roundtrip error."""
    q_hat, forward, inverse, residual = alignment
    pred_deg = torch.rad2deg(prediction + center).numpy()
    return pred_deg, {
        "forward_cosine": forward.mean().item(),
        "inverse_cosine": inverse.mean().item(),
        "velocity_residual_deg_s": torch.rad2deg(residual.square().sum(dim=-1).mean().sqrt()).item(),
        "roundtrip_err": (mapping.inverse(q_hat) - z).norm(dim=-1).max().item(),
        "chirality_match": bool(np.sign(cycle_area(pred_deg)) == np.sign(cycle_area(step.angle_deg))),
        **motion_metrics(step.angle_deg, pred_deg, fs=1 / dt),
    }


def score_rollout(
    shaper: nn.Module, mapping: BridgeMapping, f: Field, g: Field,
    step: BridgeStep, center: Tensor, dt: float, *, use_speed_warp: bool,
) -> tuple[np.ndarray, dict]:
    """Score the integrated PHS path and field agreement along that path and measured positions."""
    q = rollout_phs_from_emg_ic(
        shaper, mapping, step.z0, len(step.q_truth), dt=dt, use_speed_warp=use_speed_warp,
    )
    z = mapping.inverse(q)
    alignment = field_alignment(
        mapping, f, g, z, step.q_truth, use_speed_warp=use_speed_warp,
    )
    return score_prediction(mapping, z, q, alignment, step, center, dt)


def summarize_steps(rows: dict[str, dict]) -> dict:
    """Average metrics equally over steps, including the fraction matching chirality."""
    first = next(iter(rows.values()))
    return {
        **{key: np.mean([row[key] for row in rows.values()], axis=0).tolist() for key in first},
        "steps": rows,
    }


@torch.no_grad()
def evaluate_scene(
    steps: list[BridgeStep], hopf: UnifiedHopfFlow, shaper: nn.Module, center: Tensor,
    g: Field, effective: SceneEffectiveField, mappings: dict[str, BridgeMapping],
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate Test steps and retain native-sign source arrays and representative field arrows."""
    dt = hopf.dt
    rows = {mode: {} for mode in (*mappings, "timewarped", "unwarped")}
    arrays = {}
    for step in steps:
        prefix = step.name
        arrays.update({
            f"{prefix}/{key}": value for key, value in {
                "truth_deg": step.angle_deg, "q_truth": step.q_truth.numpy(), "z0": step.z0.numpy(),
                "z_ctrl": step.z_ctrl.numpy(), "z_auto": step.z_auto.numpy(), "u_mean": step.u_mean.numpy(),
                "time_s": dt * np.arange(1, len(step.q_truth) + 1),
            }.items()
        })
        for mode, mapping in mappings.items():
            f, z = (hopf.autonomous_drift, step.z_auto) if mode == AUTO else (effective, step.z_ctrl)
            alignment = field_alignment(mapping, f, g, z, step.q_truth, use_speed_warp=mode != NATIVE)
            prediction, rows[mode][prefix] = score_prediction(mapping, z, alignment[0], alignment, step, center, dt)
            arrays[f"{prefix}/{mode}"] = prediction
        for variant in ("timewarped", "unwarped"):
            prediction, rows[variant][prefix] = score_rollout(
                shaper, mappings[CTRL], effective, g, step, center, dt, use_speed_warp=variant == "timewarped",
            )
            arrays[f"{prefix}/{ROLLOUT}/{variant}"] = prediction

    # Use the middle chronological Test step for both phase and time panels.
    representative = steps[len(steps) // 2]
    prefix = representative.name
    z = representative.z_ctrl
    indices = torch.arange(0, len(z), max(1, len(z) // 18))
    q, pushed = jvp(mappings[CTRL].forward, (z[indices],), (effective(z[indices]),))
    arrays[f"{prefix}/hopf_quiver_deg"] = torch.rad2deg(q + center).numpy()
    arrays[f"{prefix}/hopf_quiver_deg_s"] = torch.rad2deg(pushed).numpy()
    paths = np.concatenate([
        arrays[f"{prefix}/{key}"] for key in ("truth_deg", CTRL, f"{ROLLOUT}/timewarped")
    ])
    limits_deg = np.stack((paths.min(axis=0), paths.max(axis=0)))
    grid = torch.cartesian_prod(*(torch.linspace(lo, hi, 14) for lo, hi in limits_deg.T))
    arrays[f"{prefix}/phs_quiver_deg"] = grid.numpy()
    arrays[f"{prefix}/phs_quiver_deg_s"] = torch.rad2deg(g(torch.deg2rad(grid) - center)).numpy()
    return {
        **{mode: summarize_steps(rows[mode]) for mode in mappings},
        ROLLOUT: {variant: summarize_steps(rows[variant]) for variant in ("timewarped", "unwarped")},
        "representative_step": prefix,
    }, arrays


def plot_phase_portraits(report: dict, arrays: dict[str, np.ndarray], outdir: Path) -> None:
    """Plot representative Test phase portraits and native 100 Hz knee traces."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.15, top=0.94, wspace=0.28, hspace=0.39)
    trace_styles = (
        ("truth_deg", "Measured", COLORS["truth"], "-"),
        (NATIVE, "Native 3B Readout", COLORS["primary"], "--"),
        (CTRL, "DFORM Ctrl→PHS", COLORS["secondary"], "-"),
        (f"{ROLLOUT}/timewarped", "PHS Rollout from EMG z0", COLORS["tertiary"], "-."),
    )
    for (scene, scene_report), (phase, trace) in zip(report.items(), axes):
        prefix = scene_report["representative_step"]
        for field, color, width, zorder in (
            ("phs", "#D1D1D1", 0.0025, 1), ("hopf", COLORS["secondary"], 0.004, 4),
        ):
            position = arrays[f"{prefix}/{field}_quiver_deg"]
            velocity = arrays[f"{prefix}/{field}_quiver_deg_s"]
            phase.quiver(position[:, 0], -position[:, 1], velocity[:, 0], -velocity[:, 1],
                         angles="xy", scale_units="xy", scale=70, color=color, width=width, zorder=zorder)
        for key, label, color, linestyle in trace_styles:
            path = arrays[f"{prefix}/{key}"]
            trace.plot(arrays[f"{prefix}/time_s"], -path[:, 1], label=label, color=color, ls=linestyle, lw=2)
            if key != NATIVE:
                phase.plot(path[:, 0], -path[:, 1], color=color, ls=linestyle, lw=2, zorder=3)
        phase.set(title=SCENE_TITLES[scene], xlabel="Hip angle (°)", ylabel="Knee flexion (°)")
        trace.set(title=SCENE_TITLES[scene], xlabel="Time (s)", ylabel="Knee flexion (°)")
    phase_handles = [
        plt.Line2D([], [], color="#B9B9B9", marker=r"$\rightarrow$", ls="none", ms=15, label="PHS field"),
        plt.Line2D([], [], color=COLORS["secondary"], marker=r"$\rightarrow$", ls="none", ms=15, label="Pushed Hopf field"),
    ]
    fig.legend(handles=[*axes[0, 1].lines, *phase_handles], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.017))
    export_figure(fig, axes, outdir / "fig1_hopf_phs_phase_portraits.png")


def plot_metrics(report: dict, outdir: Path) -> None:
    """Compare equal-step Test field alignment and joint RMSE across both scenes."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.28, top=0.83, wspace=0.34)
    methods = (NATIVE, AUTO, CTRL)
    labels = ("Native\n3B", "DFORM\nAuto→PHS", "DFORM\nCtrl→PHS", "EMG Init\nWarped", "EMG Init\nUnwarped")
    scene_colors = (COLORS["primary"], COLORS["secondary"])
    for scene_idx, ((scene, metrics), color) in enumerate(zip(report.items(), scene_colors)):
        rmse = [metrics[key]["rmse_deg"] for key in methods]
        rmse.extend(metrics[ROLLOUT][variant]["rmse_deg"] for variant in ("timewarped", "unwarped"))
        panels = (
            [[metrics[key][metric] for metric in ("forward_cosine", "inverse_cosine")] for key in methods],
            [[metrics[key]["velocity_residual_deg_s"]] for key in methods],
            rmse,
        )
        for axis, values in zip(axes, panels):
            x = np.arange(len(values))
            values = np.asarray(values)
            n_series = values.shape[1]
            width = 0.8 / (n_series * len(report))
            for i in range(n_series):
                offset = (scene_idx * n_series + i) * width - 0.4 + width / 2
                axis.bar(x + offset, values[:, i], width, color=color, edgecolor=color,
                         hatch="" if i == 0 else "///", alpha=1.0 if i == 0 else 0.55)
            axis.set_xticks(x, labels[:len(values)], fontsize=9)
    axes[0].set(ylabel="Cosine similarity", title="Forward / inverse")
    axes[0].set_ylim(min(-0.05, axes[0].get_ylim()[0]), 1.05)
    axes[1].set(ylabel="Velocity residual (°/s)", title="Forward residual")
    axes[2].set(ylabel="RMSE (°)", title="Hip / knee")
    scene_handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=SCENE_TITLES[scene])
                     for scene, color in zip(report, scene_colors)]
    hatch_handle = plt.Rectangle((0, 0), 1, 1, facecolor="#E0E0E0", edgecolor="#888888", hatch="///",
                                 label="Inverse / knee")
    fig.legend(handles=[*scene_handles, hatch_handle], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.018))
    export_figure(fig, axes, outdir / "fig2_hopf_phs_metrics_summary.png")


def export_figure(fig: plt.Figure, axes: np.ndarray, path: Path) -> None:
    """Label comparable panels and run the shared 400 dpi PNG layout audit."""
    for label, axis in zip("abcd", axes.flat):
        axis.text(-0.13, 1.08, label, transform=axis.transAxes, weight="bold", fontsize=15)
    save_paper_png(fig, path, dpi=400)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(V050_CHECKPOINT))
    parser.add_argument("--frontend", choices=FRONTENDS, default="rect_only_5ms")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="runs/v0.6.2_hopf_phs_bridge")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 5

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    outdir = Path(args.outdir)
    (outdir / "models").mkdir(parents=True, exist_ok=True)
    groups = subject_groups("S001")
    bank, stats = prepare_subject_splits(groups, args.frontend)
    hopf = load_frozen_v050_hopf(Path(args.checkpoint))
    report, arrays = {}, {}
    for scene, phs_dir in PHS_DIRS.items():
        shaper, center = load_phs_field(phs_dir)
        g = partial(phs_velocity, shaper)
        steps = {
            split: extract_steps(hopf, [sample for sample in bank[split] if sample.scene == scene], center)
            for split in ("train", "valid")
        }
        paired_q = {split: torch.cat([step.q_truth for step in samples]) for split, samples in steps.items()}
        effective = SceneEffectiveField(
            hopf, torch.cat([step.z_ctrl for step in steps["train"]]),
            torch.cat([step.u_mean for step in steps["train"]]),
        )
        mappings: dict[str, BridgeMapping] = {NATIVE: ReadoutRadWrapper(
            hopf, torch.from_numpy(stats["angle_mean"]), torch.from_numpy(stats["angle_sd"]), center,
        )}
        selection = {}
        for mode, field, latent in ((AUTO, hopf.autonomous_drift, "z_auto"), (CTRL, effective, "z_ctrl")):
            train, valid = (
                (torch.cat([getattr(step, latent) for step in steps[split]]), paired_q[split])
                for split in ("train", "valid")
            )
            mapping, best_epoch = fit_mapping(field, g, train, valid, args.epochs, args.lr, args.seed)
            mappings[mode] = mapping
            selection[mode] = best_epoch
            torch.save(mapping.state_dict(), outdir / "models" / f"dform_{scene}_{latent[2:]}_to_phs.pt")
            print(f"{scene} {mode}: selected epoch {best_epoch}/{args.epochs}", flush=True)
        test_steps = extract_steps(hopf, [sample for sample in bank["test"] if sample.scene == scene], center)
        report[scene], scene_arrays = evaluate_scene(test_steps, hopf, shaper, center, g, effective, mappings)
        report[scene]["best_epoch"] = selection
        arrays.update(scene_arrays)
        arrays[f"{scene}/effective_field_coef"] = effective.coef.numpy()

    configure_paper_style()
    plot_phase_portraits(report, arrays, outdir)
    plot_metrics(report, outdir)
    np.savez_compressed(outdir / "bridge_outputs.npz", **arrays)
    summary = {"config": vars(args), "splits": groups, "joints": ["hip", "knee"], "scenes": report}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
