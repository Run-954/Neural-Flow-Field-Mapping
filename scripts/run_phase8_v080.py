"""Evaluate one LevelWalking PHS base and shared readout per frozen backbone."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path.home() / ".codex/skills/nature-figure/scripts"))
from user_paper_style import COLORS, configure_paper_style, save_paper_png

from src.data import CHANNELS, RAW_CACHE, SCENES
from src.hopf_phs_bridge import (
    PHS_DIRS, AnchoredHopfPHSDform, Field, cycle_area, field_alignment,
    load_frozen_v050_hopf, load_phs_field, phs_velocity,
)
from src.metrics import motion_metrics, summarize_by_scene
from src.single_phs_all5 import (
    BLEND_ALPHAS, V050_CHECKPOINT, V060_CAUSAL_GRU_CHECKPOINT, OnlinePHSStreamingFilter,
    benchmark_phs_streaming_latency, load_frozen_v060_causal_gru, rollout_phs_closed_loop,
    run_phs_closed_loop_ukf, select_phs_ukf_qu, unified_phs_alignment_loss,
)
from src.unified_data import GAIT120_ROOT, UnifiedStep, contact_metrics, prepare_subject_splits, subject_groups
from src.unified_model import UKF_QU_GRID, UnifiedHopfFlow

BASE_SCENE = "LevelWalking"
NATIVE = "native_3b_readout"
DIRECT = "single_phs_direct_readout"
UKF = "phs_closedloop_ukf"
SCENE_TITLES = ("Level walking", "Ramp ascent", "Ramp descent", "Stair ascent", "Stair descent")


@dataclass
class PHSStep:
    """One step's frame-zero IC and transitions aligned to measured frames 1 through T."""

    sample: UnifiedStep
    z0: Tensor
    z_ctrl: Tensor
    z_auto: Tensor
    u_mean: Tensor
    q_truth: Tensor


@torch.no_grad()
def extract_steps(model: UnifiedHopfFlow, samples: list[UnifiedStep], center: Tensor) -> list[PHSStep]:
    """Encode whole steps for controls and use only frame-zero EMG for every IC."""
    emg = pad_sequence([sample.emg for sample in samples], batch_first=True)
    lengths = torch.tensor([len(sample.emg) for sample in samples])
    encoded, _ = model.encoder(pack_padded_sequence(emg, lengths, batch_first=True, enforce_sorted=False))
    context, _ = pad_packed_sequence(encoded, batch_first=True)
    first_context, _ = model.encoder(emg[:, :1])
    z0 = model.ic_head(first_context[:, 0])
    controls = model.u_mean(context[:, 1:])
    controlled, autonomous = [z0], [z0]
    for u in controls.unbind(dim=1):
        controlled.append(model.step(controlled[-1], u))
        autonomous.append(model.step(autonomous[-1]))
    z_ctrl = torch.stack(controlled[1:], dim=1)
    z_auto = torch.stack(autonomous[1:], dim=1)
    return [
        PHSStep(
            sample, z0[i], z_ctrl[i, :len(sample.angle_deg)], z_auto[i, :len(sample.angle_deg)],
            controls[i, :len(sample.angle_deg)], torch.deg2rad(torch.from_numpy(sample.angle_deg)) - center,
        )
        for i, sample in enumerate(samples)
    ]


def alignment_points(steps: list[PHSStep]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pool all controlled frames and the LevelWalking autonomous frames."""
    level = [step for step in steps if step.sample.scene == BASE_SCENE]
    return (
        torch.cat([step.z_ctrl for step in steps]), torch.cat([step.q_truth for step in steps]),
        torch.cat([step.z_auto for step in level]), torch.cat([step.q_truth for step in level]),
    )


def fit_mapping(
    model: UnifiedHopfFlow, g_base: Field, train: list[PHSStep], valid: list[PHSStep],
    args: argparse.Namespace,
) -> tuple[AnchoredHopfPHSDform, dict]:
    """Fit a positive-determinant mapping on Train, selecting the lowest Valid objective."""
    torch.manual_seed(args.seed)
    training, validation = alignment_points(train), alignment_points(valid)
    mapping = AnchoredHopfPHSDform()
    mapping.init_from_pairs(*training[:2])
    with torch.no_grad():
        if torch.linalg.det(mapping.A) <= 0:
            left, scale, right = torch.linalg.svd(mapping.A)
            left[:, -1] *= -1
            mapping.A.copy_((left * scale) @ right)

    optimizer = torch.optim.Adam(mapping.parameters(), lr=args.lr)
    loss = partial(
        unified_phs_alignment_loss, model, mapping, model.autonomous_drift, g_base,
        w_dir=args.w_dir, w_spd=args.w_spd, w_anc=args.w_anc, w_reg=args.w_reg,
    )
    best = {"valid_loss": float("inf")}
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        train_loss = loss(*training)
        train_loss.backward()
        with torch.no_grad():
            previous_affine = mapping.A.clone()
            optimizer.step()
            if torch.linalg.det(mapping.A) <= 0:
                mapping.A.copy_(previous_affine)
            valid_loss = loss(*validation).item()
        if valid_loss < best["valid_loss"]:
            best = {"epoch": epoch, "valid_loss": valid_loss}
            best_state = deepcopy(mapping.state_dict())
        if epoch in (1, args.epochs) or epoch % 50 == 0:
            print(f"  epoch {epoch:>3}/{args.epochs}: Train {train_loss.item():.5f}, Valid {valid_loss:.5f}", flush=True)
    mapping.load_state_dict(best_state)
    best["det_A"] = torch.linalg.det(mapping.A).item()
    return mapping.eval().requires_grad_(False), best


def score_steps(steps: list[PHSStep], metrics: list[dict]) -> dict:
    """Aggregate per-step metrics with equal weight and retain each scored step."""
    return {
        **summarize_by_scene([{"scene": step.sample.scene, **row} for step, row in zip(steps, metrics)]),
        "steps": {step.sample.name: row for step, row in zip(steps, metrics)},
    }


@torch.no_grad()
def evaluate(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, g_base: Field,
    valid: list[PHSStep], test: list[PHSStep], center: Tensor, stats: dict, args: argparse.Namespace,
) -> tuple[dict, dict, Tensor]:
    """Score all Test steps and cache the predictions needed for figures and streaming QA."""
    integrator = {"dt": model.dt, "substeps": args.substeps}
    ukf_options = {"hip_obs_std_deg": args.hip_obs_std_deg, **integrator}
    q_u, q_diag = select_phs_ukf_qu(
        shaper, model, mapping, torch.stack([step.z0 for step in valid]),
        [step.q_truth for step in valid], [step.u_mean for step in valid], **ukf_options,
    )
    print(f"  Valid selected q_u={q_u:g}", flush=True)
    z0 = torch.stack([step.z0 for step in test])
    controls = pad_sequence([step.u_mean for step in test])
    hip = pad_sequence([step.q_truth[:, 0] for step in test])
    paths = {
        alpha: rollout_phs_closed_loop(shaper, model, mapping, z0, controls, alpha_blend=alpha, **integrator)
        for alpha in BLEND_ALPHAS
    }
    paths[UKF], _ = run_phs_closed_loop_ukf(shaper, model, mapping, z0, controls, hip, q_diag, **ukf_options)

    keys = (NATIVE, DIRECT, *BLEND_ALPHAS, UKF)
    rows = {key: [] for key in keys}
    trajectories = {}
    horizon = 10
    horizon_index = model.contact_horizons.index(horizon)
    mean, sd = (torch.as_tensor(stats[key]) for key in ("angle_mean", "angle_sd"))
    for index, step in enumerate(test):
        sample = step.sample
        n_frames = len(step.q_truth)
        q_hat, forward, inverse, residual = field_alignment(
            mapping, model.autonomous_drift, g_base, step.z_ctrl, step.q_truth, use_speed_warp=True,
        )
        preds = {key: paths[key][:n_frames, index] for key in paths}
        predictions_deg = {key: torch.rad2deg(q + center).numpy() for key, q in preds.items()}
        predictions_deg[NATIVE] = (model.diffeo_readout(step.z_ctrl) * sd + mean).numpy()
        predictions_deg[DIRECT] = torch.rad2deg(q_hat + center).numpy()
        for key in keys:
            rows[key].append(motion_metrics(sample.angle_deg, predictions_deg[key], fs=1 / model.dt))
        rows[DIRECT][-1].update(
            forward_cosine=forward.mean().item(), inverse_cosine=inverse.mean().item(),
            velocity_residual_deg_s=torch.rad2deg(residual.square().sum(dim=-1).mean().sqrt()).item(),
            roundtrip_err=(mapping.inverse(q_hat) - step.z_ctrl).norm(dim=-1).max().item(),
            chirality_match=bool(np.sign(cycle_area(predictions_deg[DIRECT])) == np.sign(cycle_area(sample.angle_deg))),
        )
        logits = model.predict_contact_logits(mapping.inverse(preds[UKF]))
        contact = contact_metrics(sample.contact[horizon:].numpy(), logits[:-horizon, horizon_index].sigmoid().numpy())
        rows[UKF][-1].update(contact_100ms_f1=contact["f1"], contact_100ms_auroc=contact["auroc"])
        trajectories[sample.name] = {"degrees": predictions_deg, "q": preds, "truth_deg": sample.angle_deg}

    report = {key: score_steps(test, rows[key]) for key in (NATIVE, DIRECT, UKF)}
    report["blend_sweep"] = {str(alpha): score_steps(test, rows[alpha]) for alpha in BLEND_ALPHAS}
    report["ukf_calibration"] = {"q_u": q_u, "q_diag": q_diag.tolist()}
    return report, trajectories, q_diag


@torch.no_grad()
def verify_streaming(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    test: list[PHSStep], trajectories: dict, q_diag: Tensor, args: argparse.Namespace,
) -> dict:
    """Report per-step and global maximum angle deviations from batch predictions."""
    modes = {"emg_only": (None, 1.0), "emg_plus_ukf": (q_diag, UKF)}
    differences = {}
    for mode, (process_q, key) in modes.items():
        stream = OnlinePHSStreamingFilter(
            shaper, model, mapping, process_q,
            dt=model.dt, hip_obs_std_deg=args.hip_obs_std_deg, substeps=args.substeps,
        )
        step_differences = {}
        for step in test:
            emg, hip = step.sample.emg, step.q_truth[:, 0]
            stream.reset(emg[0])
            prediction = torch.stack([
                stream.step(frame, obs if process_q is not None else None)["q"]
                for frame, obs in zip(emg[1:], hip)
            ])
            expected = trajectories[step.sample.name]["q"][key]
            step_differences[step.sample.name] = torch.rad2deg(prediction - expected).abs().max().item()
        differences[mode] = {"max": max(step_differences.values()), "steps": step_differences}
        print(f"  {mode} streaming max Δ={differences[mode]['max']:.3g} deg", flush=True)
    return differences


def plot_blend(results: dict, outdir: Path) -> None:
    """Compare the full blending sweep and online terrain-specific knee errors."""
    fig, (sweep_ax, scene_ax) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.21, top=0.80, wspace=0.29)
    for name, color, marker in (
        ("offline_v050", COLORS["purple"], "s"), ("online_v060", COLORS["secondary"], "o"),
    ):
        report = results[name]
        rmse = np.array([report["blend_sweep"][str(a)]["macro"]["rmse_deg"] for a in BLEND_ALPHAS]
                        + [report[UKF]["macro"]["rmse_deg"]])
        for joint, style in ((1, "-"), (0, "--")):
            label = f"{name}, {'knee' if joint == 1 else 'hip'}"
            sweep_ax.plot(np.arange(6), rmse[:, joint], style, color=color, marker=marker, lw=2.1, label=label)
    sweep_ax.set(
        xticks=np.arange(6), xticklabels=("0.0", "0.25", "0.50", "0.75", "1.0", "1 + UKF"),
        xlabel=r"EMG blend $\alpha$", ylabel="Macro RMSE (°)",
    )
    sweep_ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False, fontsize=10)

    online = results["online_v060"]
    x = np.arange(len(SCENES))
    comparisons = (
        (online["blend_sweep"]["0.0"], r"Pure base PHS ($\alpha=0$)", COLORS["primary"]),
        (online["blend_sweep"]["1.0"], r"Single-PHS + EMG ($\alpha=1$)", COLORS["secondary"]),
        (online[UKF], "Single-PHS + EMG + UKF", COLORS["tertiary"]),
        (online[NATIVE], "Native 3B readout", "#878787"),
    )
    for offset, (report, label, color) in enumerate(comparisons):
        scene_ax.bar(x + 0.19 * (offset - 1.5), [report[s]["rmse_deg"][1] for s in SCENES],
                     width=0.18, label=label, color=color)
    scene_ax.set(xticks=x, xticklabels=[title.replace(" ", "\n") for title in SCENE_TITLES], ylabel="Knee RMSE (°)")
    scene_ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False, fontsize=10)
    for letter, ax in zip("ab", (sweep_ax, scene_ax)):
        ax.text(-0.09, 1.07, letter, transform=ax.transAxes, weight="bold", fontsize=16)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    save_paper_png(fig, outdir / "fig1_single_phs_all5_blend.png", dpi=400)


@torch.no_grad()
def plot_portraits(
    report: dict, trajectories: dict, g_base: Field, center: Tensor, dt: float, outdir: Path,
) -> None:
    """Show the same chronological Test step as a vector-field portrait and knee trace."""
    fig, axes = plt.subplots(2, 5, figsize=(16.8, 6.1))
    fig.subplots_adjust(left=0.068, right=0.98, bottom=0.13, top=0.81, wspace=0.39, hspace=0.48)
    curves = (
        ("truth_deg", "Measured", COLORS["truth"], "-", 3.3),
        (0.0, r"Pure base PHS ($\alpha=0$)", COLORS["primary"], "--", 1.8),
        (1.0, r"Single-PHS + EMG ($\alpha=1$)", COLORS["secondary"], "-", 1.8),
        (UKF, "Single-PHS + EMG + UKF", COLORS["tertiary"], "-", 2.0),
    )
    signs = np.array([1.0, -1.0])  # Display positive knee flexion, including field arrows.
    for column, (scene, title) in enumerate(zip(SCENES, SCENE_TITLES)):
        phase_ax, time_ax = axes[:, column]
        row = trajectories[report["representative_steps"][scene]]
        angles = {"truth_deg": row["truth_deg"], **row["degrees"]}
        shown = np.vstack([angles[key] * signs for key, *_ in curves])
        lo, hi = shown.min(axis=0), shown.max(axis=0)
        pad = np.maximum(0.075 * (hi - lo), 1.0)
        grid = torch.cartesian_prod(*[torch.linspace(a, b, 12) for a, b in zip(lo, hi)])
        native_rad = torch.deg2rad(grid * grid.new_tensor(signs)) - center
        vectors = torch.rad2deg(g_base(native_rad)).numpy() * signs
        phase_ax.quiver(*grid.numpy().T, *vectors.T, angles="xy", scale_units="xy",
                        scale=65, color="#DFDFDF", width=0.004)
        phase_ax.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]),
                     title=title, xlabel="Hip angle (°)")
        time = dt * np.arange(1, len(row["truth_deg"]) + 1)
        for key, label, color, style, width in curves:
            hip, knee = (angles[key] * signs).T
            phase_ax.plot(hip, knee, style, color=color, lw=width, label=label)
            time_ax.plot(time, knee, style, color=color, lw=width)
        time_ax.set(xlabel="Time (s)", ylim=phase_ax.get_ylim())
        for ax, letter in zip((phase_ax, time_ax), ("abcde"[column], "fghij"[column])):
            ax.text(-0.11, 1.08, letter, transform=ax.transAxes, weight="bold", fontsize=15)
            ax.tick_params(labelsize=11)
    axes[0, 0].set_ylabel("Knee flexion (°)")
    axes[1, 0].set_ylabel("Knee flexion (°)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False)
    save_paper_png(fig, outdir / "fig2_single_phs_all5_portraits.png", dpi=400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", choices=("rect_only_5ms",), default="rect_only_5ms")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--w-dir", type=float, default=1.0)
    parser.add_argument("--w-spd", type=float, default=0.2)
    parser.add_argument("--w-anc", type=float, default=10.0)
    parser.add_argument("--w-reg", type=float, default=1e-3)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("runs/v0.8.0_single_phs_all5"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.substeps < 1 or args.hip_obs_std_deg <= 0:
        parser.error("epochs, substeps and hip observation standard deviation must be positive")
    if args.smoke:
        args.epochs = 20
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = subject_groups("S001")
    bank, stats = prepare_subject_splits(groups, args.frontend)
    shaper, center = load_phs_field(PHS_DIRS[BASE_SCENE])
    g_base = partial(phs_velocity, shaper)
    args.outdir.mkdir(parents=True, exist_ok=True)
    models_dir = args.outdir / "models"
    models_dir.mkdir(exist_ok=True)
    n_warmup, n_iters = (5, 20) if args.smoke else (20, 200)
    results = {}
    for backbone, load_model in (("offline_v050", load_frozen_v050_hopf), ("online_v060", load_frozen_v060_causal_gru)):
        print(f"{backbone}: fitting one shared mapping on S001 Train", flush=True)
        model = load_model()
        steps = {key: extract_steps(model, samples, center) for key, samples in bank.items()}
        mapping, selection = fit_mapping(model, g_base, steps["train"], steps["valid"], args)
        checkpoint = models_dir / f"{backbone}_single_phs_dform.pt"
        torch.save(mapping.state_dict(), checkpoint)
        print(f"  selected epoch {selection['epoch']}, det(A)={selection['det_A']:.4f}", flush=True)
        report, trajectories, q_diag = evaluate(
            shaper, model, mapping, g_base, steps["valid"], steps["test"], center, stats, args,
        )
        results[backbone] = {**report, "mapping_selection": selection, "mapping_checkpoint": str(checkpoint)}
        if backbone == "online_v060":
            online = results[backbone]
            online["streaming_max_diff_deg"] = verify_streaming(
                shaper, model, mapping, steps["test"], trajectories, q_diag, args,
            )
            sample = steps["test"][0]
            online["streaming_latency"] = benchmark_phs_streaming_latency(
                shaper, model, mapping, sample.sample.emg, sample.q_truth[:, 0], q_diag,
                dt=model.dt, hip_obs_std_deg=args.hip_obs_std_deg, substeps=args.substeps,
                n_warmup=n_warmup, n_iters=n_iters,
            )
            representative_steps = {}
            for scene in SCENES:
                names = [step.sample.name for step in steps["test"] if step.sample.scene == scene]
                representative_steps[scene] = names[len(names) // 2]
            online["representative_steps"] = representative_steps

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    config = {
        **vars(args), "outdir": str(args.outdir), "subject": "S001", "scenes": SCENES,
        "split_trials": groups, "split_steps": {key: [s.name for s in samples] for key, samples in bank.items()},
        "emg_channels": CHANNELS, "raw_emg_fs_hz": 2000, "frame_fs_hz": 100,
        "raw_cache": str(RAW_CACHE), "motion_capture_root": str(GAIT120_ROOT),
        "preprocessing_stats": {key: value.tolist() for key, value in stats.items()},
        "base_phs_dir": str(PHS_DIRS[BASE_SCENE]), "phs_center_rad": center.tolist(),
        "backbone_checkpoints": {"offline_v050": str(V050_CHECKPOINT), "online_v060": str(V060_CAUSAL_GRU_CHECKPOINT)},
        "blend_alphas": BLEND_ALPHAS, "ukf_qu_grid": UKF_QU_GRID, "slow_tau_s": 0.30,
        "latency_warmup": n_warmup, "latency_iterations": n_iters, "latency_cpu_threads": 1,
        "latency_frontend_assumed_ms": 5.0, "contact_horizon_ms": 100,
        "motion_metric_joint_order": ["hip", "knee"], "aggregation": "equal-step mean",
    }
    summary = json.dumps({"git_commit": git_commit, "dirty": dirty, "config": config, "results": results},
                         indent=2, allow_nan=False)
    configure_paper_style()
    plot_blend(results, args.outdir)
    plot_portraits(results["online_v060"], trajectories, g_base, center, model.dt, args.outdir)
    (args.outdir / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(f"Saved summary, models and figures to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
