from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
from scripts.run_phase5_v050 import (
    PALETTE, FlowBatch, Trajectories, add_panel_labels, fit_epochs, fit_ukf, flow_batch,
    grouped_bars, kinematic_loss, predict_flow, step_mse,
)
from matplotlib import pyplot as plt
from scripts.run_phase6_v060 import FRONTEND_LATENCY_MS
from src.causal_flow import CausalUnifiedHopfFlow
from src.data import SCENES
from src.online_capstone import (
    SOURCE_POOL_16, TARGET_SUBJECTS, SubjectStreamingFilter, adapt_with_dropout, fit_static_zero_offset,
    install_zero_offset_calibrator, prepare_multisubject_pool_any, prepare_subject_splits_any,
    stream_evaluate_target,
)
from src.unified_data import FRONTENDS, UnifiedStep, subject_groups
from src.unified_model import CONTACT_HORIZONS, UKF_QU_GRID, contact_prediction_loss, run_augmented_ukf
from user_paper_style import COLORS, configure_paper_style, save_paper_png

MODES = {
    "online_zero_shot": "Online Zero-Shot",
    "online_zero_offset": "Online Zero-Offset",
    "online_zero_offset_ukf": "Online Zero-Offset + UKF",
    "online_full_calib_ukf": "Online Full-Calib + UKF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the multi-subject online causal Hopf flow.")
    parser.add_argument("--n-sources", type=int, choices=range(1, len(SOURCE_POOL_16) + 1), default=16)
    parser.add_argument("--targets", nargs="+", choices=TARGET_SUBJECTS, default=list(TARGET_SUBJECTS))
    parser.add_argument("--frontend", choices=FRONTENDS, default="rect_only_5ms")
    parser.add_argument("--grad-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--calib-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--calib-lr", type=float, default=3e-3)
    parser.add_argument("--adapter-dropout", type=float, default=0.25)
    parser.add_argument("--contact-weight", type=float, default=0.04)
    parser.add_argument("--diffeo-reg", type=float, default=1e-3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="runs/v0.7.0_online_capstone")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.n_sources, args.targets, args.grad_steps, args.eval_every, args.calib_epochs = 2, ["S014"], 4, 2, 2
    return args


def train_source(
    subjects: tuple[str, ...], bank: dict[str, list[UnifiedStep]], args: argparse.Namespace, checkpoint: Path,
) -> tuple[CausalUnifiedHopfFlow, dict[str, float | int]]:
    """Fit one CPU causal GRU and restore the minimum fixed-KL validation loss."""
    model = CausalUnifiedHopfFlow(subjects, encoder_type="causal_gru")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    device = model.raw_omega.device
    train_samples = bank["train"]
    batch_size = min(args.batch_size, len(train_samples))
    valid = flow_batch(bank["valid"], device)

    def objective(batch: FlowBatch, kl_weight: float) -> Tensor:
        output = adapt_with_dropout(
            model, batch.emg, batch.lengths, batch.subjects,
            adapter_dropout=args.adapter_dropout, sample_u=model.training,
        )
        z_ctrl = output["z_ctrl"]
        return (
            kinematic_loss(output, batch, args.vel_weight)
            + args.auto_weight * step_mse(output["pred_auto"] - batch.angles, batch.mask)
            + kl_weight * output["kl"]
            + args.diffeo_reg * model.diffeo_readout.deformation_energy(z_ctrl[batch.mask])
            + args.contact_weight * contact_prediction_loss(model.predict_contact_logits(z_ctrl), batch.contact, batch.mask)
        )

    best_loss = float("inf")
    for step in range(1, args.grad_steps + 1):
        model.train()
        batch = flow_batch(rng.sample(train_samples, batch_size), device)
        optimizer.zero_grad()
        objective(batch, args.kl_max * (1 - 0.99 ** (step / 2))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.grad_steps:
            model.eval()
            with torch.no_grad():
                valid_loss = objective(valid, args.kl_max).item()
            if valid_loss < best_loss:
                best_loss, best_step = valid_loss, step
                best_state = deepcopy(model.state_dict())
            print(f"Source step={step}/{args.grad_steps} valid={valid_loss:.6f} best_step={best_step}", flush=True)
    torch.save(best_state, checkpoint)
    model.load_state_dict(best_state)
    return model, {"best_step": best_step, "valid_loss": best_loss}


def fit_full_calibration(
    model: CausalUnifiedHopfFlow, target: str, bank: dict[str, list[UnifiedStep]], args: argparse.Namespace,
) -> dict[str, float | int]:
    """Fit a fresh read-in and affine on Level Train and select on Level Valid."""
    model.add_subject(target)
    parameters = model.freeze_for_subject_calibration(target)
    train, valid = (flow_batch(bank[split], model.raw_omega.device) for split in ("train", "valid"))
    adapter, calibrator = model.adapters[target], model.calibrators[target]
    optimizer = torch.optim.Adam(parameters, lr=args.calib_lr)

    def objective(is_training: bool, _epoch: int) -> Tensor:
        batch = train if is_training else valid
        return (
            kinematic_loss(predict_flow(model, batch), batch, args.vel_weight)
            + 0.05 * calibrator.identity_penalty()
            + 0.01 * sum(parameter.square().sum() for parameter in adapter.parameters())
        )

    return fit_epochs(f"{target} full_calib", model, optimizer, args.calib_epochs, objective)


@torch.no_grad()
def verify_streaming(
    model: CausalUnifiedHopfFlow, target: str, samples: list[UnifiedStep], trajectories: Trajectories,
    stats: dict, q_diag: Tensor, r_var: float, *, frontend_ms: float, smoke: bool,
) -> dict:
    """Compare Trial05 against batch UKF and time individual single-thread CPU updates."""
    batch = flow_batch(samples, model.raw_omega.device)
    output = predict_flow(model, batch)
    max_diff_deg = 0.0
    for i, sample in enumerate(samples):
        hip = sample.angle_std[:, 0]
        z, _ = run_augmented_ukf(
            model, output["z0"][i], output["u_mean"][i, :len(hip)], hip, q_diag, r_var, subject=target,
        )
        batch_deg = model.decode(z, target).numpy() * stats["angle_sd"] + stats["angle_mean"]
        max_diff_deg = max(max_diff_deg, float(np.abs(batch_deg - trajectories[sample.name]["pred_deg"]).max()))

    sample = samples[0]
    stream = SubjectStreamingFilter(model, q_diag, r_var, subject=target)
    elapsed_ms = []
    warmup, n_frames = (2, 10) if smoke else (20, 200)
    for i in range(warmup + n_frames):
        frame = 1 + i % (len(sample.emg) - 1)
        if frame == 1:
            stream.reset(sample.emg[0])
        emg_t, hip_t = sample.emg[frame], sample.angle_std[frame - 1, 0]
        start = perf_counter()
        stream.step(emg_t, hip_t)
        elapsed_ms.append((perf_counter() - start) * 1000)
    elapsed_ms = elapsed_ms[warmup:]
    mean_ms = float(np.mean(elapsed_ms))
    return {
        "streaming_max_diff_deg": max_diff_deg,
        "latency": {
            "n_frames": n_frames, "mean_ms": mean_ms, "frontend_plus_mean_ms": frontend_ms + mean_ms,
            **{f"p{p}_ms": float(np.percentile(elapsed_ms, p)) for p in (50, 95, 99)},
        },
    }


def evaluate_target(
    source: CausalUnifiedHopfFlow, target: str, stats: dict, args: argparse.Namespace,
) -> tuple[dict, dict[str, Trajectories]]:
    """Evaluate four modes on held-out Trial05 with calibration restricted to level trials."""
    model = deepcopy(source).eval()
    torch.manual_seed(args.seed)
    groups = subject_groups(target, (SCENES[0],))
    groups["test"] = subject_groups(target)["test"]
    bank, emg_stats = prepare_subject_splits_any(groups, args.frontend, angle_stats=stats)
    test = bank["test"]
    results, trajectories = {}, {}

    def evaluate(mode: str, subject: str | None, q_diag: Tensor | None = None, r_var: float = 0.0) -> None:
        results[mode], trajectories[mode] = stream_evaluate_target(
            model, test, stats, subject=subject, q_diag=q_diag, r_var=r_var,
        )

    evaluate("online_zero_shot", None)
    offset_std = fit_static_zero_offset(model, bank["train"])
    install_zero_offset_calibrator(model, target, offset_std)
    evaluate("online_zero_offset", target)
    ukf, q_diag, r_var = fit_ukf(model, bank["valid"], stats, args.hip_obs_std_deg)
    mode = "online_zero_offset_ukf"
    evaluate(mode, target, q_diag, r_var)
    results[mode].update(ukf=ukf, **verify_streaming(
        model, target, test, trajectories[mode], stats, q_diag, r_var,
        frontend_ms=FRONTEND_LATENCY_MS[args.frontend], smoke=args.smoke,
    ))

    calibration = fit_full_calibration(model, target, bank, args)
    ukf, q_diag, r_var = fit_ukf(model, bank["valid"], stats, args.hip_obs_std_deg)
    evaluate("online_full_calib_ukf", target, q_diag, r_var)
    results["online_full_calib_ukf"].update(ukf=ukf, calibration=calibration)
    return {
        **results, "splits": groups,
        "step_counts": {split: len(samples) for split, samples in bank.items()},
        "emg_stats": {key: value.tolist() for key, value in emg_stats.items() if not key.startswith("angle_")},
        "offset_std": offset_std.tolist(), "offset_deg": (offset_std.numpy() * stats["angle_sd"]).tolist(),
    }, trajectories


def summarize_targets(targets: dict[str, dict]) -> dict:
    """Report equal-subject means and population standard deviations for every metric."""
    def mean_std(values: list) -> dict:
        return {"mean": np.mean(values, axis=0).tolist(), "std": np.std(values, axis=0).tolist()}

    summary = {}
    for mode in MODES:
        rows = [result[mode] for result in targets.values()]
        summary[mode] = {
            "kinematics": {
                region: {key: mean_std([row["kinematics"][region][key] for row in rows]) for key in metrics}
                for region, metrics in rows[0]["kinematics"].items()
            },
            "contact": {
                horizon: {
                    region: {key: mean_std([row["contact"][horizon][region][key] for row in rows]) for key in metrics}
                    for region, metrics in regions.items()
                }
                for horizon, regions in rows[0]["contact"].items()
            },
        }
    return summary


def plot_accuracy(targets: dict, summary: dict, outdir: Path) -> None:
    """Show held-out knee error by subject and by scene alongside contact AUROC."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    fig.subplots_adjust(left=0.075, right=0.92, bottom=0.19, top=0.80, wspace=0.30)
    grouped_bars(axes[0], (*targets, "Mean"), {
        label: [result[mode]["kinematics"]["unseen_4scenes"]["rmse_deg"][1] for result in targets.values()]
        + [summary[mode]["kinematics"]["unseen_4scenes"]["rmse_deg"]["mean"][1]]
        for mode, label in MODES.items()
    })
    grouped_bars(axes[1], ("Level\n(Calib)", "Ramp up\n(Unseen)", "Ramp down\n(Unseen)",
                           "Stair up\n(Unseen)", "Stair down\n(Unseen)"), {
        label: [summary[mode]["kinematics"][scene]["rmse_deg"]["mean"][1] for scene in SCENES]
        for mode, label in MODES.items()
    })
    contact_ax = axes[1].twinx()
    contact_ax.plot(
        range(len(SCENES)), [summary["online_zero_shot"]["contact"]["h10"][scene]["auroc"]["mean"] for scene in SCENES],
        "o--", color="#333333", label="Zero-shot contact, 100 ms", linewidth=1.4, markersize=4,
    )
    contact_ax.set(ylabel="Contact AUROC", ylim=(0, 1.02))
    axes[0].set(xlabel="Target subject", title="Four unseen terrains")
    axes[1].set(title="Performance by scene")
    for ax in axes:
        ax.set_ylabel("Knee RMSE (°)")
        ax.tick_params(axis="x", labelsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    contact_handles, contact_labels = contact_ax.get_legend_handles_labels()
    fig.legend(handles + contact_handles, labels + contact_labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False, fontsize=10)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_online_capstone_targets.png", dpi=400, exclude_axes=(contact_ax,))


def plot_waveforms(trajectories: dict[str, dict[str, Trajectories]], dt: float, outdir: Path) -> None:
    """Plot native Step01 knee flexion for the two specified subjects and terrains."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.10, top=0.85, wspace=0.26, hspace=0.46)
    curves = (
        ("online_zero_shot", PALETTE[0], "--"),
        ("online_zero_offset_ukf", PALETTE[2], "-"),
        ("online_full_calib_ukf", PALETTE[3], "-."),
    )
    handles, labels = [], []
    for row, target in enumerate(("S014", "S020")):
        for col, (scene, title) in enumerate((("RampAscent", "Ramp ascent"), ("StairAscent", "Stair ascent"))):
            ax = axes[row, col]
            ax.set(xlabel="Time within step (s)", ylabel="Knee flexion (°)", title=f"{target} · {title}")
            if target in trajectories:
                key = f"{target}/{scene}/Trial05/Step01"
                steps = trajectories[target]
                truth = steps["online_zero_shot"][key]["truth_deg"]
                time_s = np.arange(1, len(truth) + 1) * dt
                ax.plot(time_s, -truth[:, 1], color=COLORS["truth"], linewidth=2.4, label="Measured")
                for mode, color, style in curves:
                    ax.plot(time_s, -steps[mode][key]["pred_deg"][:, 1], style, color=color,
                            linewidth=1.7, label=MODES[mode])
                handles, labels = ax.get_legend_handles_labels()
            else:
                ax.set(xticks=[], yticks=[])
                ax.text(0.5, 0.5, "Target outside this run", transform=ax.transAxes, ha="center", va="center")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig2_online_s014_s020_waveforms.png", dpi=400)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    outdir = Path(args.outdir)
    (outdir / "models").mkdir(parents=True)
    configure_paper_style()

    subjects = SOURCE_POOL_16[:args.n_sources]
    print(f"Preparing {len(subjects)} source subjects", flush=True)
    bank, stats = prepare_multisubject_pool_any(subjects, args.frontend)
    checkpoint = outdir / "models" / f"online_causal_n{len(subjects)}.pt"
    model, selection = train_source(subjects, bank, args, checkpoint)
    targets, trajectories = {}, {}
    for target in args.targets:
        print(f"Evaluating {target} online", flush=True)
        targets[target], trajectories[target] = evaluate_target(model, target, stats, args)
    across_targets = summarize_targets(targets)
    plot_accuracy(targets, across_targets, outdir)
    plot_waveforms(trajectories, model.dt, outdir)
    np.savez_compressed(outdir / "trajectories.npz", **{
        f"{mode}/{name}/{field}": data for modes in trajectories.values() for mode, steps in modes.items()
        for name, fields in steps.items() for field, data in fields.items()
    })
    summary = {
        "config": {**vars(args), "encoder_type": model.encoder_type, "dt_s": model.dt, "cpu_threads": 1,
                   "frontend_latency_ms": FRONTEND_LATENCY_MS[args.frontend],
                   "contact_horizons": CONTACT_HORIZONS, "ukf_qu_grid": UKF_QU_GRID},
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "joints": ["hip", "knee"], "source_subjects": subjects,
        "source_splits": {subject: subject_groups(subject) for subject in subjects},
        "source_step_counts": {split: len(samples) for split, samples in bank.items()},
        "source_angle_stats": {key: value.tolist() for key, value in stats.items()},
        "source_checkpoint": checkpoint.relative_to(outdir).as_posix(), "source_selection": selection,
        "targets": targets, "across_targets": across_targets,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
