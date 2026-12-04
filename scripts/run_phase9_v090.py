from __future__ import annotations

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
matplotlib.use("Agg")

from matplotlib import pyplot as plt

from scripts.run_phase5_v050 import PALETTE, add_panel_labels, fit_ukf, grouped_bars
from src.causal_flow import CausalUnifiedHopfFlow
from src.data import CHANNELS, RAW_CACHE, SCENES
from src.hip_vs_ukf import (
    DT_S, NOISE_REPEATS, STRESS_MODES, V060_S001_CKPT, V070_N16_CKPT,
    AngleStats, DirectHipGRU, DirectHipMLP, corrupt_hip_obs, fit_direct_zero_offset,
    load_frozen_models, run_ukf_with_dropout, train_direct,
)
from src.metrics import motion_metrics, summarize_by_scene
from src.online_capstone import (
    SOURCE_POOL_16, TARGET_SUBJECTS, SubjectStreamingFilter, fit_static_zero_offset,
    install_zero_offset_calibrator, prepare_multisubject_pool_any, prepare_subject_splits_any,
)
from src.unified_data import GAIT120_ROOT, UnifiedStep, prepare_subject_splits, subject_groups
from user_paper_style import configure_paper_style, save_paper_png

METHODS = {
    "direct_hip_mlp": "Direct Hip MLP",
    "direct_hip_gru": "Direct Hip GRU",
    "emg_only": "EMG-Only (Hopf)",
    "emg_latent_ukf": "EMG + 5D Latent-UKF",
}
STRESS_LABELS = ("Clean", "Noise 5°", "300 ms Dropout", "+10° Offset")
SCENE_LABELS = ("Level", "Ramp up", "Ramp down", "Stair up", "Stair down")
WAVEFORM_STEPS = (
    "S001/StairAscent/Trial05/Step01",
    "S014/RampAscent/Trial05/Step01",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare causal hip-only and frozen EMG-based knee estimators.")
    parser.add_argument("--frontend", choices=("rect_only_5ms",), default="rect_only_5ms")
    parser.add_argument("--s001-epochs", type=int, default=600)
    parser.add_argument("--n16-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("runs/v0.9.0_direct_hip_vs_ukf"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.s001_epochs, args.n16_steps = 10, 20
    if min(args.s001_epochs, args.n16_steps, args.batch_size) < 1:
        parser.error("Training budgets and batch size must be positive")
    if not np.isfinite(args.hip_obs_std_deg) or args.hip_obs_std_deg <= 0 or args.seed < 0:
        parser.error("Hip observation SD must be positive and finite, and seed must be nonnegative")
    return args


def fit_direct_models(
    bank: dict[str, list[UnifiedStep]], *, prefix: str, steps: int, batch_size: int | None,
    seed: int, outdir: Path,
) -> tuple[dict[str, nn.Module], dict]:
    torch.manual_seed(seed)
    models = {"direct_hip_mlp": DirectHipMLP(), "direct_hip_gru": DirectHipGRU()}
    selections = {}
    for name, model in models.items():
        print(f"Training {prefix} {name}", flush=True)
        selection = train_direct(
            model, bank["train"], bank["valid"], steps=steps, batch_size=batch_size,
            seed=seed, eval_every=1 if batch_size is None else 50,
        )
        checkpoint = f"{prefix}_{name}.pt"
        torch.save(model.state_dict(), outdir / checkpoint)
        selections[name] = {**selection, "checkpoint": checkpoint}
    return models, selections


@torch.no_grad()
def evaluate(
    model: CausalUnifiedHopfFlow, direct: dict[str, nn.Module], bank: dict[str, list[UnifiedStep]],
    stats: AngleStats, args: argparse.Namespace, *, subject: str | None,
    offsets: dict[str, tuple[float, float]],
) -> tuple[dict, dict]:
    """Score native Trial05 knee against identical hip traces for all hip-consuming methods."""
    ukf, q_diag, r_var = fit_ukf(model, bank["valid"], stats, args.hip_obs_std_deg)
    emg_stream = SubjectStreamingFilter(model, None, 0.0)
    records = {mode: {name: [] for name in METHODS} for mode in STRESS_MODES}
    waveforms = {}
    hip_mean, knee_mean = stats["angle_mean"]
    hip_sd, knee_sd = stats["angle_sd"]

    for index, sample in enumerate(bank["test"]):
        truth = sample.angle_deg[:, 1]
        emg = sample.emg.to(model.raw_omega)
        emg_stream.reset(emg[0])
        emg_knee = torch.stack([emg_stream.step(frame)["angle_std"][1] for frame in emg[1:]]).numpy()
        emg_knee = emg_knee * knee_sd + knee_mean
        for mode in STRESS_MODES:
            repeat_count = NOISE_REPEATS if mode == "noise_5deg" else 1
            repeats = {name: [] for name in METHODS}
            for repeat in range(repeat_count):
                seed = np.random.SeedSequence([args.seed, repeat, int(sample.subject[1:]), index])
                hip_deg, mask = corrupt_hip_obs(sample.angle_deg[:, 0], mode, int(seed.generate_state(1)[0]))
                hip_std = torch.as_tensor((hip_deg - hip_mean) / hip_sd, dtype=torch.float32)
                predictions = {
                    "emg_only": emg_knee,
                    "emg_latent_ukf": run_ukf_with_dropout(
                        model, sample, stats, q_diag, r_var, hip_std, mask, subject=subject,
                    )[:, 1],
                }
                for name, estimator in direct.items():
                    hip_offset, knee_offset = offsets.get(name, (0.0, 0.0))
                    knee_std = estimator(hip_std[None] - hip_offset)[0].numpy() + knee_offset
                    predictions[name] = knee_std * knee_sd + knee_mean
                for name, knee in predictions.items():
                    metrics = motion_metrics(truth[:, None], knee[:, None], fs=1 / DT_S)
                    repeats[name].append({key: value[0] for key, value in metrics.items()})
                if mode == "dropout_300ms" and sample.name in WAVEFORM_STEPS:
                    waveforms[sample.name] = {
                        "truth": truth, "valid_mask": mask, **predictions,
                    }
            for name, rows in repeats.items():
                records[mode][name].append({
                    "scene": sample.scene,
                    **{key: float(np.mean([row[key] for row in rows])) for key in rows[0]},
                })

    results = {}
    for mode, methods in records.items():
        results[mode] = {}
        for name, steps in methods.items():
            per_scene = summarize_by_scene(steps)
            results[mode][name] = {
                **{scene: per_scene[scene] for scene in SCENES},
                "seen_level": per_scene[SCENES[0]],
                **{
                    region: {key: float(np.mean([per_scene[scene][key] for scene in scenes]))
                             for key in per_scene[SCENES[0]]}
                    for region, scenes in (("unseen_4scenes", SCENES[1:]), ("macro", SCENES))
                },
            }
    return {"ukf": ukf, "stress": results}, waveforms


def summarize_targets(targets: dict) -> dict:
    """Aggregate each noise-averaged metric with equal target weight and population SD."""
    def mean_std(values: list[float]) -> dict[str, float]:
        return {"mean": float(np.mean(values)), "std": float(np.std(values))}

    first = next(iter(targets.values()))["stress"]
    return {
        mode: {
            name: {
                region: {
                    key: mean_std([row["stress"][mode][name][region][key] for row in targets.values()])
                    for key in metrics
                }
                for region, metrics in regions.items()
            }
            for name, regions in methods.items()
        }
        for mode, methods in first.items()
    }


def plot_results(bench_a: dict, bench_b: dict, waveforms: dict, outdir: Path) -> None:
    configure_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.13, top=0.78, wspace=0.30)
    grouped_bars(axes[0], STRESS_LABELS, {
        label: [bench_a[mode][key]["macro"]["rmse_deg"] for mode in STRESS_MODES]
        for key, label in METHODS.items()
    })
    grouped_bars(axes[1], STRESS_LABELS, {
        label: [bench_b[mode][key]["unseen_4scenes"]["rmse_deg"]["mean"] for mode in STRESS_MODES]
        for key, label in METHODS.items()
    })
    axes[0].set(title="S001 · Five-scene macro", ylabel="Knee RMSE (°)")
    axes[1].set(title="Four unseen subjects · Four unseen terrains", ylabel="Knee RMSE (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_v090_hip_vs_ukf_stress.png", dpi=400)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.10, top=0.86, wspace=0.30, hspace=0.45)
    grouped_bars(axes[0, 0], SCENE_LABELS, {
        label: [bench_a["clean"][key][scene]["rmse_deg"] for scene in SCENES]
        for key, label in METHODS.items()
    })
    grouped_bars(axes[0, 1], SCENE_LABELS, {
        label: [bench_b["clean"][key][scene]["rmse_deg"]["mean"] for scene in SCENES]
        for key, label in METHODS.items()
    })
    axes[0, 0].set(title="S001 · Clean hip", ylabel="Knee RMSE (°)")
    axes[0, 1].set(title="Four unseen subjects · Clean hip", ylabel="Knee RMSE (°)")
    for ax, name, title in zip(axes[1], WAVEFORM_STEPS, ("S001 · Stair ascent", "S014 · Ramp ascent")):
        step = waveforms[name]
        time_s = (np.arange(len(step["truth"])) + 1) * DT_S
        outage = np.flatnonzero(~step["valid_mask"])
        start_s, end_s = time_s[outage[0]], time_s[outage[-1]] + DT_S
        ax.axvspan(start_s, end_s, facecolor="#D9D9D9", alpha=0.65, linewidth=0)
        ax.plot(time_s, -step["truth"], color="#222222", linewidth=1.9, label="Measured knee")
        for key, color, linestyle in zip(METHODS, PALETTE, (":", "--", "-.", "-")):
            ax.plot(time_s, -step[key], color=color, linestyle=linestyle, linewidth=1.8, label=METHODS[key])
        ax.set(title=title, xlabel="Time within step (s)", ylabel="Knee flexion (°)",
               xlim=(max(time_s[0], start_s - 0.15), min(time_s[-1], end_s + 0.15)))
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig2_v090_dropout_and_scenes.png", dpi=400)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    s001, n16 = load_frozen_models()
    outdir = args.outdir.resolve()
    if not outdir.is_relative_to(ROOT):
        raise ValueError(f"Output directory must be inside {ROOT}, got {outdir}")
    outdir.mkdir(parents=True, exist_ok=False)
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT))

    s001_groups = subject_groups("S001")
    bank, stats = prepare_subject_splits(s001_groups, args.frontend)
    direct, selection = fit_direct_models(
        bank, prefix="s001", steps=args.s001_epochs, batch_size=None, seed=args.seed, outdir=outdir,
    )
    bench_a, waveforms = evaluate(s001, direct, bank, stats, args, subject=None, offsets={})
    bench_a.update(selection=selection, splits=s001_groups, angle_stats={key: val.tolist()
                   for key, val in stats.items() if key.startswith("angle_")},
                   step_counts={split: len(steps) for split, steps in bank.items()})

    print("Preparing the 16 source subjects", flush=True)
    pool, shared_stats = prepare_multisubject_pool_any(SOURCE_POOL_16, args.frontend)
    direct, selection = fit_direct_models(
        pool, prefix="n16", steps=args.n16_steps, batch_size=args.batch_size, seed=args.seed, outdir=outdir,
    )
    source_level_hip_mean = float(torch.cat([
        step.angle_std[:, 0] for step in pool["train"] if step.scene == SCENES[0]
    ]).mean())
    targets = {}
    for subject in TARGET_SUBJECTS:
        print(f"Evaluating {subject}", flush=True)
        groups = subject_groups(subject, (SCENES[0],))
        groups["test"] = subject_groups(subject)["test"]
        bank, _ = prepare_subject_splits_any(groups, args.frontend, angle_stats=shared_stats)
        model = deepcopy(n16)
        emg_offset = fit_static_zero_offset(model, bank["train"])
        install_zero_offset_calibrator(model, subject, emg_offset)
        model.eval().requires_grad_(False)
        offsets = {
            name: fit_direct_zero_offset(estimator, bank["train"], source_level_hip_mean)
            for name, estimator in direct.items()
        }
        result, curves = evaluate(model, direct, bank, shared_stats, args, subject=subject, offsets=offsets)
        waveforms.update(curves)
        targets[subject] = {
            **result, "splits": groups, "step_counts": {split: len(steps) for split, steps in bank.items()},
            "emg_offsets_std": dict(zip(("hip_output", "knee_output"), emg_offset.tolist())),
            "direct_offsets_std": {
                name: dict(zip(("hip_input_subtract", "knee_output_add"), offset)) for name, offset in offsets.items()
            },
        }

    across_targets = summarize_targets(targets)
    summary = {
        "config": {**vars(args), "outdir": str(outdir), "dt_s": DT_S, "noise_repeats": NOISE_REPEATS,
                   "lr": 3e-3, "velocity_loss_weight": 0.5, "n16_eval_every": 50, "torch": torch.__version__},
        "git_commit": git_commit, "dirty": dirty,
        "raw_cache": str(RAW_CACHE), "gait120_root": str(GAIT120_ROOT), "emg_channels": CHANNELS,
        "checkpoints": {"bench_a": str(V060_S001_CKPT), "bench_b": str(V070_N16_CKPT)},
        "metric_aggregation": "Equal noise repeats within step, equal steps within scene, equal scenes "
                              "within region, equal targets with population SD",
        "bench_a": bench_a,
        "bench_b": {
            "source_splits": {subject: subject_groups(subject) for subject in SOURCE_POOL_16},
            "source_step_counts": {split: len(steps) for split, steps in pool.items()},
            "shared_angle_stats": {key: value.tolist() for key, value in shared_stats.items()},
            "source_level_hip_mean_std": source_level_hip_mean,
            "selection": selection, "targets": targets, "across_targets": across_targets,
        },
        "dropout_waveforms": {
            name: {key: values.tolist() for key, values in step.items()} for name, step in waveforms.items()
        },
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(bench_a["stress"], across_targets, waveforms, outdir)


if __name__ == "__main__":
    main()
