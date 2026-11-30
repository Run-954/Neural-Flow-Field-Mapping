from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_phase5_v050 import PALETTE, SCENE_LABELS, add_panel_labels, grouped_bars, plt
from src.data import SCENES
from src.scaling import (
    SCALING_TIERS, SOURCE_POOL_16, TARGET_SUBJECTS, evaluate_target_scenario_a,
    prepare_multisubject_pool, train_scaling_tier,
)
from src.unified_data import FRONTENDS, subject_groups
from user_paper_style import configure_paper_style, save_paper_png

MODES = {
    "zero_shot": "Zero-Shot",
    "calib_level": "Level-Calib",
    "calib_level_ukf": "Level-Calib + UKF",
}
REGIONS = (*SCENES, "seen_level", "unseen_4scenes", "macro")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Scenario A across nested source subject pools.")
    parser.add_argument("--tiers", nargs="+", type=int, choices=SCALING_TIERS, default=list(SCALING_TIERS))
    parser.add_argument("--targets", nargs="+", choices=TARGET_SUBJECTS, default=list(TARGET_SUBJECTS))
    parser.add_argument("--frontend", choices=FRONTENDS, default="rect_only_5ms")
    parser.add_argument("--grad-steps", type=int, default=1500)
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--outdir", default="runs/v0.6.1_multisubject_scaling")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.tiers, args.targets = [2, 4], ["S014"]
        args.grad_steps, args.eval_every, args.calib_epochs = 4, 2, 2
        args.workers, args.device = 1, "cpu"
    args.tiers = sorted(set(args.tiers))
    args.targets = list(dict.fromkeys(args.targets))
    return args


def train_tier(tier: int, args: argparse.Namespace, outdir: Path) -> tuple[dict, dict]:
    """Load a tier's nested source pool and keep its angle statistics with its training record."""
    subjects = SOURCE_POOL_16[:tier]
    print(f"N={tier} preparing source data for {', '.join(subjects)}", flush=True)
    bank, stats = prepare_multisubject_pool(subjects, args.frontend)
    selection = train_scaling_tier(tier, subjects, bank["train"], bank["valid"], args, outdir)
    return selection, stats


def mean_sd(values: list) -> dict:
    """Compute population SD over the listed targets or target–scene pairs."""
    return {"mean": np.mean(values, axis=0).tolist(), "std": np.std(values, axis=0).tolist()}


def summarize_targets(targets: dict[str, dict]) -> dict:
    """Summarize per-target metrics and the pooled unseen contact scores used in Fig. 1c."""
    summary = {}
    for mode in MODES:
        rows = [result[mode] for result in targets.values()]
        kinematics = {
            region: {
                metric: mean_sd([row["kinematics"][region][metric] for row in rows])
                for metric in rows[0]["kinematics"][region]
            }
            for region in REGIONS
        }
        contact = {
            horizon: {
                region: {
                    metric: mean_sd([row["contact"][horizon][region][metric] for row in rows])
                    for metric in rows[0]["contact"][horizon][region]
                }
                for region in REGIONS
            }
            for horizon in ("h0", "h10")
        }
        summary[mode] = {"kinematics": kinematics, "contact": contact}
    for horizon in ("h0", "h10"):
        summary["zero_shot"]["contact"][horizon]["unseen_target_scene_pairs"] = {
            metric: mean_sd([
                result["zero_shot"]["contact"][horizon][scene][metric]
                for result in targets.values() for scene in SCENES[1:]
            ])
            for metric in ("f1", "auroc")
        }
    return summary


def plot_scaling_law(tiers: dict[int, dict], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.16, top=0.79, wspace=0.38)
    sources = list(tiers)
    summaries = [row["scaling_summary"] for row in tiers.values()]
    for ax, (joint_index, label) in zip(axes[:2], ((1, "Knee"), (0, "Hip"))):
        for (mode, mode_label), color, marker in zip(MODES.items(), PALETTE, ("o", "s", "^")):
            rows = [summary[mode]["kinematics"]["unseen_4scenes"]["rmse_deg"] for summary in summaries]
            ax.errorbar(
                sources, [row["mean"][joint_index] for row in rows],
                yerr=[row["std"][joint_index] for row in rows], fmt=f"{marker}-",
                color=color, capsize=3, label=mode_label,
            )
        ax.set_ylabel(f"{label} RMSE (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.37, 0.96), ncol=3, frameon=False)

    for metric, label, color in (("f1", "F1", PALETTE[0]), ("auroc", "AUROC", PALETTE[1])):
        for horizon, marker, style in ((0, "o", "-"), (10, "s", "--")):
            rows = [
                summary["zero_shot"]["contact"][f"h{horizon}"]["unseen_target_scene_pairs"][metric]
                for summary in summaries
            ]
            axes[2].errorbar(
                sources, [row["mean"] for row in rows], yerr=[row["std"] for row in rows],
                fmt=f"{marker}{style}", color=color, capsize=3, label=f"{label}, {horizon * 10} ms",
            )
    axes[2].set_ylabel("Zero-shot contact score")
    fig.legend(*axes[2].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.845, 0.99), ncol=2, fontsize=10, frameon=False)
    for ax in axes:
        ax.set(xlabel="Source subjects (N)", xticks=sources)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_multisubject_scaling_law.png", dpi=400)


def plot_per_target(tiers: dict[int, dict], targets: list[str], outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.20, top=0.83, wspace=0.30)
    mode = "calib_level_ukf"
    grouped_bars(axes[0], tuple(targets), {
        f"N = {tier}": [
            row["targets"][target][mode]["kinematics"]["unseen_4scenes"]["rmse_deg"][1]
            for target in targets
        ]
        for tier, row in tiers.items()
    })
    labels = ("Level\n(Calib)", *(f"{label}\n(Unseen)" for label in SCENE_LABELS[1:]))
    grouped_bars(axes[1], labels, {
        f"N = {tier}": [
            row["scaling_summary"][mode]["kinematics"][scene]["rmse_deg"]["mean"][1]
            for scene in SCENES
        ]
        for tier, row in tiers.items()
    })
    axes[0].set_xlabel("Target subject")
    for ax in axes:
        ax.set_ylabel("Level-Calib + UKF knee RMSE (°)", fontsize=14)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.53, 0.98), ncol=len(tiers), frameon=False)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig2_scaling_per_target_breakdown.png", dpi=400)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True)
    if args.workers > 1 and args.device == "cpu" and not args.smoke:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {tier: executor.submit(train_tier, tier, args, outdir) for tier in args.tiers}
            trained = {tier: future.result() for tier, future in futures.items()}
    else:
        trained = {tier: train_tier(tier, args, outdir) for tier in args.tiers}

    results = {}
    for tier, (selection, stats) in trained.items():
        subjects = selection["source_subjects"]
        model_path = outdir / "models" / f"source_n{tier}.pt"
        targets = {}
        for target in args.targets:
            print(f"N={tier} evaluating {target} Scenario A", flush=True)
            targets[target] = evaluate_target_scenario_a(model_path, subjects, target, stats, args)
        results[tier] = {
            "training": selection,
            "checkpoint": model_path.relative_to(outdir).as_posix(),
            "source_splits": {subject: subject_groups(subject) for subject in subjects},
            "source_angle_stats": {key: values.tolist() for key, values in stats.items()},
            "targets": targets,
            "scaling_summary": summarize_targets(targets),
        }
    summary = {
        "config": vars(args),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "joints": ["hip", "knee"],
        "aggregation": "Mean ± population SD across targets unless labeled target–scene pairs",
        "contact_readout": "EMG-controlled latent states before the hip UKF update",
        "tiers": results,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    configure_paper_style()
    plot_scaling_law(results, outdir)
    plot_per_target(results, args.targets, outdir)


if __name__ == "__main__":
    main()
