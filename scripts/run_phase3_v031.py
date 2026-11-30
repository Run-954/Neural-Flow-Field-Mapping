from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.lines import Line2D
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_phase3 import Batch, EVAL_HORIZONS, fit, make_batch, target_slices
from src.braid import HORIZONS, NonlinearBRAID, gamma_nll
from src.data import CHANNELS, SCENES, StepSample
from src.frontend_ablation import (
    CORRUPTIONS, FRONTENDS, corrupt_emg_batch, prepare_frontend_splits, zero_phase_ref_envelope,
)
from src.metrics import motion_metrics, summarize_by_scene

# run_phase3 configures the noninteractive backend and imports the saved paper style.
import matplotlib.pyplot as plt
from user_paper_style import COLORS, configure_paper_style, save_paper_png

VARIANTS = ("stage1", "stage1_stage2")
VARIANT_LABELS = ("Stage 1", "Stage 1+2")
FRONTEND_LABELS = dict(zip(FRONTENDS, ("Filtered", "Rectified", "10 Hz HP + rect.")))
FRONTEND_DELAYS = dict(zip(FRONTENDS, (50.5, 5, 8)))


def emg_r2(truth: Tensor, mean: Tensor) -> float:
    """Return the mean channel R² for one aligned [time, channels] step."""
    residual = (mean - truth).square().sum(dim=0)
    total = (truth - truth.mean(dim=0)).square().sum(dim=0)
    return (1 - residual / total).mean().item()


@torch.no_grad()
def evaluate(
    model: NonlinearBRAID, samples: list[StepSample], stats: dict, noise_seeds: int,
) -> tuple[dict, dict[int, dict[str, dict[str, np.ndarray]]]]:
    """Score corrupted inputs against matched clean targets at 20 and 100 ms."""
    device = model.x1_0.device
    batch = make_batch(samples, "gamma")
    emg_in, lengths = batch.emg_in.to(device), batch.lengths.to(device)
    # Filter the whole clean step before selecting the forecast target frames.
    references = [torch.from_numpy(zero_phase_ref_envelope(sample.emg_rect.numpy())).to(device)
                  for sample in samples]
    targets = [sample.emg_rect.to(device) for sample in samples]
    scores = {f"h{h}": {} for h in EVAL_HORIZONS}
    trajectories: dict[int, dict[str, dict[str, np.ndarray]]] = {h: {} for h in EVAL_HORIZONS}
    for condition in CORRUPTIONS:
        records = {h: {variant: [] for variant in VARIANTS} for h in EVAL_HORIZONS}
        for seed in range(1 if condition == "clean" else noise_seeds):
            corrupted = corrupt_emg_batch(emg_in, lengths, condition, seed)
            x1_prev, x1 = model.rollout_stage1(corrupted)
            x2 = model.rollout_stage2(corrupted, x1_prev, x1)
            for h in EVAL_HORIZONS:
                _, emg_target, angle_target = target_slices(h)
                for i, (sample, target, reference) in enumerate(zip(samples, targets, references)):
                    n_frames = len(target) - h
                    state1, state2 = x1[h][i, :n_frames], x2[h][i, :n_frames]
                    emg_true, ref_env = target[emg_target], reference[emg_target]
                    angle_true = sample.angle_deg[angle_target]
                    angle1 = model.cz1(state1)
                    if condition == "clean":
                        step = trajectories[h][sample.name] = {
                            "time_s": np.arange(h, h + n_frames) * model.dt,
                            "emg_rect": emg_true.cpu().numpy(),
                            "ref_env": ref_env.cpu().numpy(),
                            "angle_truth_deg": angle_true,
                        }
                    for variant, state, angle in (
                        ("stage1", None, angle1),
                        ("stage1_stage2", state2, angle1 + model.cz2_res(state2)),
                    ):
                        drive, mean = model.predict_emg(state1, state)
                        angle_deg = angle.cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
                        records[h][variant].append({
                            "scene": sample.scene,
                            "gamma_nll": gamma_nll(emg_true, drive, model.raw_shape).mean().item(),
                            "raw_emg_r2": emg_r2(emg_true, mean),
                            "ref_env_r2": emg_r2(ref_env, mean),
                            **motion_metrics(angle_true, angle_deg),
                        })
                        if condition == "clean":
                            step[f"emg_{variant}"] = mean.cpu().numpy()
                            step[f"angle_{variant}_deg"] = angle_deg

        for h, variants in records.items():
            scores[f"h{h}"][condition] = {}
            for variant, rows in variants.items():
                # Every step contributes once per seed, then every scene gets equal macro weight.
                by_scene = summarize_by_scene(rows)
                by_scene["macro"] = {
                    key: np.mean([by_scene[scene][key] for scene in SCENES], axis=0).tolist()
                    for key in by_scene["macro"]
                }
                scores[f"h{h}"][condition][variant] = by_scene
    return scores, trajectories


def plot_results(results: dict, best_frontend: str, step: dict[str, np.ndarray], outdir: Path) -> None:
    """Render the clean 100 ms comparison and the matched robustness curves."""
    configure_paper_style()
    macros = {
        frontend: {condition: {variant: scenes["macro"] for variant, scenes in variants.items()}
                   for condition, variants in result["test"]["h10"].items()}
        for frontend, result in results.items()
    }
    metrics = (("ref_env_r2", "EMG vs. 5 Hz reference (R²)"), ("rmse_deg", "Knee RMSE (deg)"))
    stage_colors = (COLORS["secondary"], COLORS["primary"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    positions = np.arange(len(results))
    for ax, (key, ylabel) in zip(axes, metrics):
        for offset, variant, label, color in zip((-0.18, 0.18), VARIANTS, VARIANT_LABELS, stage_colors):
            values = [conditions["clean"][variant][key] for conditions in macros.values()]
            ax.bar(positions + offset, np.asarray(values) if key == "ref_env_r2" else np.asarray(values)[:, 1],
                   width=0.36, color=color, label=label)
        ax.set_xticks(positions, [f"{FRONTEND_LABELS[f]}\n{FRONTEND_DELAYS[f]} ms" for f in results])
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.37, 0.99),
               ncol=2, frameon=False)
    channel = CHANNELS.index("VL")
    for field, label, color, style, width in (
        ("emg_rect", "Rectified EMG", COLORS["truth"], "-", 1.4),
        ("ref_env", "5 Hz Ref Envelope", "#4D4D4D", "-", 2.8),
        ("emg_stage1", VARIANT_LABELS[0], stage_colors[0], "--", 2.0),
        ("emg_stage1_stage2", VARIANT_LABELS[1], stage_colors[1], "-", 2.0),
    ):
        axes[2].plot(step["time_s"], step[field][:, channel], style, color=color, lw=width, label=label)
    axes[2].set(xlabel="Time within step (s)", ylabel="Scaled VL EMG", title=FRONTEND_LABELS[best_frontend])
    axes[2].legend(loc="upper right", fontsize=10, frameon=False)
    for label, ax in zip("abc", axes):
        ax.text(0, 1.03, label, transform=ax.transAxes, fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.17, top=0.84, wspace=0.38)
    save_paper_png(fig, outdir / "fig1_frontend_and_100ms.png")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    frontend_colors = dict(zip(FRONTENDS, (COLORS["primary"], COLORS["secondary"], COLORS["tertiary"])))
    for panel, ax, (key, ylabel) in zip("ab", axes, metrics):
        for frontend, conditions in macros.items():
            for variant, style in zip(VARIANTS, ("--", "-")):
                values = np.asarray([conditions[condition][variant][key] for condition in CORRUPTIONS])
                ax.plot(range(len(CORRUPTIONS)), values if key == "ref_env_r2" else values[:, 1],
                        style, lw=2.2, marker="o", color=frontend_colors[frontend])
        ax.set_xticks(range(len(CORRUPTIONS)), ("Clean", "SNR 10 dB", "SNR 5 dB", "2-Ch Drop"))
        ax.set_ylabel(ylabel)
        ax.text(0, 1.03, panel, transform=ax.transAxes, fontsize=16, fontweight="bold")
    legend = [Line2D([], [], color=frontend_colors[f], lw=2.2, label=FRONTEND_LABELS[f]) for f in results]
    legend.extend(Line2D([], [], color="#4D4D4D", lw=2.2, ls=style, label=label)
                  for style, label in zip(("--", "-"), VARIANT_LABELS))
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=len(legend), frameon=False)
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.12, top=0.84, wspace=0.27)
    save_paper_png(fig, outdir / "fig2_noise_robustness.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare causal frontends and test input robustness for Gamma BRAID.")
    parser.add_argument("--frontends", nargs="+", choices=FRONTENDS, default=list(FRONTENDS))
    parser.add_argument("--n1", type=int, default=3)
    parser.add_argument("--n2", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-seeds", type=int, default=5)
    parser.add_argument("--outdir", default="runs/v0.3.1_braid_frontend_noise")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.noise_seeds = 2, 1
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    torch.set_num_threads(1)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    groups = {
        split: [f"S001/{scene}/Trial{trial:02d}" for scene in SCENES for trial in trials]
        for split, trials in (("train", (1, 2, 3)), ("valid", (4,)), ("test", (5,)))
    }
    summary = {
        "config": {**vars(args), "device": str(device), "horizons_frames": HORIZONS},
        "splits": groups,
        "joints": ["hip", "knee"],
        "frontends": {},
    }
    representatives = {}
    for frontend in args.frontends:
        print(f"Frontend: {frontend} ({device})", flush=True)
        bank, stats = prepare_frontend_splits(groups, frontend)
        torch.manual_seed(args.seed)
        model = NonlinearBRAID(n1=args.n1, n2=args.n2, emg_loss_mode="gamma").to(device)
        train, valid = (
            Batch(*(tensor.to(device) for tensor in make_batch(bank[split], "gamma")))
            for split in ("train", "valid")
        )
        selection = fit(model, train, valid, args.epochs, args.lr)
        scores, trajectories = evaluate(model, bank["test"], stats, args.noise_seeds)
        summary["frontends"][frontend] = {"validation": selection, "test": scores}
        representatives[frontend] = trajectories[10]["S001/LevelWalking/Trial05/Step01"]
        torch.save(model.state_dict(), outdir / f"best_{frontend}.pt")
        np.savez_compressed(outdir / f"trajectories_{frontend}.npz", **{
            f"h{h}/{name}/{field}": value
            for h, steps in trajectories.items()
            for name, step in steps.items()
            for field, value in step.items()
        })
    results = summary["frontends"]
    best_frontend = max(results, key=lambda f: results[f]["test"]["h10"]["clean"]["stage1_stage2"]["macro"]["ref_env_r2"])
    summary["best_frontend"] = best_frontend
    plot_results(results, best_frontend, representatives[best_frontend], outdir)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
