from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.braid import HORIZONS, NonlinearBRAID, causal_envelope_100hz, gamma_nll
from src.data import CHANNELS, SCENES, StepSample, prepare_splits
from src.metrics import motion_metrics, summarize_by_scene

sys.path.insert(0, "C:/Users/26472/.codex/skills/nature-figure/scripts")
from user_paper_style import COLORS, configure_paper_style, save_paper_png

STAGE_PARAMETERS = {
    "stage1_behavior": ("x1_0", "enc1", "fw1", "cz1"),
    "stage1_emg": ("cy1", "raw_shape"),
    "stage2_emg": ("x2_0", "enc2", "fw2", "cy2"),
    "stage2_behavior_residual": ("cz2_res",),
}
EVAL_HORIZONS = (2, 10)


class Batch(NamedTuple):
    emg_in: Tensor
    emg_target: Tensor
    angle_std: Tensor
    lengths: Tensor


def make_batch(samples: list[StepSample], emg_loss_mode: str) -> Batch:
    """Pad each step independently and retain its unpadded EMG length."""
    emg_targets = [sample.emg_rect for sample in samples]
    if emg_loss_mode == "envelope":
        emg_targets = [causal_envelope_100hz(rect) for rect in emg_targets]
    return Batch(
        pad_sequence([sample.emg for sample in samples], batch_first=True),
        pad_sequence(emg_targets, batch_first=True),
        pad_sequence([sample.angle_std for sample in samples], batch_first=True),
        torch.tensor([len(sample.emg) for sample in samples]),
    )


def target_slices(horizon: int) -> tuple[slice, slice, slice]:
    """Index source t, EMG at t+h and angle at t+h (its index zero is frame one)."""
    return slice(None, -horizon), slice(horizon, None), slice(horizon - 1, None)


def set_trainable_stage(model: NonlinearBRAID, stage: str) -> list[Tensor]:
    """Freeze every parameter outside the current stage and return the optimizer parameters."""
    active = []
    for name, parameter in model.named_parameters():
        is_active = name.split(".", 1)[0] in STAGE_PARAMETERS[stage]
        parameter.requires_grad_(is_active)
        if is_active:
            active.append(parameter)
    return active


def stage_loss(model: NonlinearBRAID, batch: Batch, stage: str) -> Tensor:
    """Average framewise losses within each horizon, then weight the horizons equally."""
    x1_prev, x1 = model.rollout_stage1(batch.emg_in)
    uses_stage2 = stage in ("stage2_emg", "stage2_behavior_residual")
    x2 = model.rollout_stage2(batch.emg_in, x1_prev, x1) if uses_stage2 else {}
    losses = []
    frames = torch.arange(batch.emg_in.size(1), device=batch.emg_in.device)
    for h in HORIZONS:
        source, emg_target, angle_target = target_slices(h)
        mask = frames[emg_target] < batch.lengths[:, None]
        state1 = x1[h][:, source][mask]
        if stage in ("stage1_behavior", "stage2_behavior_residual"):
            prediction = model.cz1(state1)
            if uses_stage2:
                prediction = prediction + model.cz2_res(x2[h][:, source][mask])
            loss = F.mse_loss(prediction, batch.angle_std[:, angle_target][mask])
        else:
            state2 = x2[h][:, source][mask] if uses_stage2 else None
            drive, mean = model.predict_emg(state1, state2)
            target = batch.emg_target[:, emg_target][mask]
            if model.emg_loss_mode == "gamma":
                loss = gamma_nll(target, drive, model.raw_shape).mean()
            else:
                loss = F.mse_loss(mean, target)
        losses.append(loss)
    return torch.stack(losses).mean()


def fit(
    model: NonlinearBRAID, train: Batch, valid: Batch, epochs: int, lr: float,
) -> dict[str, dict[str, float | int]]:
    """Train the stages in order, restoring each validation winner before advancing."""
    selection = {}
    for stage in STAGE_PARAMETERS:
        weight_decay = 1e-2 if stage == "stage2_behavior_residual" else 0.0
        optimizer = torch.optim.Adam(set_trainable_stage(model, stage), lr=lr, weight_decay=weight_decay)
        best_score = float("inf")
        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            stage_loss(model, train, stage).backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                score = stage_loss(model, valid, stage).item()
            if score < best_score:
                best_score = score
                selection[stage] = {"best_epoch": epoch, "valid_loss": score}
                best_state = deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        print(f"{model.emg_loss_mode} {stage} {selection[stage]}", flush=True)
    return selection


@torch.no_grad()
def evaluate(
    model: NonlinearBRAID, samples: list[StepSample], stats: dict,
) -> tuple[dict, dict[int, dict[str, dict[str, np.ndarray]]]]:
    """Score Test steps at 20 and 100 ms, retaining matched target-frame trajectories."""
    batch = make_batch(samples, model.emg_loss_mode)
    x1_prev, x1 = model.rollout_stage1(batch.emg_in)
    x2 = model.rollout_stage2(batch.emg_in, x1_prev, x1)
    scores = {}
    trajectories = {}
    for h in EVAL_HORIZONS:
        source, emg_target, angle_target = target_slices(h)
        steps = trajectories[h] = {}
        records = {"stage1": [], "stage1_stage2": []}
        for i, sample in enumerate(samples):
            n_frames = len(sample.emg) - h
            state1 = x1[h][i, source][:n_frames]
            state2 = x2[h][i, source][:n_frames]
            emg_true = batch.emg_target[i, emg_target][:n_frames]
            angle_true = sample.angle_deg[angle_target]
            angle1 = model.cz1(state1)
            step = steps[sample.name] = {
                "time_s": np.arange(h, h + n_frames) * model.dt,
                "emg_truth": emg_true.numpy(),
                "angle_truth_deg": angle_true,
                "x1": state1.numpy(),
                "x2": state2.numpy(),
            }
            drive1, mean1 = model.predict_emg(state1)
            drive12, mean12 = model.predict_emg(state1, state2)
            for variant, drive, mean, angle in (
                ("stage1", drive1, mean1, angle1),
                ("stage1_stage2", drive12, mean12, angle1 + model.cz2_res(state2)),
            ):
                angle_deg = angle.numpy() * stats["angle_sd"] + stats["angle_mean"]
                step[f"emg_{variant}"] = mean.numpy()
                step[f"angle_{variant}_deg"] = angle_deg
                sq_error = (mean - emg_true).square()
                total = (emg_true - emg_true.mean(dim=0)).square().sum(dim=0)
                emg_scores = {"emg_r2": (1 - sq_error.sum(dim=0) / total).mean().item()}
                if model.emg_loss_mode == "gamma":
                    emg_scores["gamma_nll"] = gamma_nll(emg_true, drive, model.raw_shape).mean().item()
                else:
                    emg_scores["envelope_rmse"] = sq_error.mean().sqrt().item()
                records[variant].append({
                    "scene": sample.scene, **emg_scores, **motion_metrics(angle_true, angle_deg),
                })
        scores[f"h{h}"] = {}
        for variant, rows in records.items():
            by_scene = summarize_by_scene(rows)
            by_scene["macro"] = {
                key: np.mean([by_scene[scene][key] for scene in SCENES], axis=0).tolist()
                for key in by_scene["macro"]
            }
            scores[f"h{h}"][variant] = by_scene
    return scores, trajectories


def plot_comparisons(
    steps: dict[str, dict[str, np.ndarray]], emg_loss_mode: str, outdir: Path,
) -> None:
    """Plot aligned 20 ms traces from the first Test step of each scene."""
    configure_paper_style()
    representatives = {}
    for name, step in steps.items():
        representatives.setdefault(name.split("/")[1], step)
    level = representatives["LevelWalking"]
    fig_emg, axes_emg = plt.subplots(3, 2, figsize=(12.0, 8.5), sharex=True)
    fig_angle, axes_angle = plt.subplots(5, 1, figsize=(10.5, 11.0), sharex=True)
    emg_panels = [(channel, level, CHANNELS.index(channel)) for channel in ("VL", "RF", "TA", "GM", "BF", "SL")]
    angle_panels = [(scene, representatives[scene], 1) for scene in SCENES]
    for fig, axes, panels, fields, sign, ylabel, title, filename, model_label in (
        (fig_emg, axes_emg, emg_panels, ("emg_truth", "emg_stage1", "emg_stage1_stage2"), 1,
         "Scaled EMG", f"Level walking EMG at 20 ms ({emg_loss_mode})",
         "fig1_braid_emg.png", "Stage 1 + Stage 2"),
        (fig_angle, axes_angle, angle_panels, ("angle_truth_deg", "angle_stage1_deg", "angle_stage1_stage2_deg"), -1,
         "Knee flexion (deg)", f"Knee angle at 20 ms ({emg_loss_mode})",
         "fig2_braid_kinematics.png", "Stage 1 + Stage 2 probe"),
    ):
        for i, (ax, (panel_title, step, column)) in enumerate(zip(axes.flat, panels)):
            for field, color, linestyle, width, label in zip(
                fields, ("truth", "secondary", "primary"), ("-", "--", "-"), (4.5, 2.4, 2.6),
                ("Measured", "Stage 1", model_label),
            ):
                ax.plot(step["time_s"], sign * step[field][:, column], color=COLORS[color],
                        linestyle=linestyle, linewidth=width, label=label)
            ax.text(0.0, 1.03, chr(ord("a") + i), transform=ax.transAxes, fontweight="bold", fontsize=16)
            ax.set_title(panel_title)
        fig.suptitle(title)
        fig.supylabel(ylabel, x=0.025)
        fig.supxlabel("Time within step (s)", y=0.022)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(0.5, 0.948), ncol=3, frameon=False)
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.08, top=0.86, hspace=0.56, wspace=0.24)
        save_paper_png(fig, outdir / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the 100 Hz nonlinear BRAID on S001.")
    parser.add_argument("--emg-loss", choices=("gamma", "envelope", "both"), default="both")
    parser.add_argument("--n1", type=int, default=3)
    parser.add_argument("--n2", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="runs/v0.3.0_phase3_s001")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    epochs = 2 if args.smoke else args.epochs
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    groups = {
        split: [f"S001/{scene}/Trial{trial:02d}" for scene in SCENES for trial in trials]
        for split, trials in (("train", (1, 2, 3)), ("valid", (4,)), ("test", (5,)))
    }
    bank, stats = prepare_splits(groups)
    modes = ("gamma", "envelope") if args.emg_loss == "both" else (args.emg_loss,)
    summary = {
        "config": {**vars(args), "epochs": epochs, "horizons_frames": HORIZONS},
        "splits": groups,
        "joints": ["hip", "knee"],
        "figure_mode": modes[-1],
        "modes": {},
    }
    for mode in modes:
        torch.manual_seed(args.seed)
        model = NonlinearBRAID(n1=args.n1, n2=args.n2, emg_loss_mode=mode)
        train, valid = (make_batch(bank[split], mode) for split in ("train", "valid"))
        selection = fit(model, train, valid, epochs, args.lr)
        scores, trajectories = evaluate(model, bank["test"], stats)
        summary["modes"][mode] = {"validation": selection, "test": scores}
        torch.save(model.state_dict(), outdir / f"best_{mode}.pt")
        np.savez_compressed(outdir / f"trajectories_{mode}.npz", **{
            f"h{h}/{name}/{field}": value
            for h, steps in trajectories.items()
            for name, step in steps.items()
            for field, value in step.items()
        })
    plot_comparisons(trajectories[2], modes[-1], outdir)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
