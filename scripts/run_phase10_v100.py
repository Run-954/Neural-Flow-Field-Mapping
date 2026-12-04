from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))

from scripts.run_phase5_v050 import add_panel_labels, kinematic_loss, scene_summary, step_mse
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from src.cross_dataset import (
    DATASET_CHANNELS, GAIT120_EXTRA_CACHE, GAIT9_ALIGNED, GAIT9_NORMALIZED, GAIT9_SUBJECTS,
    SPEEDS_KMH, SPLITS, CrossDatasetHopfFlow, CrossDatasetStep, CrossDatasetStreamingFilter,
    contact_event_phase_loss, discover_clean_gait120_subjects, heel_strike_circular_std_rad,
    load_gait120_subject, load_gait9_pool,
)
from src.data import RAW_CACHE, SCENES
from src.metrics import motion_metrics, summarize_by_scene
from src.online_capstone import SOURCE_POOL_16, TARGET_SUBJECTS, install_zero_offset_calibrator
from src.unified_data import _fit_stats, contact_metrics
from src.unified_model import CONTACT_HORIZONS, UKF_QU_GRID, calibrate_process_q, contact_prediction_loss
from user_paper_style import COLORS, configure_paper_style, save_paper_png

DEFAULT_OUTDIR = "runs/v0.10.0_cross_dataset_contact_align"
ARMS = ("gait120_n16_base", "gait120_full_base", "gait120_full_plus_gait9",
        "gait120_full_plus_gait9_contact_align")
ARM_LABELS = ("Gait120\nN16", "Gait120\nFull", "Full + Gait9", "Full + Gait9\n+ Alignment")
MODES = {"online_zero_shot": "Online Zero-Shot", "online_zero_offset_ukf": "Online Zero-Offset + UKF"}
REGIONS = {**{scene: (scene,) for scene in SCENES}, "seen_level": SCENES[:1],
           "unseen_4scenes": SCENES[1:], "macro": SCENES}
FLOW_FIELDS = ("angular_speed_rad_s", "radius", "tangential_control_latent_s", "radial_control_latent_s")
VEL_WEIGHT = 5.0
AUTO_WEIGHT = 0.2


@dataclass
class CrossDatasetBatch:
    emg: Tensor
    lengths: Tensor
    angles: Tensor
    contact: Tensor
    mask: Tensor
    subjects: list[str]
    datasets: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the four v0.10.0 native-time causal Hopf arms.")
    parser.add_argument("--frontend", choices=("rect_only_5ms",), default="rect_only_5ms")
    parser.add_argument("--grad-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--adapter-dropout", type=float, default=0.25)
    parser.add_argument("--contact-weight", type=float, default=0.04)
    parser.add_argument("--contact-align-weight", type=float, default=0.10)
    parser.add_argument("--diffeo-reg", type=float, default=1e-3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--hip-obs-std-deg", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.grad_steps, args.batch_size, args.eval_every, args.workers = 20, 16, 10, 1
        if args.outdir == DEFAULT_OUTDIR:
            args.outdir += "_smoke"
    if args.batch_size < 2 or min(args.grad_steps, args.eval_every, args.workers) < 1:
        parser.error("batch size must be at least two and gradient steps, eval interval and workers positive")
    if args.hip_obs_std_deg <= 0 or args.lr <= 0 or not 0 <= args.adapter_dropout <= 1:
        parser.error("hip observation SD and learning rate must be positive and dropout must lie in [0, 1]")
    return args


def make_batch(samples: list[CrossDatasetStep]) -> CrossDatasetBatch:
    """Pad time and, in mixed batches, channels. Angles score transitions from frame two."""
    width = max(DATASET_CHANNELS[step.dataset] for step in samples)
    emg = pad_sequence([F.pad(step.emg, (0, width - step.emg.size(1))) for step in samples], batch_first=True)
    lengths = torch.tensor([len(step.emg) for step in samples])
    mask = torch.arange(emg.size(1))[None] < lengths[:, None]
    return CrossDatasetBatch(
        emg, lengths, pad_sequence([step.angle_std[1:] for step in samples], batch_first=True),
        pad_sequence([step.contact for step in samples], batch_first=True),
        mask[:, 1:], [step.subject for step in samples], [step.dataset for step in samples],
    )


def batches(samples: list[CrossDatasetStep], size: int) -> Iterator[list[CrossDatasetStep]]:
    for start in range(0, len(samples), size):
        yield samples[start:start + size]


def training_objective(
    model: CrossDatasetHopfFlow, batch: CrossDatasetBatch, args: argparse.Namespace,
    kl_weight: float, align_weight: float,
) -> Tensor:
    output = model(batch.emg, batch.lengths, batch.subjects, dataset=batch.datasets, sample_u=model.training)
    z = output["z_ctrl"]
    objective = (
        kinematic_loss(output, batch, VEL_WEIGHT)
        + AUTO_WEIGHT * step_mse(output["pred_auto"] - batch.angles, batch.mask)
        + kl_weight * output["kl"]
        + args.diffeo_reg * model.diffeo_readout.deformation_energy(z[batch.mask])
        + args.contact_weight * contact_prediction_loss(model.predict_contact_logits(z), batch.contact[:, 1:], batch.mask)
    )
    if align_weight:
        full_z = torch.cat((output["z0"][:, None], z), dim=1)
        full_mask = torch.arange(full_z.size(1))[None] < batch.lengths[:, None]
        objective = objective + align_weight * contact_event_phase_loss(
            full_z, batch.contact, full_mask, model.raw_to_dir,
        )
    return objective


def train_arm(
    model: CrossDatasetHopfFlow, pools: dict[str, dict[str, list[CrossDatasetStep]]],
    args: argparse.Namespace, arm: str, outdir: Path,
) -> dict:
    """Train balanced batches and select checkpoints using the same validation score in every arm."""
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    alignment = args.contact_align_weight if arm == ARMS[-1] else 0.0
    counts = [args.batch_size // len(pools)] * len(pools)
    counts[-1] += args.batch_size % len(pools)
    history, best_step, best_loss = [], 0, float("inf")
    for step in range(1, args.grad_steps + 1):
        model.train()
        samples = []
        for pool, count in zip(pools.values(), counts):
            train = pool["train"]
            samples.extend(rng.sample(train, count) if count <= len(train) else rng.choices(train, k=count))
        rng.shuffle(samples)
        optimizer.zero_grad()
        loss = training_objective(model, make_batch(samples), args, args.kl_max * (1 - 0.99 ** (step / 2)), alignment)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm}: non-finite training loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.grad_steps:
            model.eval()
            with torch.no_grad():
                scores = [
                    sum(len(rows) * training_objective(model, make_batch(rows), args, args.kl_max, 0.0).item()
                        for rows in batches(pool["valid"], args.batch_size)) / len(pool["valid"])
                    for pool in pools.values()
                ]
            valid_loss = float(np.mean(scores))
            if not np.isfinite(valid_loss):
                raise FloatingPointError(f"{arm}: non-finite validation loss at step {step}")
            history.append({"step": step, "train_loss": loss.item(), "valid_loss": valid_loss, "valid_by_dataset": scores})
            if valid_loss < best_loss:
                best_loss, best_step = valid_loss, step
                torch.save(model.state_dict(), outdir / "best.pt")
            print(f"{arm}: {step}/{args.grad_steps} valid={valid_loss:.5f} best={best_step}", flush=True)
    torch.save(model.state_dict(), outdir / "last.pt")
    model.load_state_dict(torch.load(outdir / "best.pt", map_location="cpu", weights_only=True))
    return {"contact_align_weight": alignment, "best_step": best_step, "best_valid_loss": best_loss, "history": history}


def apply_angle_stats(pool: dict[str, list[CrossDatasetStep]], stats: dict[str, np.ndarray]) -> None:
    for samples in pool.values():
        for sample in samples:
            sample.angle_std = torch.as_tensor((sample.angle_deg - stats["angle_mean"]) / stats["angle_sd"],
                                               dtype=torch.float32)


@torch.no_grad()
def target_ukf(
    model: CrossDatasetHopfFlow, subject: str, bank: dict[str, list[CrossDatasetStep]],
    stats: dict[str, np.ndarray], args: argparse.Namespace,
) -> tuple[Tensor, float, dict]:
    errors = []
    for rows in batches(bank["train"], args.batch_size):
        batch = make_batch(rows)
        pred = model(batch.emg, batch.lengths, sample_u=False)["pred_ctrl"]
        errors.append((batch.angles - pred)[batch.mask])
    offset = torch.cat(errors).mean(dim=0)
    install_zero_offset_calibrator(model, subject, offset)

    # Reuse the v0.7.0 validation-only process-variance fit and knee-based grid selection.
    r_var = (args.hip_obs_std_deg / float(stats["angle_sd"][0])) ** 2
    valid = bank["valid"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        q_base = calibrate_process_q(model, valid, torch.device("cpu"), use_subjects=True)
    scores, candidates = [], []
    for q_u in UKF_QU_GRID:
        candidate = torch.cat((q_base[:2], q_base.new_full((model.ctrl_dim,), q_u)))
        stream = CrossDatasetStreamingFilter(model, candidate, r_var, subject=subject)
        rmse = []
        for sample in valid:
            stream.reset(sample.emg[0])
            pred = torch.stack([stream.step(x, y)["angle_std"][1]
                                for x, y in zip(sample.emg[1:], sample.angle_std[1:, 0])])
            rmse.append((pred - sample.angle_std[1:, 1]).square().mean().sqrt().item())
        scores.append(float(np.mean(rmse) * stats["angle_sd"][1]))
        candidates.append(candidate)
    best = int(np.argmin(scores))
    return candidates[best], r_var, {"q_diag": candidates[best].tolist(), "q_u": UKF_QU_GRID[best],
                                    "r_var": r_var, "valid_knee_rmse_deg": dict(zip(UKF_QU_GRID, scores)),
                                    "offset_std": offset.tolist()}


@torch.no_grad()
def evaluate_target(
    model: CrossDatasetHopfFlow, target: str, bank: dict[str, list[CrossDatasetStep]],
    stats: dict[str, np.ndarray], args: argparse.Namespace,
) -> tuple[dict, dict[str, dict[str, list[float]]]]:
    q_diag, r_var, calibration = target_ukf(model, target, bank, stats, args)
    result = {"calibration": calibration}
    phase_lists = {}
    for mode, use_ukf in zip(MODES, (False, True)):
        stream = CrossDatasetStreamingFilter(
            model, q_diag if use_ukf else None, r_var, subject=target if use_ukf else None,
        )
        records = []
        contact_by_scene = defaultdict(list)
        hs_by_scene = {scene: [] for scene in SCENES}
        for sample in bank["test"]:
            stream.reset(sample.emg[0])
            observations = sample.angle_std[1:, 0] if use_ukf else [None] * (len(sample.emg) - 1)
            frames = [stream.step(x, y) for x, y in zip(sample.emg[1:], observations)]
            pred = torch.stack([row["angle_std"] for row in frames]).numpy() * stats["angle_sd"] + stats["angle_mean"]
            records.append({"scene": sample.scene, **motion_metrics(sample.angle_deg[1:], pred)})
            right = sample.contact[:, 1] > 0.5
            hs = ~right[:-1] & right[1:]
            z = torch.stack([row["z"] for row in frames])[hs]
            z = z[z.norm(dim=1) > 1e-6]
            hs_by_scene[sample.scene].extend(torch.atan2(z[:, 1], z[:, 0]).tolist())
            if len(frames) > 10:
                probs = torch.stack([row["contact_probs"][CONTACT_HORIZONS.index(10)] for row in frames[:-10]]).numpy()
                contact_by_scene[sample.scene].append((sample.contact[11:].numpy(), probs))
        contact = {}
        for scene in SCENES:
            truth, probs = zip(*contact_by_scene[scene])
            contact[scene] = contact_metrics(np.concatenate(truth), np.concatenate(probs))
        phases = {region: [phase for scene in scenes for phase in hs_by_scene[scene]]
                  for region, scenes in REGIONS.items()}
        result[mode] = {
            "kinematics": scene_summary({key: row for key, row in summarize_by_scene(records).items() if key in SCENES}),
            "contact": {"h10": scene_summary(contact)},
            "heel_strike_count": {region: len(values) for region, values in phases.items()},
            "heel_strike_circular_std_rad": {region: heel_strike_circular_std_rad({target: values})
                                             for region, values in phases.items()},
        }
        phase_lists[mode] = phases
    return result, phase_lists


def summarize_targets(targets: dict, phases: dict) -> dict:
    """Macro-average subject metrics and calculate an equal-subject circular resultant."""
    summary = {}
    for mode in MODES:
        rows = [result[mode] for result in targets.values()]
        summary[mode] = {"kinematics": {}, "contact": {"h10": {}},
                         "heel_strike_circular_std_rad": {}, "heel_strike_subject_count": {}}
        for region in REGIONS:
            for key in ("kinematics", "contact"):
                metrics = [row[key][region] if key == "kinematics" else row[key]["h10"][region] for row in rows]
                dest = summary[mode][key] if key == "kinematics" else summary[mode][key]["h10"]
                dest[region] = {metric: {"mean": np.mean([row[metric] for row in metrics], axis=0).tolist(),
                                         "std": np.std([row[metric] for row in metrics], axis=0).tolist()}
                                for metric in metrics[0]}
            by_subject = {target: values[mode][region] for target, values in phases.items()}
            summary[mode]["heel_strike_circular_std_rad"][region] = heel_strike_circular_std_rad(by_subject)
            summary[mode]["heel_strike_subject_count"][region] = sum(bool(values) for values in by_subject.values())
    return summary


@torch.no_grad()
def evaluate_gait9(
    model: CrossDatasetHopfFlow, test: list[CrossDatasetStep],
    stats: dict[str, np.ndarray], batch_size: int, outdir: Path,
) -> dict:
    """Measure signed instantaneous angular drift and mean absolute control projections."""
    records = []
    trajectories = {}
    for rows in batches(test, batch_size):
        batch = make_batch(rows)
        output = model(batch.emg, batch.lengths, batch.subjects, dataset="gait9", sample_u=False)
        states = torch.cat((output["z0"][:, None], output["z_ctrl"]), dim=1)
        previous = states[:, :-1]
        radius = previous.norm(dim=-1)
        b_t, b_r = model.ctrl_net(previous).chunk(2, dim=-1)
        control_t = (b_t * output["u_mean"]).sum(dim=-1)
        control_r = (b_r * output["u_mean"]).sum(dim=-1)
        drift = model.autonomous_drift(previous) + model.control_drift(previous, output["u_mean"])
        angular = ((previous[..., 0] * drift[..., 1] - previous[..., 1] * drift[..., 0])
                   / radius.square().clamp_min(1e-8))
        for index, sample in enumerate(rows):
            n = len(sample.emg) - 1
            pred = output["pred_ctrl"][index, :n].numpy() * stats["angle_sd"] + stats["angle_mean"]
            available = radius[index, :n] >= 1e-4
            right_contact = sample.contact[:, 1] > 0.5
            records.append({
                "name": sample.name, "subject": sample.subject, "condition": sample.scene,
                "rmse_deg": np.sqrt(np.mean((pred - sample.angle_deg[1:]) ** 2, axis=0)).tolist(),
                "right_contact_fraction": right_contact.float().mean().item(),
                "heel_strikes": int((~right_contact[:-1] & right_contact[1:]).sum()),
                "toe_offs": int((right_contact[:-1] & ~right_contact[1:]).sum()),
                "angular_speed_rad_s": angular[index, :n][available].mean().item() if available.any() else None,
                "radius": radius[index, :n].mean().item(),
                "tangential_control_latent_s": control_t[index, :n].abs().mean().item(),
                "radial_control_latent_s": control_r[index, :n].abs().mean().item(),
            })
            if sample.scene in SPEEDS_KMH:
                trajectories[sample.name] = states[index, :n + 1].numpy().copy()

    result = {}
    for region in ("overall", *SPEEDS_KMH):
        grouped = defaultdict(list)
        for row in records:
            if region == "overall" or row["condition"] == region:
                grouped[row["subject"]].append(row)
        subject_summary = {}
        for subject, rows in grouped.items():
            subject_summary[subject] = {"n_steps": len(rows)}
            for count in ("heel_strikes", "toe_offs"):
                subject_summary[subject][count] = sum(row[count] for row in rows)
            for metric in ("rmse_deg", "right_contact_fraction", *FLOW_FIELDS):
                values = [row[metric] for row in rows if row[metric] is not None]
                subject_summary[subject][metric] = np.mean(values, axis=0).tolist() if values else None
        result[region] = {"n_steps": sum(map(len, grouped.values())), "by_subject": subject_summary}
        for metric in ("rmse_deg", "right_contact_fraction", *FLOW_FIELDS):
            values = [row[metric] for row in subject_summary.values() if row[metric] is not None]
            result[region][metric] = np.mean(values, axis=0).tolist() if values else None
    np.savez_compressed(outdir / "gait9_speed_latents.npz", **trajectories)
    save_json(outdir / "gait9_steps.json", records)
    return result


def _json_values(value: object) -> object:
    """Represent undefined metrics, such as single-class AUROC, as JSON null."""
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(_json_values(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_arm(
    arm: str, gait120_subjects: tuple[str, ...], gait9_subjects: tuple[str, ...],
    args: argparse.Namespace, outdir: Path,
) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    outdir = outdir / arm
    outdir.mkdir()
    print(f"{arm}: preparing {len(gait120_subjects)} Gait120 and {len(gait9_subjects)} Gait9 sources", flush=True)
    gait120 = {split: [] for split in SPLITS}
    normalization = {}
    for subject in gait120_subjects:
        bank, normalization[subject] = load_gait120_subject(subject)
        for split in SPLITS:
            gait120[split].extend(bank[split])
    stats = _fit_stats("angle", np.concatenate([step.angle_deg[1:] for step in gait120["train"]]))
    apply_angle_stats(gait120, stats)
    pools = {"gait120": gait120}
    if gait9_subjects:
        pools["gait9"] = load_gait9_pool(stats, args.frontend, subjects=gait9_subjects, normalization=normalization)
    model = CrossDatasetHopfFlow(gait120_subjects + gait9_subjects, adapter_dropout=args.adapter_dropout)
    selection = train_arm(model, pools, args, arm, outdir)
    save_json(outdir / "training.json", {
        **selection, "sources": {"gait120": gait120_subjects, "gait9": gait9_subjects},
        "angle_stats": {key: values.tolist() for key, values in stats.items()},
        "source_emg_stats": {subject: {key: values.tolist() for key, values in row.items()}
                             for subject, row in normalization.items()},
        "source_splits": {dataset: {split: [step.name for step in pool[split]] for split in SPLITS}
                          for dataset, pool in pools.items()},
    })
    result = {"selection": selection, "targets": {}}
    if gait9_subjects:
        result["gait9_test"] = evaluate_gait9(model, pools["gait9"]["test"], stats, args.batch_size, outdir)
    phases = {}
    for target in TARGET_SUBJECTS:
        print(f"{arm}: evaluating {target}", flush=True)
        bank, emg_stats = load_gait120_subject(target, level_calibration=True)
        if args.smoke:
            bank = {split: [next(row for row in rows if row.scene == scene)
                            for scene in dict.fromkeys(row.scene for row in rows)]
                    for split, rows in bank.items()}
        apply_angle_stats(bank, stats)
        result["targets"][target], phases[target] = evaluate_target(model, target, bank, stats, args)
        result["targets"][target].update(
            splits={split: [step.name for step in rows] for split, rows in bank.items()},
            emg_stats={key: values.tolist() for key, values in emg_stats.items()},
        )
    result["across_targets"] = summarize_targets(result["targets"], phases)
    result["toe_off_unit_direction"] = F.normalize(model.raw_to_dir.detach(), dim=0).tolist()
    save_json(outdir / "heel_strike_phases_rad.json", phases)
    save_json(outdir / "evaluation.json", result)
    return result


def plot_results(results: dict[str, dict], outdir: Path, *, smoke: bool = False) -> None:
    configure_paper_style()
    colors = (COLORS["primary"], COLORS["secondary"])
    positions = np.arange(len(ARMS))
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4))
    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.19, top=0.75, wspace=0.36)
    phase_ax = axes[1]
    contact_ax = phase_ax.twinx()
    for mode_index, (mode, label) in enumerate(MODES.items()):
        rows = [results[arm]["across_targets"][mode] for arm in ARMS]
        color = colors[mode_index]
        for region_index, (region, region_label) in enumerate(
            (("unseen_4scenes", "Unseen terrains"), ("macro", "All scenes"))
        ):
            errors = [row["kinematics"][region]["rmse_deg"] for row in rows]
            shift = (mode_index * 2 + region_index - 1.5) * 0.18
            axes[0].bar(positions + shift, [error["mean"][1] for error in errors], width=0.17,
                        yerr=[error["std"][1] for error in errors], capsize=2,
                        color=color, alpha=1.0 if region_index == 0 else 0.45,
                        label=f"{label} · {region_label}")
        phase_ax.plot(positions, np.rad2deg(np.asarray(
            [row["heel_strike_circular_std_rad"]["macro"] for row in rows], dtype=float)),
            "o-", color=color, label=f"{label} · Phase")
        contact_ax.plot(positions, [row["contact"]["h10"]["macro"]["auroc"]["mean"] for row in rows],
                        "s--", color=color, label=f"{label} · Contact")
    axes[0].set_ylabel("Knee RMSE (°)")
    phase_ax.set_ylabel("Heel-strike circular SD (°)")
    contact_ax.set(ylabel="Contact AUROC at 100 ms", ylim=(0, 1.02))
    for ax in axes:
        ax.set_xticks(positions, ARM_LABELS, fontsize=11)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), frameon=False, fontsize=10)
    phase_handles, phase_labels = phase_ax.get_legend_handles_labels()
    contact_handles, contact_labels = contact_ax.get_legend_handles_labels()
    phase_ax.legend(phase_handles + contact_handles, phase_labels + contact_labels,
                    loc="lower center", bbox_to_anchor=(0.5, 1.10), frameon=False, fontsize=10)
    if smoke:
        fig.text(0.5, 0.035, "Smoke run", ha="center", fontsize=10)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_v100_scaling_and_contact_align.png", dpi=400, exclude_axes=(contact_ax,))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(left=0.10, right=0.91, bottom=0.16, top=0.76, wspace=0.37)
    axes[0].set(xlabel=r"$z_1$", ylabel=r"$z_2$")
    axes[0].set_aspect("equal", adjustable="datalim")
    speed_colors = plt.get_cmap("viridis")(np.linspace(0.10, 0.90, len(SPEEDS_KMH)))
    with np.load(outdir / ARMS[-1] / "gait9_speed_latents.npz") as latents:
        for (condition, speed), color in zip(SPEEDS_KMH.items(), speed_colors):
            keys = sorted(name for name in latents.files if name.split("/")[-2] == condition)
            if not keys:
                continue
            reference_subject = next(subject for subject in GAIT9_SUBJECTS
                                     if any(name.startswith(subject + "/") for name in keys))
            candidates = sorted((latents[name] for name in keys if name.startswith(reference_subject + "/")), key=len)
            trace = candidates[len(candidates) // 2]
            axes[0].plot(*trace.T, color=color, lw=1.8, label=f"{speed:.1f}")
            axes[0].scatter(*trace[0], color=color, s=16)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.11), ncol=3,
                   title="Walking speed (km/h) · Aligned arm", frameon=False, fontsize=10)

    ax = axes[1]
    radius_ax = ax.twinx()
    control_ax = ax.inset_axes([0.49, 0.70, 0.48, 0.20])
    control_colors = (COLORS["tertiary"], COLORS["purple"])
    speeds = list(SPEEDS_KMH.values())
    for arm, style, label in ((ARMS[2], "--", "Joint"), (ARMS[3], "-", "Joint + alignment")):
        rows = [results[arm]["gait9_test"][condition] for condition in SPEEDS_KMH]
        ax.plot(speeds, [row["angular_speed_rad_s"] for row in rows], linestyle=style, marker="o",
                color=colors[0], label=label)
        radius_ax.plot(speeds, [row["radius"] for row in rows], linestyle=style, marker="s", color=colors[1])
        for field, color in zip(FLOW_FIELDS[2:], control_colors):
            control_ax.plot(speeds, [row[field] for row in rows], linestyle=style, color=color, linewidth=1.5)
    for axis in (ax, radius_ax):
        low, high = axis.get_ylim()
        axis.set_ylim(low, high + 0.58 * (high - low))
    ax.set(xlabel="Walking speed (km/h)", ylabel="Angular speed (rad/s)", xticks=speeds)
    ax.yaxis.label.set_color(colors[0])
    radius_ax.set_ylabel("Radius (latent units)", color=colors[1])
    control_ax.set(title="Control (latent units/s)", xticks=(2.0, 4.5))
    control_ax.title.set_fontsize(9)
    control_ax.tick_params(labelsize=8)
    handles, labels = ax.get_legend_handles_labels()
    handles.extend(Line2D([], [], color=color) for color in control_colors)
    labels.extend(("Tangential control", "Radial control"))
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.10), ncol=2, frameon=False, fontsize=10)
    if smoke:
        fig.text(0.5, 0.035, "Smoke run", ha="center", fontsize=10)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig2_v100_gait9_multispeed_flow.png", dpi=400,
                   exclude_axes=(radius_ax, control_ax))


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    torch.set_num_threads(1)
    outdir = (ROOT / args.outdir).resolve()
    if not outdir.is_relative_to(ROOT / "runs"):
        raise ValueError(f"{outdir}: output must be inside the worktree's ignored runs directory")
    baseline = SOURCE_POOL_16[:4] if args.smoke else SOURCE_POOL_16
    clean = discover_clean_gait120_subjects(exclude=TARGET_SUBJECTS) if not args.smoke else baseline
    if not set(baseline).issubset(clean):
        raise ValueError(f"Missing clean v0.7.0 baseline subjects: {sorted(set(baseline) - set(clean))}")
    if not args.smoke and len(clean) <= len(baseline):
        raise ValueError("Full Gait120 source pool has no additional clean subjects. Verify the extra export first.")
    gait9 = GAIT9_SUBJECTS[:2] if args.smoke else GAIT9_SUBJECTS
    settings = (
        (ARMS[0], baseline, ()), (ARMS[1], clean, ()),
        (ARMS[2], clean, gait9), (ARMS[3], clean, gait9),
    )
    git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    config = {
        **vars(args), "outdir": str(outdir.relative_to(ROOT)), "run_type": "smoke" if args.smoke else "formal",
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(git_status), "git_status": git_status.splitlines(),
        "sources": {arm: {"gait120": gait120, "gait9": gait9} for arm, gait120, gait9 in settings},
        "targets": TARGET_SUBJECTS, "paths": [str(path) for path in (RAW_CACHE, GAIT120_EXTRA_CACHE, GAIT9_ALIGNED, GAIT9_NORMALIZED)],
        "contact_horizons_frames": CONTACT_HORIZONS, "ukf_qu_grid": UKF_QU_GRID, "dt_s": 0.01,
        "velocity_weight": VEL_WEIGHT, "autonomous_weight": AUTO_WEIGHT, "torch_version": str(torch.__version__),
        "cpu_threads_per_worker": 1, "joint_batch_gait9_fraction": 0.5,
        "gait9_grf_threshold_scope": "full aligned recording per foot, offline label construction only",
        "gait9_flow_aggregation": "native-time frames per step, then equal steps per subject and equal subjects",
    }
    outdir.mkdir(parents=True, exist_ok=False)
    save_json(outdir / "resolved_config.json", config)
    if config["dirty"]:
        (outdir / "tracked_changes.patch").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT))
    if args.workers == 1:
        results = {arm: run_arm(arm, gait120, gait9, args, outdir) for arm, gait120, gait9 in settings}
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(settings))) as executor:
            jobs = {arm: executor.submit(run_arm, arm, gait120, gait9, args, outdir)
                    for arm, gait120, gait9 in settings}
            results = {arm: job.result() for arm, job in jobs.items()}
    save_json(outdir / "summary.json", {"config": config, "arms": results, "joints": ["hip", "knee"]})
    plot_results(results, outdir, smoke=args.smoke)


if __name__ == "__main__":
    main()
