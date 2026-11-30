from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_phase1 import make_batch
from src.data import CHANNELS, SCENES
from src.metrics import motion_metrics, summarize_by_scene
from src.unified_data import (
    CORRUPTIONS, FRONTENDS, SOURCE_SUBJECTS, TARGET_SUBJECT, UnifiedStep, contact_metrics,
    corrupt_emg_batch, prepare_multisubject_splits, prepare_subject_splits, subject_groups,
    zero_phase_ref_envelope,
)
from src.unified_model import (
    BRAID_HORIZONS, CONTACT_HORIZONS, UKF_QU_GRID, GammaBRAIDBranch, UnifiedHopfFlow,
    contact_prediction_loss, gamma_nll, run_augmented_ukf, select_ukf_qu,
)
from user_paper_style import COLORS, configure_paper_style, save_paper_png

STAGE_PARAMETERS = {
    "stage1_behavior": ("x1_0", "enc1", "fw1", "cz1"),
    "stage1_emg": ("cy1", "raw_shape"),
    "stage2_emg": ("x2_0", "enc2", "fw2", "cy2"),
    "stage2_behavior_residual": ("cz2_res",),
}
BRAID_VARIANTS = ("stage1", "stage1_stage2")
EVAL_HORIZONS = (2, 10)
SCENE_LABELS = ("Level", "Ramp up", "Ramp down", "Stair up", "Stair down")
TRANSFER_LABELS = ("Zero-Shot", "Level-Calib", "Level-Calib + UKF", "S014 Oracle")
PALETTE = tuple(COLORS[key] for key in ("primary", "secondary", "tertiary", "purple", "orange"))
Trajectories = dict[str, dict[str, np.ndarray]]


class FlowBatch(NamedTuple):
    emg: Tensor
    lengths: Tensor
    angles: Tensor
    contact: Tensor
    mask: Tensor
    subjects: list[str]


class BraidBatch(NamedTuple):
    emg: Tensor
    rect: Tensor
    angles: Tensor
    lengths: Tensor


def flow_batch(samples: list[UnifiedStep], device: torch.device) -> FlowBatch:
    """Pad each step and mask frame-two-aligned motion and contact targets."""
    emg, lengths, angles = make_batch(samples, device)
    contact = pad_sequence([sample.contact for sample in samples], batch_first=True).to(device)
    mask = torch.arange(1, emg.size(1), device=device) < lengths.to(device)[:, None]
    return FlowBatch(emg, lengths, angles, contact, mask, [sample.subject for sample in samples])


def predict_flow(model: UnifiedHopfFlow, batch: FlowBatch, sample_u: bool = False) -> dict[str, Tensor]:
    return model(batch.emg, batch.lengths, batch.subjects, sample_u=sample_u)


def step_mse(error: Tensor, mask: Tensor) -> Tensor:
    """Give every gait step equal weight after masking padded frames."""
    return (error.square().mean(-1).masked_fill(~mask, 0).sum(1) / mask.sum(1).clamp_min(1)).mean()


def kinematic_loss(output: dict[str, Tensor], batch: FlowBatch, vel_weight: float) -> Tensor:
    error = output["pred_ctrl"] - batch.angles
    return step_mse(error, batch.mask) + vel_weight * step_mse(error.diff(dim=1), batch.mask[:, 1:])


def fit_epochs(
    name: str, model: nn.Module, optimizer: torch.optim.Optimizer, epochs: int,
    objective: Callable[[bool, int], Tensor], *, clip_gradients: bool = False,
) -> dict[str, float | int]:
    """Restore the state with minimum validation loss after training."""
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        objective(True, epoch).backward()
        if clip_gradients:
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            score = objective(False, epoch).item()
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = deepcopy(model.state_dict())
        if epoch % 50 == 0 or epoch == epochs:
            print(f"{name} epoch={epoch}/{epochs} valid={score:.6f} best_epoch={best_epoch}", flush=True)
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "valid_loss": best_score}


def train_flow(
    name: str, samples: dict[str, list[UnifiedStep]], args: argparse.Namespace, outdir: Path,
) -> dict:
    """Train one independent Hopf model using only Train and Valid samples."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    subjects = SOURCE_SUBJECTS if name == "source_pretrain" else ()
    epochs = args.pretrain_epochs if name == "source_pretrain" else args.epochs
    contact_weight = 0.0 if name == "s001_3b_base" else args.contact_weight
    diffeo_reg = 1e-3 if name == "s001_3b_base" else args.diffeo_reg
    train, valid = (flow_batch(samples[key], device) for key in ("train", "valid"))
    model = UnifiedHopfFlow(subjects).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def objective(is_training: bool, epoch: int) -> Tensor:
        batch = train if is_training else valid
        output = predict_flow(model, batch, is_training)
        beta = args.kl_max * (1 - 0.99**epoch) if is_training else args.kl_max
        loss = (
            kinematic_loss(output, batch, args.vel_weight)
            + args.auto_weight * step_mse(output["pred_auto"] - batch.angles, batch.mask)
            + beta * output["kl"]
            + diffeo_reg * model.diffeo_readout.deformation_energy(output["z_ctrl"][batch.mask])
        )
        if contact_weight:
            logits = model.predict_contact_logits(output["z_ctrl"])
            loss = loss + contact_weight * contact_prediction_loss(logits, batch.contact, batch.mask)
        return loss

    selection = fit_epochs(name, model, optimizer, epochs, objective, clip_gradients=True)
    if name == "s001_3b_base":
        model.requires_grad_(False)
        model.contact_head.requires_grad_(True)
        with torch.no_grad():
            train_z, valid_z = (predict_flow(model, batch)["z_ctrl"] for batch in (train, valid))

        def probe_objective(is_training: bool, _epoch: int) -> Tensor:
            batch, z = (train, train_z) if is_training else (valid, valid_z)
            return contact_prediction_loss(model.predict_contact_logits(z), batch.contact, batch.mask)

        probe_optimizer = torch.optim.Adam(model.contact_head.parameters(), lr=5e-3)
        selection["contact_probe"] = fit_epochs(
            "s001_3b_base_contact_probe", model, probe_optimizer, 5 if args.smoke else 200, probe_objective,
        )
    torch.save(model.state_dict(), outdir / "models" / f"{name}.pt")
    return {**selection, "contact_weight": contact_weight, "diffeo_reg": diffeo_reg}


def fit_target(
    model: UnifiedHopfFlow, bank: dict[str, list[UnifiedStep]], args: argparse.Namespace,
) -> dict[str, float | int]:
    """Calibrate the S014 read-in and affine angles from LevelWalking alone."""
    model.add_subject(TARGET_SUBJECT)
    parameters = model.freeze_for_subject_calibration(TARGET_SUBJECT)
    device = model.raw_omega.device
    train, valid = (flow_batch(bank[key], device) for key in ("train", "valid"))
    adapter = model.adapters[TARGET_SUBJECT]
    calibrator = model.calibrators[TARGET_SUBJECT]
    optimizer = torch.optim.Adam(parameters, lr=args.calib_lr)

    def objective(is_training: bool, _epoch: int) -> Tensor:
        batch = train if is_training else valid
        output = predict_flow(model, batch)
        readin_l2 = sum(parameter.square().sum() for parameter in adapter.parameters())
        return (
            kinematic_loss(output, batch, args.vel_weight)
            + 0.05 * calibrator.identity_penalty()
            + 0.01 * readin_l2
        )

    return fit_epochs("calib_level", model, optimizer, args.calib_epochs, objective)


def scene_summary(scenes: dict[str, dict]) -> dict:
    """Average scene-level metrics equally for seen, unseen and overall performance."""
    return {
        **scenes,
        "seen_level": scenes[SCENES[0]],
        **{
            label: {
                key: np.mean([scenes[scene][key] for scene in group], axis=0).tolist()
                for key in scenes[group[0]]
            }
            for label, group in (("unseen_4scenes", SCENES[1:]), ("macro", SCENES))
        },
    }


def motion_summary(rows: list[dict]) -> dict:
    scenes = summarize_by_scene(rows)
    return scene_summary({scene: scenes[scene] for scene in SCENES})


@torch.no_grad()
def evaluate_flow(
    model: UnifiedHopfFlow, samples: list[UnifiedStep], stats: dict, *,
    q_diag: Tensor | None = None, r_var: float = 0.0,
) -> tuple[dict, Trajectories]:
    """Score each native motion step and pool aligned contact frames within each scene."""
    batch = flow_batch(samples, model.raw_omega.device)
    output = predict_flow(model, batch)
    probs = model.predict_contact_logits(output["z_ctrl"]).sigmoid()
    records = {"autonomous": [], "controlled": []}
    if q_diag is not None:
        records["controlled_ukf_hip"] = []
    steps = {}
    for i, sample in enumerate(samples):
        n_frames = len(sample.angle_deg)
        step = {
            "truth_deg": sample.angle_deg,
            "z0": output["z0"][i].cpu().numpy(),
            "contact_truth": sample.contact.numpy(),
            "contact_probs": probs[i, :n_frames].cpu().numpy(),
        }
        for key in ("z_auto", "z_ctrl", "u_mean"):
            step[key] = output[key][i, :n_frames].cpu().numpy()
        predictions = [output[key][i, :n_frames] for key in ("pred_auto", "pred_ctrl")]
        if q_diag is not None:
            z, slow_u = run_augmented_ukf(
                model, output["z0"][i], output["u_mean"][i, :n_frames], batch.angles[i, :n_frames, 0],
                q_diag, r_var, subject=sample.subject,
            )
            predictions.append(model.decode(z, sample.subject))
            step.update(z_filt=z.cpu().numpy(), u_slow_filt=slow_u.cpu().numpy())
        for (mode, rows), prediction in zip(records.items(), predictions):
            angle = prediction.cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
            step[f"{mode}_deg"] = angle
            rows.append({"scene": sample.scene, **motion_metrics(sample.angle_deg, angle)})
        steps[sample.name] = step

    contact = {}
    for h in (0, 10):
        k = model.contact_horizons.index(h)
        scenes = {}
        for scene in SCENES:
            selected = [steps[sample.name] for sample in samples if sample.scene == scene]
            truth = np.concatenate([step["contact_truth"][h:] for step in selected])
            pred = np.concatenate([step["contact_probs"][:len(step["contact_truth"]) - h, k] for step in selected])
            scenes[scene] = contact_metrics(truth, pred)
        contact[f"h{h}"] = scene_summary(scenes)
    return {
        **{mode: motion_summary(rows) for mode, rows in records.items()},
        "contact": contact,
        "diffeo_roundtrip_err": model.diffeo_readout.roundtrip_error(output["z_ctrl"][batch.mask]).item(),
    }, steps


def fit_ukf(
    model: UnifiedHopfFlow, valid: list[UnifiedStep], stats: dict, hip_obs_std_deg: float,
) -> tuple[dict, Tensor, float]:
    r_var = (hip_obs_std_deg / float(stats["angle_sd"][0])) ** 2
    q_u, q_diag = select_ukf_qu(model, valid, stats, r_var, model.raw_omega.device, use_subjects=True)
    return {"q_u": q_u, "q_diag": q_diag.cpu().tolist(), "r_var": r_var}, q_diag, r_var


def braid_batch(samples: list[UnifiedStep], device: torch.device) -> BraidBatch:
    emg, lengths, angles = make_batch(samples, device)
    rect = pad_sequence([sample.emg_rect for sample in samples], batch_first=True).to(device)
    return BraidBatch(emg, rect, angles, lengths.to(device))


def braid_stage_loss(model: GammaBRAIDBranch, batch: BraidBatch, stage: str) -> Tensor:
    """Score aligned t+h targets with equal horizon weights and valid frames only."""
    x1_prev, x1 = model.rollout_stage1(batch.emg)
    uses_stage2 = stage in ("stage2_emg", "stage2_behavior_residual")
    x2 = model.rollout_stage2(batch.emg, x1_prev, x1) if uses_stage2 else {}
    frames = torch.arange(batch.emg.size(1), device=batch.emg.device)
    losses = []
    for h in BRAID_HORIZONS:
        mask = frames[h:] < batch.lengths[:, None]
        state1 = x1[h][:, :-h][mask]
        state2 = x2[h][:, :-h][mask] if uses_stage2 else None
        if stage in ("stage1_behavior", "stage2_behavior_residual"):
            prediction = model.cz1(state1)
            if uses_stage2:
                prediction = prediction + model.cz2_res(state2)
            loss = F.mse_loss(prediction, batch.angles[:, h - 1:][mask])
        else:
            drive, _ = model.predict_emg(state1, state2)
            loss = gamma_nll(batch.rect[:, h:][mask], drive, model.raw_shape).mean()
        losses.append(loss)
    return torch.stack(losses).mean()


def emg_r2(truth: Tensor, prediction: Tensor) -> float:
    """Average held-out step R² equally across EMG channels."""
    total = (truth - truth.mean(dim=0)).square().sum(dim=0)
    return (1 - (truth - prediction).square().sum(dim=0) / total).mean().item()


@torch.no_grad()
def evaluate_braid(
    model: GammaBRAIDBranch, samples: list[UnifiedStep], stats: dict, args: argparse.Namespace,
) -> tuple[dict, Trajectories]:
    """Corrupt only model inputs and score each forecast against clean aligned targets."""
    batch = braid_batch(samples, model.x1_0.device)
    refs = [batch.rect.new_tensor(zero_phase_ref_envelope(sample.emg_rect.numpy())) for sample in samples]
    scores = {f"h{h}": {} for h in EVAL_HORIZONS}
    steps = {}
    for mode in CORRUPTIONS:
        records = {h: {variant: [] for variant in BRAID_VARIANTS} for h in EVAL_HORIZONS}
        for repeat in range(1 if mode == "clean" else args.noise_seeds):
            emg = corrupt_emg_batch(batch.emg, batch.lengths, mode, args.seed + repeat)
            x1_prev, x1 = model.rollout_stage1(emg)
            x2 = model.rollout_stage2(emg, x1_prev, x1)
            for h in EVAL_HORIZONS:
                for i, sample in enumerate(samples):
                    n_frames = len(sample.emg) - h
                    rect, ref = batch.rect[i, h:h + n_frames], refs[i][h:]
                    angles = sample.angle_deg[h - 1:]
                    state1, state2 = x1[h][i, :n_frames], x2[h][i, :n_frames]
                    angle1 = model.cz1(state1)
                    step = {
                        "time_s": np.arange(h, h + n_frames) * model.dt,
                        "emg_rect": rect.cpu().numpy(), "ref_env": ref.cpu().numpy(), "truth_deg": angles,
                    }
                    for variant, state, angle in (
                        ("stage1", None, angle1),
                        ("stage1_stage2", state2, angle1 + model.cz2_res(state2)),
                    ):
                        drive, mean = model.predict_emg(state1, state)
                        pred_deg = angle.cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
                        records[h][variant].append({
                            "scene": sample.scene,
                            "gamma_nll": gamma_nll(rect, drive, model.raw_shape).mean().item(),
                            "raw_emg_r2": emg_r2(rect, mean),
                            "ref_env_r2": emg_r2(ref, mean),
                            **motion_metrics(angles, pred_deg),
                        })
                        step[f"emg_{variant}"] = mean.cpu().numpy()
                        step[f"{variant}_deg"] = pred_deg
                    steps[f"h{h}/{mode}/seed{args.seed + repeat}/{sample.name}"] = step
        for h, variants in records.items():
            scores[f"h{h}"][mode] = {variant: motion_summary(rows) for variant, rows in variants.items()}
    return scores, steps


def train_braid(
    bank: dict[str, list[UnifiedStep]], stats: dict, args: argparse.Namespace, outdir: Path,
) -> tuple[dict, Trajectories]:
    """Restore the validation winner at each of the four sequential Gamma-BRAID stages."""
    torch.manual_seed(args.seed)
    device = torch.device(args.braid_device)
    model = GammaBRAIDBranch().to(device)
    train, valid = (braid_batch(bank[key], device) for key in ("train", "valid"))
    selection = {}
    for stage, names in STAGE_PARAMETERS.items():
        parameters = [
            parameter for name, parameter in model.named_parameters()
            if parameter.requires_grad_(name.split(".")[0] in names).requires_grad
        ]
        decay = 1e-2 if stage == "stage2_behavior_residual" else 0.0
        optimizer = torch.optim.Adam(parameters, lr=args.braid_lr, weight_decay=decay)

        def objective(is_training: bool, _epoch: int) -> Tensor:
            return braid_stage_loss(model, train if is_training else valid, stage)

        selection[stage] = fit_epochs(f"gamma_braid_{stage}", model, optimizer, args.braid_epochs, objective)
    torch.save(model.state_dict(), outdir / "models" / "s001_gamma_braid.pt")
    scores, trajectories = evaluate_braid(model, bank["test"], stats, args)
    return {"validation": selection, "test": scores}, trajectories


def add_panel_labels(axes: np.ndarray) -> None:
    for label, ax in zip("abcd", axes.flat):
        ax.text(0, 1.02, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")


def grouped_bars(ax: plt.Axes, labels: tuple[str, ...], series: dict[str, list[float]]) -> None:
    width = 0.8 / len(series)
    positions = np.arange(len(labels))
    for i, ((label, values), color) in enumerate(zip(series.items(), PALETTE)):
        ax.bar(positions + (i - (len(series) - 1) / 2) * width, values, width, color=color, label=label)
    ax.set_xticks(positions, labels)


@torch.no_grad()
def plot_flow(ax: plt.Axes, model: UnifiedHopfFlow, steps: Trajectories) -> None:
    """Draw the autonomous field under the predicted four-state contact regions."""
    paths = {}
    for name, step in steps.items():
        paths.setdefault(name.split("/")[1], step["z_ctrl"])
    limit = max(1.2, 1.12 * max(np.abs(z).max() for z in paths.values()))
    box = ax.get_position()
    width, height = ax.figure.get_size_inches()
    aspect = box.width * width / (box.height * height)
    x_lim, y_lim = limit * max(aspect, 1), limit * max(1 / aspect, 1)
    device = model.raw_omega.device
    x_grid = torch.linspace(-x_lim, x_lim, 73, device=device)
    y_grid = torch.linspace(-y_lim, y_lim, 73, device=device)
    y, x = torch.meshgrid(y_grid, x_grid, indexing="ij")
    points = torch.stack((x, y), dim=-1)
    contact = model.predict_contact_logits(points)[..., 0, :] >= 0
    state = (2 * contact[..., 0] + contact[..., 1]).cpu().numpy()
    region_colors = ("#E5E5E5", "#1F77B4", "#D62728", "#7A5195")
    ax.pcolormesh(x_grid.cpu(), y_grid.cpu(), state, cmap=ListedColormap(region_colors),
                  vmin=-0.5, vmax=3.5, alpha=0.25, shading="nearest")
    stride = np.s_[::6, ::6]
    drift = model.autonomous_drift(points[stride]).cpu().numpy()
    ax.quiver(x[stride].cpu(), y[stride].cpu(), drift[..., 0], drift[..., 1],
              color="#606060", angles="xy", width=0.003)
    circle = np.linspace(0, 2 * np.pi, 256)
    ax.plot(np.cos(circle), np.sin(circle), "--", color="#404040", linewidth=1)
    for scene, label, color in zip(SCENES, SCENE_LABELS, PALETTE):
        ax.plot(*paths[scene].T, color=color, linewidth=2, label=label)
    handles, _ = ax.get_legend_handles_labels()
    regions = [
        Patch(facecolor=color, alpha=0.25, label=label)
        for color, label in zip(region_colors, ("Flight", "Right", "Left", "Double"))
    ]
    ax.legend(handles=[*handles, *regions], loc="upper center", bbox_to_anchor=(0.5, -0.26),
              ncol=3, frameon=False, fontsize=8, columnspacing=1, handlelength=1.5)
    ax.set(xlabel="Latent dimension 1", ylabel="Latent dimension 2",
           xlim=(-x_lim, x_lim), ylim=(-y_lim, y_lim), aspect="equal")


def plot_exp_a(
    result: dict, model: UnifiedHopfFlow, steps: Trajectories, braid_steps: Trajectories,
    args: argparse.Namespace, outdir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.33, top=0.90, wspace=0.53)
    base, unified = (result[key]["test"] for key in ("s001_3b_base", "s001_3b_unified"))
    grouped_bars(axes[0], SCENE_LABELS, {
        label: [unified[mode][scene]["rmse_deg"][1] for scene in SCENES]
        for mode, label in zip(("autonomous", "controlled", "controlled_ukf_hip"),
                               ("Autonomous", "3B + Contact", "+5D UKF"))
    })
    axes[0].set(ylabel="Knee RMSE (°)")
    axes[0].tick_params(axis="x", labelrotation=25, labelsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].margins(y=0.28)

    ax = axes[1]
    contact_ax = ax.twinx()
    metric_labels = ("Hip", "Knee", "F1\n0 ms", "F1\n100 ms", "Config.\n0 ms", "Config.\n100 ms")
    for offset, name, scores, color in zip((-0.18, 0.18), ("3B Base", "3B + Contact"), (base, unified), PALETTE):
        ax.bar(np.arange(2) + offset, scores["controlled"]["macro"]["rmse_deg"], 0.36, color=color, label=name)
        contact_ax.bar(np.arange(2, 6) + offset, [
            scores["contact"][f"h{h}"]["macro"][metric]
            for metric in ("f1", "config_acc") for h in (0, 10)
        ], 0.36, color=color)
    contact_ax.set(ylabel="Contact score", ylim=(0, 1.22), yticks=np.linspace(0, 1, 6))
    contact_ax.yaxis.label.set_size(12)
    ax.set(ylabel="RMSE (°)", xticks=np.arange(6), xticklabels=metric_labels)
    ax.tick_params(axis="x", labelsize=9)
    ax.axvline(1.5, color="#999999", linewidth=0.8)
    ax.margins(y=0.28)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)

    plot_flow(axes[2], model, steps)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_expA_s001_kinematics_contact.png", exclude_axes=(contact_ax,))

    fig, (ax, trace) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.19, top=0.88, wspace=0.50)
    knee_ax = ax.twinx()
    scores = result["gamma_braid"]["test"]["h10"]
    for variant, label, color in zip(BRAID_VARIANTS, ("Stage 1", "Stage 1+2"), PALETTE):
        rows = [scores[mode][variant]["macro"] for mode in CORRUPTIONS]
        ax.plot([row["ref_env_r2"] for row in rows], "o-", color=color, label=label)
        knee_ax.plot([row["rmse_deg"][1] for row in rows], "s--", color=color, alpha=0.8)
    ax.set(xticks=range(4), xticklabels=("Clean", "SNR 10 dB", "SNR 5 dB", "2-Ch Drop"),
           ylabel="EMG vs. 5 Hz reference ($R^2$)")
    knee_ax.set_ylabel("Knee RMSE (°)")
    ax.legend(frameon=False, fontsize=9, title="Solid: EMG · Dashed: knee", title_fontsize=9)

    step = braid_steps[f"h10/snr5/seed{args.seed}/S001/LevelWalking/Trial05/Step01"]
    channel = CHANNELS.index("VL")
    for key, label, color, style in (
        ("emg_rect", "Rectified EMG", COLORS["truth"], "-"),
        ("ref_env", "5 Hz reference", "#505050", "-"),
        ("emg_stage1", "Stage 1", PALETTE[0], "--"),
        ("emg_stage1_stage2", "Stage 1+2", PALETTE[1], "-"),
    ):
        trace.plot(step["time_s"], step[key][:, channel], style, color=color, lw=1.9, label=label)
    trace.set(xlabel="Time within step (s)", ylabel="Scaled VL EMG",
              title="Level walking · 100 ms · SNR 5 dB")
    trace.legend(frameon=False, fontsize=9, ncol=2)
    trace.margins(y=0.30)
    add_panel_labels(np.array([ax, trace]))
    save_paper_png(fig, outdir / "fig2_expA_braid_denoising.png", exclude_axes=(knee_ax,))


def plot_exp_b(result: dict, model: UnifiedHopfFlow, steps: Trajectories, outdir: Path) -> None:
    configs = ("zero_shot", "calib_level", "calib_level_ukf", "s014_oracle")
    labels = ("Level\n(Calib)", *(f"{label}\n(Unseen)" for label in SCENE_LABELS[1:]))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.18, top=0.84, wspace=0.26)
    grouped_bars(axes[0], labels, {
        label: [result[key]["kinematics"][scene]["rmse_deg"][1] for scene in SCENES]
        for key, label in zip(configs, TRANSFER_LABELS)
    })
    axes[0].set_ylabel("Knee RMSE (°)")
    axes[0].legend(ncol=2, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.04))
    for h, style in ((0, "-"), (10, "--")):
        contact = result["calib_level"]["contact"][f"h{h}"]
        for metric, label, color in (("f1", "F1", PALETTE[0]), ("auroc", "AUROC", PALETTE[1])):
            axes[1].plot([contact[scene][metric] for scene in SCENES], style, marker="o",
                         color=color, label=f"{label}, {h * 10} ms")
    axes[1].set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, 1.03), ylabel="Bilateral contact score")
    axes[1].legend(ncol=2, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.04))
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig3_expB_scenarioA_transfer.png")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.17, top=0.90, hspace=0.55, wspace=0.28)
    for ax, scene, label in zip(axes.flat, (SCENES[0], SCENES[1], SCENES[3]),
                                ("Level walking (Calib)", "Ramp ascent (Unseen)", "Stair ascent (Unseen)")):
        step = steps[f"{TARGET_SUBJECT}/{scene}/Trial05/Step01"]
        time = np.arange(1, len(step["truth_deg"]) + 1) * model.dt
        for key, legend, color, style, lw in (
            ("truth_deg", "Measured", "#666666", "-", 2.5),
            ("controlled_deg", "Level-Calib", PALETTE[0], "--", 1.8),
            ("controlled_ukf_hip_deg", "Level-Calib + UKF", PALETTE[2], "-", 2.0),
        ):
            ax.plot(time, -step[key][:, 1], style, color=color, lw=lw, label=legend)
        ax.set(xlabel="Time within step (s)", ylabel="Knee flexion (°)", title=label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    plot_flow(axes[1, 1], model, steps)
    axes[1, 1].set_title("Shared Hopf contact field")
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig4_expB_s014_waveforms_and_flow.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the unified 3B Hopf and Gamma-BRAID framework.")
    parser.add_argument("--mode", choices=("all", "exp_a", "exp_b"), default="all")
    parser.add_argument("--frontend", choices=FRONTENDS, default="rect_only_5ms")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--braid-epochs", type=int, default=400)
    parser.add_argument("--pretrain-epochs", type=int, default=800)
    parser.add_argument("--calib-epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--braid-lr", type=float, default=2e-3)
    parser.add_argument("--calib-lr", type=float, default=3e-3)
    parser.add_argument("--contact-weight", type=float, default=0.04)
    parser.add_argument("--diffeo-reg", type=float, default=1e-3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--noise-seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--braid-device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--outdir", default="runs/v0.5.0_unified_framework")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = args.braid_epochs = args.pretrain_epochs = args.calib_epochs = 2
        args.noise_seeds = args.workers = 1
        args.device = args.braid_device = "cpu"
    return args


def restore_flow(name: str, outdir: Path, device: torch.device, subjects: tuple[str, ...] = ()) -> UnifiedHopfFlow:
    model = UnifiedHopfFlow(subjects).to(device)
    model.load_state_dict(torch.load(outdir / "models" / f"{name}.pt", map_location=device, weights_only=True))
    return model.eval()


def run_exp_a(
    bank: dict[str, list[UnifiedStep]], stats: dict, selection: dict, args: argparse.Namespace, outdir: Path,
) -> tuple[dict, dict[str, Trajectories]]:
    trajectories = {}
    result = {}
    for name in ("s001_3b_base", "s001_3b_unified"):
        model = restore_flow(name, outdir, torch.device(args.device))
        ukf, q_diag, r_var = fit_ukf(model, bank["valid"], stats, args.hip_obs_std_deg)
        print(f"{name} selected q_u={ukf['q_u']}", flush=True)
        test, trajectories[name] = evaluate_flow(model, bank["test"], stats, q_diag=q_diag, r_var=r_var)
        result[name] = {"validation": selection[name], "ukf": ukf, "test": test}
    braid_bank, braid_stats = bank, stats
    if args.frontend != "rect_only_5ms":
        braid_bank, braid_stats = prepare_subject_splits(subject_groups("S001"))
    result["gamma_braid"], trajectories["gamma_braid"] = train_braid(braid_bank, braid_stats, args, outdir)
    plot_exp_a(result, model, trajectories["s001_3b_unified"], trajectories["gamma_braid"], args, outdir)
    return result, trajectories


def run_exp_b(
    banks: dict, source_stats: dict, oracle_stats: dict, selection: dict,
    args: argparse.Namespace, outdir: Path,
) -> tuple[dict, dict[str, Trajectories]]:
    device = torch.device(args.device)
    source = restore_flow("source_pretrain", outdir, device, SOURCE_SUBJECTS)
    source_test, source_steps = evaluate_flow(source, banks["source_pretrain"]["test"], source_stats)
    level_groups = subject_groups(TARGET_SUBJECT, ("LevelWalking",))
    target_groups = {**level_groups, "test": subject_groups(TARGET_SUBJECT)["test"]}
    target_bank, _ = prepare_subject_splits(target_groups, args.frontend, angle_stats=source_stats)
    zero_shot, zero_steps = evaluate_flow(source, target_bank["test"], source_stats)
    calibration = fit_target(source, target_bank, args)
    torch.save(source.state_dict(), outdir / "models" / "calib_level.pt")
    ukf, q_diag, r_var = fit_ukf(source, target_bank["valid"], source_stats, args.hip_obs_std_deg)
    print(f"calib_level selected q_u={ukf['q_u']}", flush=True)
    calibrated, calibrated_steps = evaluate_flow(source, target_bank["test"], source_stats, q_diag=q_diag, r_var=r_var)

    oracle_bank = banks["s014_oracle"]
    oracle = restore_flow("s014_oracle", outdir, device)
    oracle_ukf, oracle_q, oracle_r = fit_ukf(oracle, oracle_bank["valid"], oracle_stats, args.hip_obs_std_deg)
    print(f"s014_oracle selected q_u={oracle_ukf['q_u']}", flush=True)
    oracle_test, oracle_steps = evaluate_flow(oracle, oracle_bank["test"], oracle_stats, q_diag=oracle_q, r_var=oracle_r)
    result = {
        "target_splits": target_groups,
        "source_pretrain": {"validation": selection["source_pretrain"], "test": source_test},
        "zero_shot": {"kinematics": zero_shot["controlled"], "contact": zero_shot["contact"]},
        "calib_level": {"validation": calibration, "kinematics": calibrated["controlled"], "contact": calibrated["contact"]},
        "calib_level_ukf": {"ukf": ukf, "kinematics": calibrated["controlled_ukf_hip"], "contact": calibrated["contact"]},
        "s014_oracle": {
            "validation": selection["s014_oracle"], "ukf": oracle_ukf,
            "kinematics": oracle_test["controlled_ukf_hip"], "contact": oracle_test["contact"],
        },
        "contact_readout": "EMG-controlled latent states before the hip UKF update",
    }
    plot_exp_b(result, source, calibrated_steps, outdir)
    return result, {
        "source_pretrain": source_steps, "zero_shot": zero_steps,
        "calib_level": calibrated_steps, "s014_oracle": oracle_steps,
    }


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True)
    (outdir / "models").mkdir()
    configure_paper_style()
    banks = {}
    splits = {}
    if args.mode in ("all", "exp_a"):
        splits["s001"] = subject_groups("S001")
        bank_a, stats_a = prepare_subject_splits(splits["s001"], args.frontend)
        banks.update(s001_3b_base=bank_a, s001_3b_unified=bank_a)
    if args.mode in ("all", "exp_b"):
        splits["source_pretrain"] = {subject: subject_groups(subject) for subject in SOURCE_SUBJECTS}
        splits["s014_oracle"] = subject_groups(TARGET_SUBJECT)
        banks["source_pretrain"], source_stats = prepare_multisubject_splits(SOURCE_SUBJECTS, args.frontend)
        banks["s014_oracle"], oracle_stats = prepare_subject_splits(splits["s014_oracle"], args.frontend)
    fit_splits = {name: {key: bank[key] for key in ("train", "valid")} for name, bank in banks.items()}
    if args.mode == "all" and args.workers > 1 and args.device == "cpu" and not args.smoke:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {name: pool.submit(train_flow, name, split, args, outdir) for name, split in fit_splits.items()}
            selection = {name: future.result() for name, future in futures.items()}
    else:
        selection = {name: train_flow(name, split, args, outdir) for name, split in fit_splits.items()}

    # Process-noise selection must use the same RNG state in serial and parallel runs.
    torch.manual_seed(args.seed)
    summary = {
        "config": {**vars(args), "contact_horizons": CONTACT_HORIZONS, "braid_horizons": BRAID_HORIZONS,
                   "ukf_qu_grid": UKF_QU_GRID, "braid_frontend": "rect_only_5ms"},
        "splits": splits,
        "step_counts": {name: {split: len(samples) for split, samples in bank.items()} for name, bank in banks.items()},
        "joints": ["hip", "knee"],
    }
    trajectories = {}
    if args.mode in ("all", "exp_a"):
        summary["exp_a"], trajectories["exp_a"] = run_exp_a(bank_a, stats_a, selection, args, outdir)
    if args.mode in ("all", "exp_b"):
        summary["exp_b"], trajectories["exp_b"] = run_exp_b(banks, source_stats, oracle_stats, selection, args, outdir)
    np.savez_compressed(outdir / "trajectories.npz", **{
        f"{experiment}/{config}/{step}/{field}": data
        for experiment, configs in trajectories.items() for config, steps in configs.items()
        for step, fields in steps.items() for field, data in fields.items()
    })
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
