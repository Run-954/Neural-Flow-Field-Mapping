"""Train and compare the four v0.8.2 causal topology variants on S001."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path.home() / ".codex/skills/nature-figure/scripts"))

from scripts.run_phase5_v050 import FlowBatch, flow_batch, kinematic_loss, step_mse
from src.data import CHANNELS, RAW_CACHE, SCENES
from src.metrics import motion_metrics
from src.topology_variants import VARIANTS, CausalTopologyHopfFlow, run_topology_ukf, select_topology_ukf_qu
from src.unified_data import GAIT120_ROOT, UnifiedStep, _load_trial, contact_metrics, prepare_subject_splits, subject_groups
from src.unified_model import UKF_QU_GRID, contact_prediction_loss
from user_paper_style import COLORS, configure_paper_style, save_paper_png

FS_HZ = 100.0
KL_MAX, VEL_WEIGHT, AUTO_WEIGHT, DIFFEO_REG, AUX_VEL_WEIGHT = 0.05, 5.0, 0.2, 1e-3, 0.2
PRED_CONTACT, ORACLE_CONTACT = "a3_emg_pred_contact", "a3_oracle_contact"
EMG_ONLY, HIP_UKF = "emg_only", "hip_ukf"
LABELS = {
    "base_2d": "Base 2D",
    "a1_immersion3d": "A1 3D Immersion",
    "a2_cylindrical3d": "A2 3D Cylindrical",
    PRED_CONTACT: "A3 Contact-Gate (EMG)",
    ORACLE_CONTACT: "A3 Contact-Gate (Oracle)",
}
PALETTE = dict(zip(LABELS, (COLORS[k] for k in ("primary", "secondary", "tertiary", "purple", "orange"))))
SCENE_LABELS = ("Level walking", "Ramp ascent", "Ramp descent", "Stair ascent", "Stair descent")
ROUNDTRIP_SPACE = {
    "base_2d": "2D angle readout",
    "a1_immersion3d": "2D latent via full 3D lifted readout",
    "a2_cylindrical3d": "3D latent via full 3D diffeomorphism",
    "a3_contact_gate": "2D planar component before gating",
}


def hip_velocity_deg_s(samples: list[UnifiedStep]) -> list[Tensor]:
    """Use the native preceding hip angle, including the unscored IC frame."""
    trial_steps = {}
    velocities = []
    for sample in samples:
        trial, step_name = sample.name.rsplit("/", 1)
        if trial not in trial_steps:
            raw_steps = _load_trial(trial, RAW_CACHE)["steps"]
            steps = [raw_steps] if isinstance(raw_steps, dict) else raw_steps
            trial_steps[trial] = sorted(steps, key=lambda step: int(step["target_frame"][0]))
        step = trial_steps[trial][int(step_name.removeprefix("Step")) - 1]
        hip = np.asarray(step["motion_deg"], dtype=np.float32)[:len(sample.emg), 0]
        if len(hip) != len(sample.emg) or not np.array_equal(hip[1:], sample.angle_deg[:, 0]):
            raise ValueError(f"{sample.name} hip velocity requires native angles aligned to the scored frames")
        velocities.append(torch.from_numpy(np.diff(hip) * FS_HZ))
    return velocities


def flow_loss(
    model: CausalTopologyHopfFlow, batch: FlowBatch, hip_vel_std: Tensor,
    *, kl_weight: float, contact_weight: float, sample_u: bool,
) -> Tensor:
    output = model(batch.emg, batch.lengths, sample_u=sample_u)
    z = output["z_ctrl"]
    readout = output["read_ctrl"]
    loss = (
        kinematic_loss({"pred_ctrl": readout[..., :2]}, batch, VEL_WEIGHT)
        + AUTO_WEIGHT * step_mse(output["pred_auto"] - batch.angles, batch.mask)
        + kl_weight * output["kl"]
        + DIFFEO_REG * model.diffeo_readout.deformation_energy(z[batch.mask])
        + contact_weight * contact_prediction_loss(model.predict_contact_logits(z), batch.contact, batch.mask)
    )
    if readout.size(-1) == 3:
        loss = loss + AUX_VEL_WEIGHT * step_mse(readout[..., 2:] - hip_vel_std, batch.mask)
    return loss


def train_variant(
    variant: str, train_samples: list[UnifiedStep], valid_samples: list[UnifiedStep],
    hip_vel_std: dict[str, Tensor], stats: dict, args: argparse.Namespace,
) -> dict:
    """Fit from scratch on Train and restore the minimum fixed-KL Valid objective."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = CausalTopologyHopfFlow(variant)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    device = torch.device("cpu")
    train, valid = [flow_batch(samples, device) for samples in (train_samples, valid_samples)]
    contact_weight = 0.10 if variant == "a3_contact_gate" else 0.04
    best_state, best_loss, best_epoch = None, float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        train_loss = flow_loss(
            model, train, hip_vel_std["train"], kl_weight=KL_MAX * (1 - 0.99**epoch),
            contact_weight=contact_weight, sample_u=True,
        )
        if not torch.isfinite(train_loss):
            raise RuntimeError(f"{variant} epoch {epoch} requires a finite Train objective")
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            valid_loss = flow_loss(
                model, valid, hip_vel_std["valid"], kl_weight=KL_MAX,
                contact_weight=contact_weight, sample_u=False,
            ).item()
        if np.isfinite(valid_loss) and valid_loss < best_loss:
            best_state, best_loss, best_epoch = deepcopy(model.state_dict()), valid_loss, epoch
        if epoch in (1, args.epochs) or epoch % 50 == 0:
            print(f"{variant} epoch {epoch}/{args.epochs} Train {train_loss.item():.5f} Valid {valid_loss:.5f}", flush=True)
    if best_state is None:
        raise RuntimeError(f"{variant} requires at least one finite Valid objective for checkpoint selection")
    selection = {"best_epoch": best_epoch, "valid_loss": best_loss, "contact_weight": contact_weight}
    torch.save(
        {"variant": variant, "state_dict": best_state, "stats": stats, "selection": selection},
        args.outdir / "models" / f"{variant}.pt",
    )
    return selection


def score_predictions(samples: list[UnifiedStep], predictions: dict[str, np.ndarray], probs: Tensor) -> dict:
    """Average metrics across steps within scene, then give all five scenes equal weight."""
    steps = {}
    horizon = round(0.100 * FS_HZ)
    for i, sample in enumerate(samples):
        length = len(sample.angle_deg)
        contact = contact_metrics(sample.contact[horizon:].numpy(), probs[i, :length - horizon].numpy())
        steps[sample.name] = {
            **motion_metrics(sample.angle_deg, predictions[sample.name], fs=FS_HZ),
            "contact_100ms_f1": contact["f1"],
            "contact_100ms_auroc": contact["auroc"],
        }

    def mean_rows(rows: list[dict]) -> dict:
        summary = {}
        for key in rows[0]:
            values = np.asarray([row[key] for row in rows], dtype=float)
            count = np.isfinite(values).sum(axis=0)
            total = np.where(np.isfinite(values), values, 0).sum(axis=0)
            summary[key] = np.where(count > 0, total / np.maximum(count, 1), np.nan).tolist()
        return summary

    scenes = {
        scene: mean_rows([steps[sample.name] for sample in samples if sample.scene == scene])
        for scene in SCENES
    }
    return {**scenes, "macro": mean_rows(list(scenes.values())), "steps": steps}


@torch.no_grad()
def evaluate_variant(
    variant: str, valid: FlowBatch, test: FlowBatch, samples: list[UnifiedStep],
    stats: dict, args: argparse.Namespace,
) -> tuple[dict, dict, dict]:
    checkpoint = torch.load(args.outdir / "models" / f"{variant}.pt", weights_only=True)
    model = CausalTopologyHopfFlow(variant).double().eval()
    model.load_state_dict(checkpoint["state_dict"])
    angle_mean = torch.tensor(stats["angle_mean"], dtype=torch.float64)
    angle_sd = torch.tensor(stats["angle_sd"], dtype=torch.float64)
    r_var = (args.hip_obs_std_deg / angle_sd[0].item()) ** 2
    valid_mean = model(valid.emg.double(), valid.lengths, sample_u=False)
    # Use one reproducible posterior sample to estimate state transition variance on Valid.
    torch.manual_seed(args.seed)
    sampled = model(valid.emg.double(), valid.lengths, sample_u=True)
    prior = torch.cat((sampled["z0"][:, None], sampled["z_ctrl"][:, :-1]), dim=1)
    residual = sampled["z_ctrl"][valid.mask] - model.step(prior[valid.mask], sampled["u_mean"][valid.mask])
    q_z = residual.var(dim=0, unbiased=False).clamp_min(1e-4)
    q_u, q_diag, valid_scores = select_topology_ukf_qu(
        model, valid_mean["z0"], valid_mean["u_mean"], valid.angles, q_z, valid.mask,
        knee_sd_deg=angle_sd[1].item(), r_var=r_var,
    )
    output = model(test.emg.double(), test.lengths, sample_u=False)
    eval_modes = {variant: None}
    if variant == "a3_contact_gate":
        eval_modes = {PRED_CONTACT: None, ORACLE_CONTACT: test.contact.double()}
    reports, arrays, roundtrips = {}, {}, {}
    horizon_index = model.contact_horizons.index(round(0.100 * FS_HZ))
    for name, override in eval_modes.items():
        filtered, _ = run_topology_ukf(
            model, output["z0"], output["u_mean"], test.angles[..., 0],
            q_diag, r_var, contact_override=override,
        )
        reports[name], arrays[name], roundtrips[name] = {}, {}, {}
        for mode, latent in ((EMG_ONLY, output["z_ctrl"]), (HIP_UKF, filtered)):
            degrees = (model.decode(latent, override) * angle_sd + angle_mean).numpy()
            predictions = {sample.name: degrees[i, :len(sample.angle_deg)] for i, sample in enumerate(samples)}
            probs = model.predict_contact_logits(latent)[..., horizon_index, :].sigmoid()
            reports[name][mode] = score_predictions(samples, predictions, probs)
            arrays[name][mode] = predictions
            points = latent[test.mask]
            readout = model.diffeo_readout
            error = readout.roundtrip_error(points).item()
            roundtrips[name][mode] = error
            if variant == "a2_cylindrical3d":
                max_error = (readout.inverse(readout(points)) - points).norm(dim=-1).max().item()
                if not max_error < 1e-4:
                    raise RuntimeError(f"{name}/{mode} 3D roundtrip requires max error < 1e-4, got {max_error:g}")
                roundtrips[name][f"{mode}_max"] = max_error

    metadata = {
        "q_u": q_u, "q_diag": q_diag.tolist(), "valid_knee_rmse_deg_by_q_u": valid_scores,
        "ukf_state_dim": len(q_diag), "roundtrip_space": ROUNDTRIP_SPACE[variant],
        "roundtrip_latent_units": roundtrips,
    }
    print(f"{variant} Valid-selected q_u={q_u:g} | UKF dim={len(q_diag)}", flush=True)
    return reports, arrays, metadata


def plot_comparison(results: dict, outdir: Path) -> None:
    """Show all five evaluated paths on a common degree scale."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.20, top=0.77, wspace=0.20)
    x = np.arange(len(SCENES) + 1)
    width = 0.15
    for ax, letter, mode, title in zip(axes, "ab", (EMG_ONLY, HIP_UKF), ("EMG only", "EMG + latent Hip-UKF")):
        for i, (key, label) in enumerate(LABELS.items()):
            values = [results[key][mode][scene]["rmse_deg"][1] for scene in (*SCENES, "macro")]
            ax.bar(x + (i - 2) * width, values, width, color=PALETTE[key], label=label)
        ax.set_xticks(x, ["Level\nwalking", "Ramp\nascent", "Ramp\ndescent", "Stair\nascent", "Stair\ndescent", "Macro"])
        ax.set_title(title)
        ax.axvline(4.5, color="0.83", lw=1, zorder=0)
        ax.text(-0.10, 1.08, letter, transform=ax.transAxes, weight="bold", fontsize=15)
    axes[0].set_ylabel("Knee RMSE (°)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False)
    save_paper_png(fig, outdir / "fig1_v082_self_intersection_comparison.png", dpi=400)


def measured_crossing(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Find nonadjacent intersecting segments, preferring transverse crossings."""
    starts = points[:-1]
    vectors = np.diff(points, axis=0)
    i, j = np.triu_indices(len(vectors), k=max(5, len(vectors) // 8))
    offset = starts[j] - starts[i]
    left, right = vectors[i], vectors[j]
    determinant = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    nonparallel = np.abs(determinant) > 1e-8
    divisor = np.where(nonparallel, determinant, 1)
    t = (offset[:, 0] * right[:, 1] - offset[:, 1] * right[:, 0]) / divisor
    u = (offset[:, 0] * left[:, 1] - offset[:, 1] * left[:, 0]) / divisor
    crossing = nonparallel & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    if crossing.any():
        sine = np.abs(determinant) / np.maximum(np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-8)
        # Suppress crossings between nearly stationary segments.
        extent = np.minimum(np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1))
        scores = np.where(crossing, sine * extent, -np.inf)
        k = int(scores.argmax())
        return starts[i[k]] + t[k] * left[k], float(scores[k])
    return None


def plot_portraits(samples: list[UnifiedStep], arrays: dict, outdir: Path) -> dict:
    """Select steps using measured geometry and plot native-time Hip-UKF outputs."""
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.0))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.105, top=0.83, wspace=0.34, hspace=0.53)
    signs = np.array([1.0, -1.0])  # Gait120 knee convention, plotted as positive flexion.
    selection = {}
    for column, (scene, title) in enumerate(zip(SCENES[1:], SCENE_LABELS[1:])):
        options = [sample for sample in samples if sample.scene == scene]
        crossings = [(sample, measured_crossing(sample.angle_deg * signs)) for sample in options]
        found = [(sample, crossing) for sample, crossing in crossings if crossing is not None]
        sample, crossing = max(found, key=lambda item: item[1][1]) if found else (options[0], None)
        phase_ax, time_ax = axes[:, column]
        truth = sample.angle_deg * signs
        time = np.arange(1, len(truth) + 1) / FS_HZ
        traces = [("Measured", "0.30", truth, "-", 2.6)]
        for key, style in zip((key for key in LABELS if key != ORACLE_CONTACT), ("--", "-", "-.", ":")):
            traces.append((LABELS[key], PALETTE[key], arrays[key][HIP_UKF][sample.name] * signs, style, 2.0))
        for label, color, points, style, width in traces:
            phase_ax.plot(*points.T, style, color=color, label=label, lw=width)
            time_ax.plot(time, points[:, 1], style, color=color, lw=width)
        center = None
        if crossing is not None:
            center, _ = crossing
            half_width = np.maximum(0.36 * np.ptp(truth, axis=0), 4.0)
            phase_ax.set(xlim=(center[0] - half_width[0], center[0] + half_width[0]),
                         ylim=(center[1] - half_width[1], center[1] + half_width[1]))
        selection[scene] = {"step": sample.name, "crossing_hip_knee_flexion_deg": None if center is None else center.tolist()}
        phase_ax.set(title=title, xlabel="Hip angle (°)")
        time_ax.set(xlabel="Time within step (s)")
        for ax, letter in zip((phase_ax, time_ax), ("abcd"[column], "efgh"[column])):
            ax.text(-0.10, 1.08, letter, transform=ax.transAxes, weight="bold", fontsize=15)
    for ax in axes[:, 0]:
        ax.set_ylabel("Knee flexion (°)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.98), ncol=5, frameon=False)
    save_paper_png(fig, outdir / "fig2_v082_figure8_portraits.png", dpi=400)
    return selection


def json_ready(value: object) -> object:
    """Represent undefined metrics as JSON null."""
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", default="rect_only_5ms", choices=("rect_only_5ms",))
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--outdir", type=Path, default=Path("runs/v0.8.2_3d_immersion_contact_gate"))
    parser.add_argument("--smoke", action="store_true", help="Run 10 epochs per variant on one CPU worker.")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.workers = 10, 1
    if min(args.epochs, args.workers, args.lr, args.hip_obs_std_deg) <= 0:
        parser.error("epochs, workers, lr and hip-obs-std-deg must be positive")
    args.outdir = (ROOT / args.outdir).resolve()
    if not args.outdir.is_relative_to(ROOT):
        parser.error("outdir must be inside the v0.8.2 worktree")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    groups = subject_groups("S001")
    samples, raw_stats = prepare_subject_splits(groups, args.frontend)
    hip_velocity = {split: hip_velocity_deg_s(samples[split]) for split in ("train", "valid")}
    train_velocity = torch.cat(hip_velocity["train"])
    vel_mean = train_velocity.mean().item()
    vel_sd = train_velocity.std(unbiased=False).clamp_min(1e-6).item()
    hip_vel_std = {
        split: pad_sequence([(values[:, None] - vel_mean) / vel_sd for values in rows], batch_first=True)
        for split, rows in hip_velocity.items()
    }
    stats = {key: value.tolist() for key, value in raw_stats.items()}
    stats.update(hip_vel_mean_deg_s=vel_mean, hip_vel_sd_deg_s=vel_sd)
    (args.outdir / "models").mkdir(parents=True, exist_ok=False)
    git = {
        key: subprocess.check_output(["git", *command], cwd=ROOT, text=True).strip()
        for key, command in (("commit", ("rev-parse", "HEAD")), ("status", ("status", "--porcelain")))
    }
    print(f"S001 native 100 Hz step counts { {key: len(rows) for key, rows in samples.items()} }", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            variant: pool.submit(train_variant, variant, samples["train"], samples["valid"], hip_vel_std, stats, args)
            for variant in VARIANTS
        }
        training = {variant: result.result() for variant, result in futures.items()}

    valid, test = (flow_batch(samples[key], torch.device("cpu")) for key in ("valid", "test"))
    results, arrays, calibrations = {}, {}, {}
    for variant in VARIANTS:
        report, predictions, calibrations[variant] = evaluate_variant(variant, valid, test, samples["test"], stats, args)
        results.update(report)
        arrays.update(predictions)
    configure_paper_style()
    plot_comparison(results, args.outdir)
    portraits = plot_portraits(samples["test"], arrays, args.outdir)
    summary = {
        "subject": "S001", "encoder": "online_causal_gru", "sample_rate_hz": FS_HZ,
        "channels": CHANNELS, "joint_order": ["hip", "knee"], "trial_splits": groups,
        "raw_cache": str(RAW_CACHE), "gait_root": str(GAIT120_ROOT),
        "steps": {split: [sample.name for sample in rows] for split, rows in samples.items()},
        "stats_train_only": stats, "config": {**vars(args), "outdir": str(args.outdir),
            "kl_max": KL_MAX, "vel_weight": VEL_WEIGHT, "auto_weight": AUTO_WEIGHT,
            "diffeo_reg": DIFFEO_REG, "aux_vel_weight": AUX_VEL_WEIGHT, "ukf_qu_grid": UKF_QU_GRID},
        "git": {**git, "dirty": bool(git["status"])}, "torch_version": str(torch.__version__),
        "training": training, "ukf_calibration": calibrations,
        "metric_aggregation": "equal steps per scene, equal scenes in macro, undefined metrics excluded",
        "contact_labels": "heel/toe speed < 0.35 m/s, bilateral TRC-derived ZUPT",
        "oracle_ukf": "uses current-frame ZUPT in both hip observation and angle decoding; q_u shared with predicted contact",
        "portrait_steps": portraits, "results": results,
    }
    (args.outdir / "summary.json").write_text(json.dumps(json_ready(summary), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved v0.8.2 results to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
