import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.io import loadmat
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_phase1 import make_batch
from src.cebra_ukf import MultiSubjectCPGFlow, ResidualReadin, calibrate_process_q, phase_contrastive_loss, run_augmented_ukf
from src.data import CACHE_SCENES, RAW_CACHE, SCENES, StepSample, prepare_splits
from src.metrics import motion_metrics, summarize_by_scene


def trial_groups(mode: str, smoke: bool) -> dict[str, list[str]]:
    """Split whole trials before fitting EMG and angle statistics."""
    scenes = SCENES
    if mode == "s001_ablation":
        train_ids = valid_ids = test_ids = range(1, 2)
        test_trial = 5
    else:
        train_ids, valid_ids, test_ids = range(1, 14), range(18, 22), range(14, 17)
        test_trial = 2
        if smoke:
            train_ids, valid_ids, test_ids = range(1, 3), range(18, 19), range(14, 15)
            scenes = SCENES[:2]

    def trials(ids: range, selected_scenes: tuple[str, ...], numbers: range) -> list[str]:
        return [f"S{s:03d}/{scene}/Trial{i:02d}" for s in ids for scene in selected_scenes for i in numbers]

    groups = {
        "train": trials(train_ids, scenes, range(1, 4)),
        "valid": trials(valid_ids, scenes, range(4, 5)),
        "test": trials(test_ids, scenes, range(test_trial, test_trial + 1)),
    }
    if mode == "multisubject":
        groups["calibration"] = trials(test_ids, ("LevelWalking",), range(3, 6))
    return groups


def objective(
    model: MultiSubjectCPGFlow, samples: list[StepSample], *, sample_u: bool, beta: float, cebra_weight: float
) -> Tensor:
    """Score pose and frame-to-frame differences on each step's valid targets."""
    emg, lengths, target = make_batch(samples)
    out = model(emg, lengths, [sample.subject for sample in samples], sample_u=sample_u)
    mask = torch.arange(1, emg.size(1)) < lengths[:, None]
    error = out["pred_ctrl"] - target
    pos = (error.square().mean(dim=-1).masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()
    vel_mask = mask[:, 1:]
    vel = error.diff(dim=1).square().mean(dim=-1).masked_fill(~vel_mask, 0)
    loss = pos + 5.0 * (vel.sum(dim=1) / vel_mask.sum(dim=1).clamp_min(1)).mean() + beta * out["kl"]
    if cebra_weight:
        phase = pad_sequence([sample.phase[1:] for sample in samples], batch_first=True)
        loss = loss + cebra_weight * phase_contrastive_loss(out["z_ctrl"], phase, mask)
    return loss


def train_epoch(
    model: MultiSubjectCPGFlow, samples: list[StepSample], optimizer: torch.optim.Optimizer,
    batch_size: int, beta: float, cebra_weight: float,
) -> None:
    model.train()
    for indices in torch.randperm(len(samples)).split(batch_size):
        optimizer.zero_grad()
        loss = objective(model, [samples[i] for i in indices], sample_u=True, beta=beta, cebra_weight=cebra_weight)
        loss.backward()
        clip_grad_norm_(optimizer.param_groups[0]["params"], 5.0)
        optimizer.step()


def fit_source(
    bank: dict[str, list[StepSample]], args: argparse.Namespace, cebra_weight: float
) -> tuple[MultiSubjectCPGFlow, int, float]:
    """Select a checkpoint using the same predictive validation objective for both weights."""
    torch.manual_seed(args.seed)
    model = MultiSubjectCPGFlow(sorted({sample.subject for sample in bank["train"]}))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score = float("inf")
    valid_batches = [bank["valid"][i:i + args.batch_size] for i in range(0, len(bank["valid"]), args.batch_size)]
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, bank["train"], optimizer, args.batch_size, 0.02 * (1 - 0.99**epoch), cebra_weight)
        if epoch % 10 == 0 or epoch == args.epochs or args.smoke:
            model.eval()
            with torch.no_grad():
                score = sum(
                    len(batch) * objective(model, batch, sample_u=False, beta=0.02, cebra_weight=0).item()
                    for batch in valid_batches
                ) / len(bank["valid"])
            print(f"cebra_weight={cebra_weight:g} epoch={epoch} val_obj={score:.6f}", flush=True)
            if score < best_score:
                best_epoch, best_score = epoch, score
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_score


def calibrate_readin(
    model: MultiSubjectCPGFlow, subject: str, samples: list[StepSample], args: argparse.Namespace
) -> list[str]:
    """Fit only the held-out subject's new readin using that subject's flat trials."""
    model.requires_grad_(False)
    model.adapters[subject] = ResidualReadin()
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    optimizer = torch.optim.Adam(model.adapters[subject].parameters(), lr=args.lr)
    for _ in range(args.cal_epochs):
        train_epoch(model, samples, optimizer, args.batch_size, 0.02, 0)
    model.eval()
    return [name for name, value in model.named_parameters() if not torch.equal(value, before[name])]


def load_hip_velocities(
    trial_ids: list[str], dt: float, hip_sd: float
) -> dict[str, Tensor]:
    """Differentiate native 100 Hz hip angles before selecting the scored frames."""
    velocities = {}
    for trial_id in trial_ids:
        subject, scene, trial = trial_id.split("/")
        cache_name = f"{subject}_{CACHE_SCENES.get(scene, scene)}_{trial}.mat"
        steps = loadmat(RAW_CACHE / cache_name, variable_names=["steps"], simplify_cells=True)["steps"]
        steps = sorted([steps] if isinstance(steps, dict) else steps, key=lambda step: int(step["target_frame"][0]))
        for i, step in enumerate(steps, start=1):
            hip = np.asarray(step["motion_deg"], dtype=np.float32)[:, 0]
            velocity = np.diff(hip, prepend=hip[0]) / (dt * hip_sd)
            velocities[f"{trial_id}/Step{i:02d}"] = torch.from_numpy(velocity[1:])
    return velocities


@torch.no_grad()
def evaluate(
    model: MultiSubjectCPGFlow, samples: list[StepSample], stats: dict[str, np.ndarray],
    modes: tuple[str, ...], velocities: dict[str, Tensor], q_diag: Tensor, r_diag: Tensor,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Score open-loop and filtered trajectories against native motion in degrees."""
    core = model.model
    records: dict[str, list[dict]] = {mode: [] for mode in modes}
    trajectories = {}
    for sample in samples:
        out = model(sample.emg[None], torch.tensor([len(sample.emg)]), [sample.subject], sample_u=False)
        hip = sample.angle_std[:, 0]
        controls = out["u_mean"][0]
        trajectory = {"truth_deg": sample.angle_deg}
        for mode in modes:
            if mode in ("autonomous", "controlled"):
                prediction = out["pred_auto" if mode == "autonomous" else "pred_ctrl"][0]
            else:
                hip_only = mode == "controlled_ukf_hip"
                control = torch.zeros_like(controls) if mode == "autonomous_ukf_hip_vel" else controls
                z, slow = run_augmented_ukf(
                    core, out["z0"][0], control, hip,
                    None if hip_only else velocities[sample.name][:len(hip)],
                    q_diag, r_diag[:1] if hip_only else r_diag,
                )
                trajectory[f"{mode}_z"] = z.numpy()
                trajectory[f"{mode}_u_slow"] = slow.numpy()
                prediction = core.readout(z)
            pred_deg = prediction.numpy() * stats["angle_sd"] + stats["angle_mean"]
            trajectory[f"{mode}_deg"] = pred_deg
            records[mode].append({"scene": sample.scene, **motion_metrics(sample.angle_deg, pred_deg)})
        trajectories[sample.name] = trajectory
    return {mode: summarize_by_scene(rows) for mode, rows in records.items()}, trajectories


def plot_s001(
    metrics: dict, trajectories: dict[str, dict[str, np.ndarray]], dt: float, outdir: Path
) -> None:
    """Compare knee trajectories by scene and summarize errors and roughness."""
    sys.path.insert(0, "C:/Users/26472/.codex/skills/nature-figure/scripts")
    from user_paper_style import COLORS, configure_paper_style, save_paper_png

    configure_paper_style()
    styles = {
        "truth": ("Measured", COLORS["truth"], "-"),
        "controlled": ("EMG", COLORS["primary"], "-"),
        "controlled_ukf_hip_vel": ("EMG + UKF (hip + vel)", COLORS["tertiary"], "-"),
        "autonomous_ukf_hip_vel": ("Autonomous + UKF (hip + vel)", COLORS["secondary"], "--"),
        "autonomous": ("Autonomous", COLORS["orange"], "-"),
        "controlled_ukf_hip": ("EMG + UKF (hip)", COLORS["purple"], "-"),
    }
    fig, axes = plt.subplots(5, 1, figsize=(10.5, 11.0), layout="constrained")
    for i, (scene, ax) in enumerate(zip(SCENES, axes)):
        step = next(step for name, step in trajectories.items() if name.split("/")[1] == scene)
        time_s = np.arange(1, len(step["truth_deg"]) + 1) * dt
        for mode in ("truth", "controlled", "controlled_ukf_hip_vel", "autonomous_ukf_hip_vel"):
            label, color, line_style = styles[mode]
            ax.plot(time_s, -step[f"{mode}_deg"][:, 1], color=color, linestyle=line_style, label=label)
        ax.set_title(scene)
        ax.set_ylabel("Knee (deg)")
        ax.text(0.01, 0.97, chr(97 + i), transform=ax.transAxes, weight="bold", va="top")
    axes[-1].set_xlabel("Time (s)")
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.68), frameon=False)
    save_paper_png(fig, outdir / "fig1_ukf_knee_trajectories.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    positions = np.arange(len(SCENES))
    width = 0.16
    for i, (ax, field, ylabel) in enumerate(zip(
        axes, ("rmse_deg", "jerk_rms_deg_s3"), ("Knee RMSE (deg)", "Knee jerk RMS (deg/s³)")
    )):
        for j, (mode, scores) in enumerate(metrics.items()):
            label, color, _ = styles[mode]
            ax.bar(positions + (j - 2) * width, [scores[scene][field][1] for scene in SCENES],
                   width, color=color, label=label)
        ax.set_xticks(positions, ["Level", "Ramp up", "Ramp down", "Stair up", "Stair down"], rotation=24, ha="right")
        ax.set_ylabel(ylabel)
        ax.text(0.01, 0.97, chr(97 + i), transform=ax.transAxes, weight="bold", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside upper center", frameon=False)
    save_paper_png(fig, outdir / "fig2_ukf_metrics.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Phase 2 gait alignment and UKF.")
    parser.add_argument("--mode", choices=("s001_ablation", "multisubject"), default="s001_ablation")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--cal-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cebra-weight", type=float, default=0.1)
    parser.add_argument("--hip-noise-deg", type=float, default=2.0)
    parser.add_argument("--hip-vel-noise-deg-s", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", default="runs/v0.2.0_phase2_s001")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = args.cal_epochs = 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if any(outdir.iterdir()):
        parser.error(f"output directory must be empty: {outdir}")
    torch.set_num_threads(1)

    groups = trial_groups(args.mode, args.smoke)
    bank, stats = prepare_splits(groups)
    summary = {
        "config": vars(args),
        "trials": groups,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
    }
    is_ablation = args.mode == "s001_ablation"
    weights = tuple(dict.fromkeys((0.0, args.cebra_weight))) if is_ablation else (args.cebra_weight,)
    source_runs = {weight: fit_source(bank, args, weight) for weight in weights}
    best_weight = min(source_runs, key=lambda weight: source_runs[weight][2])
    model = source_runs[best_weight][0]
    q_diag = calibrate_process_q(model, bank["valid"], [s.subject for s in bank["valid"]])
    r_diag = torch.tensor([args.hip_noise_deg, args.hip_vel_noise_deg_s]).div(float(stats["angle_sd"][0])).square()
    velocities = load_hip_velocities(groups["test"], model.model.dt, stats["angle_sd"][0])
    summary.update(best_cebra_weight=best_weight, q_diag=q_diag.tolist(), r_diag=r_diag.tolist())
    checkpoint = {"source": model.state_dict(), "stats": {key: torch.as_tensor(value) for key, value in stats.items()}}
    archive = {}
    summary["source_runs"] = {}
    for weight, (candidate, epoch, score) in source_runs.items():
        entry = {"best_epoch": epoch, "val_objective": score}
        summary["source_runs"][str(weight)] = entry
        if is_ablation:
            modes = ("autonomous", "autonomous_ukf_hip_vel", "controlled", "controlled_ukf_hip", "controlled_ukf_hip_vel")
            if weight != best_weight:
                modes = ("controlled",)
            metrics, trajectories = evaluate(candidate, bank["test"], stats, modes, velocities, q_diag, r_diag)
            entry["test"] = metrics
            archive.update({f"cebra_{weight:g}/{name}/{field}": value
                            for name, step in trajectories.items() for field, value in step.items()})
            if weight == best_weight:
                plot_s001(metrics, trajectories, model.model.dt, outdir)

    if not is_ablation:
        summary["test"] = {}
        checkpoint["calibrated_adapters"] = {}
        for subject in sorted({sample.subject for sample in bank["test"]}):
            test_samples = [sample for sample in bank["test"] if sample.subject == subject]
            calibration = [sample for sample in bank["calibration"] if sample.subject == subject]
            zero, zero_steps = evaluate(model, test_samples, stats, ("controlled",), velocities, q_diag, r_diag)
            updated = calibrate_readin(model, subject, calibration, args)
            metrics, steps = evaluate(
                model, test_samples, stats, ("controlled", "controlled_ukf_hip_vel"), velocities, q_diag, r_diag
            )
            summary["test"][subject] = {
                "zero_shot": zero["controlled"],
                "scenario_a": metrics["controlled"],
                "scenario_a_ukf": metrics["controlled_ukf_hip_vel"],
                "updated_parameters": updated,
            }
            checkpoint["calibrated_adapters"][subject] = model.adapters[subject].state_dict()
            archive.update({f"{name}/{field}": value for name, step in steps.items() for field, value in step.items()})
            archive.update({f"{name}/zero_shot_deg": step["controlled_deg"] for name, step in zero_steps.items()})

    torch.save(checkpoint, outdir / "best.pt")
    np.savez_compressed(outdir / "trajectories.npz", **archive)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
