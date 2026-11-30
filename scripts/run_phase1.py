import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SCENES, StepSample, prepare_splits, s001_multiscene_groups
from src.metrics import motion_metrics, summarize_by_scene
from src.model import CPGFlowModel


def make_batch(samples: list[StepSample]) -> tuple[Tensor, Tensor, Tensor]:
    """Pad EMG and frame-two targets independently and retain EMG lengths."""
    emg = pad_sequence([sample.emg for sample in samples], batch_first=True)
    lengths = torch.tensor([len(sample.emg) for sample in samples])
    target = pad_sequence([sample.angle_std for sample in samples], batch_first=True)
    return emg, lengths, target


def objectives(
    model: CPGFlowModel, batch: tuple[Tensor, Tensor, Tensor], *, sample_u: bool
) -> tuple[Tensor, Tensor, Tensor]:
    emg, lengths, target = batch
    output = model(emg, lengths, sample_u=sample_u)
    mask = torch.arange(1, emg.size(1)) < lengths[:, None]
    error = output["pred_ctrl"] - target
    pos = (error.square().mean(dim=-1).masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()
    vel_mask = mask[:, 1:]
    vel_error = error.diff(dim=1).square().mean(dim=-1).masked_fill(~vel_mask, 0)
    vel = (vel_error.sum(dim=1) / vel_mask.sum(dim=1).clamp_min(1)).mean()
    return pos, vel, output["kl"]


@torch.no_grad()
def evaluate(
    model: CPGFlowModel, samples: list[StepSample], stats: dict
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    emg, lengths, _ = make_batch(samples)
    output = model(emg, lengths, sample_u=False)
    metrics: dict[str, list[dict]] = {"autonomous": [], "controlled": []}
    trajectories = {}
    for i, sample in enumerate(samples):
        n_frames = len(sample.angle_deg)
        step = {"truth_deg": sample.angle_deg, "z0": output["z0"][i].numpy()}
        for field in ("z_auto", "z_ctrl", "u_mean"):
            step[field] = output[field][i, :n_frames].numpy()
        for mode, field in (("autonomous", "pred_auto"), ("controlled", "pred_ctrl")):
            pred_deg = output[field][i, :n_frames].numpy() * stats["angle_sd"] + stats["angle_mean"]
            step[f"{mode}_deg"] = pred_deg
            metrics[mode].append({"scene": sample.scene, **motion_metrics(sample.angle_deg, pred_deg)})
        trajectories[sample.name] = step
    return {mode: summarize_by_scene(records) for mode, records in metrics.items()}, trajectories


@torch.no_grad()
def plot_summary(
    model: CPGFlowModel,
    trajectories: dict[str, dict[str, np.ndarray]],
    control_stats: dict,
    unseen_scene: str,
    path: Path,
) -> None:
    fig = plt.figure(figsize=(16, 5), layout="constrained")
    panels = fig.add_gridspec(1, 3, width_ratios=[1, 1.7, 1.2])
    field_ax = fig.add_subplot(panels[0])
    motion_axes = panels[1].subgridspec(2, 2).subplots(sharex="col")
    control_ax = fig.add_subplot(panels[2])

    representatives = {}
    for name, step in trajectories.items():
        representatives.setdefault(name.split("/")[1], step)
    grid = torch.linspace(-1.6, 1.6, 17)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    drift = model.autonomous_drift(torch.stack((x, y), dim=-1))
    field_ax.quiver(x.numpy(), y.numpy(), drift[..., 0].numpy(), drift[..., 1].numpy(), color="0.75")
    for i, scene in enumerate(SCENES):
        z = representatives[scene]["z_ctrl"]
        field_ax.plot(z[:, 0], z[:, 1], color=f"C{i}", label=scene)
    field_ax.set(title="Autonomous field and controlled trajectories", xlabel="State 1", ylabel="State 2", aspect="equal")
    field_ax.legend(fontsize=7)

    motion_scenes = ("LevelWalking", "StairAscent" if unseen_scene == "LevelWalking" else unseen_scene)
    for col, scene in enumerate(motion_scenes):
        step = representatives[scene]
        time_s = np.arange(1, len(step["truth_deg"]) + 1) * model.dt
        for row, joint in enumerate(("Hip", "Knee")):
            ax = motion_axes[row, col]
            for field, color, label in (
                ("truth_deg", "0.5", "Measured"),
                ("autonomous_deg", "tab:blue", "Autonomous"),
                ("controlled_deg", "tab:red", "Controlled"),
            ):
                ax.plot(time_s, step[field][:, row], color=color, label=label)
            if col == 0:
                ax.set_ylabel(f"{joint} (deg)")
        motion_axes[0, col].set_title(scene)
        motion_axes[1, col].set_xlabel("Time (s)")
    motion_axes[0, 0].legend(fontsize=7)

    ctrl_dim = len(control_stats[SCENES[0]]["mean"])
    positions = np.arange(ctrl_dim)
    bar_width = 0.8 / len(SCENES)
    for i, scene in enumerate(SCENES):
        values = control_stats[scene]
        offset = (i - (len(SCENES) - 1) / 2) * bar_width
        control_ax.bar(positions + offset, values["mean"], bar_width, yerr=values["std"], color=f"C{i}", capsize=2)
    control_ax.set_xticks(positions, [f"u{i + 1}" for i in positions])
    control_ax.set(title="Control input by scene", ylabel="Posterior mean ± SD")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and score the Phase 1 gait flow model on S001.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ctrl-dim", type=int, default=3)
    parser.add_argument("--kl-max", type=float, default=0.02)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--unseen-scene", choices=SCENES, default="StairAscent")
    parser.add_argument("--outdir", default="runs/v0.1.0_phase1_s001")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    epochs = 2 if args.smoke else args.epochs
    eval_every = 1 if args.smoke else 10
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bank, stats = prepare_splits(s001_multiscene_groups(args.unseen_scene))
    train = make_batch(bank["train"])
    valid = make_batch(bank["valid"])
    model = CPGFlowModel(ctrl_dim=args.ctrl_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pos, vel, kl = objectives(model, train, sample_u=True)
        beta = args.kl_max * (1.0 - 0.99**epoch)
        (pos + args.vel_weight * vel + beta * kl).backward()
        clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs < eval_every:
            model.eval()
            with torch.no_grad():
                pos, vel, kl = objectives(model, valid, sample_u=False)
                score = (pos + args.vel_weight * vel + args.kl_max * kl).item()
            print(f"epoch={epoch} val_obj={score:.6f}", flush=True)
            if score < best_score:
                best_score = score
                best_epoch = epoch
                torch.save(model.state_dict(), outdir / "best.pt")

    model.load_state_dict(torch.load(outdir / "best.pt", weights_only=True))
    model.eval()
    summary = {"config": {**vars(args), "epochs": epochs, "eval_every": eval_every}, "best_epoch": best_epoch}
    trajectories = {}
    archive = {}
    for split in ("test_seen", "test_unseen"):
        summary[split], steps = evaluate(model, bank[split], stats)
        trajectories.update(steps)
        archive.update({f"{split}/{name}/{field}": value for name, step in steps.items() for field, value in step.items()})

    control_stats = {}
    for scene in SCENES:
        controls = np.concatenate([step["u_mean"] for name, step in trajectories.items() if name.split("/")[1] == scene])
        control_stats[scene] = {
            "mean": controls.mean(axis=0).tolist(),
            "std": controls.std(axis=0).tolist(),
            "mean_l2_norm": float(np.linalg.norm(controls, axis=1).mean()),
        }
    summary["u_mean"] = control_stats
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(outdir / "trajectories.npz", **archive)
    plot_summary(model, trajectories, control_stats, args.unseen_scene, outdir / "phase1_summary.png")


if __name__ == "__main__":
    main()
