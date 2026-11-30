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
sys.path.insert(0, "C:/Users/26472/.codex/skills/nature-figure/scripts")
from user_paper_style import COLORS, configure_paper_style, save_paper_png
from src.data import SCENES, StepSample, prepare_splits, s001_allscenes_groups, s001_multiscene_groups
from src.metrics import motion_metrics, summarize_by_scene
from src.model import CPGFlowModel


def make_batch(samples: list[StepSample], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Pad EMG and frame-two targets independently, keeping lengths on CPU for packing."""
    emg = pad_sequence([sample.emg for sample in samples], batch_first=True)
    lengths = torch.tensor([len(sample.emg) for sample in samples])
    target = pad_sequence([sample.angle_std for sample in samples], batch_first=True)
    return emg.to(device), lengths, target.to(device)


def objectives(
    model: CPGFlowModel, batch: tuple[Tensor, Tensor, Tensor], *, sample_u: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return step-averaged controlled position and velocity, autonomous position, and OU KL."""
    emg, lengths, target = batch
    output = model(emg, lengths, sample_u=sample_u)
    mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]

    def position_mse(error: Tensor) -> Tensor:
        return (error.square().mean(dim=-1).masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()

    error = output["pred_ctrl"] - target
    pos = position_mse(error)
    auto_pos = position_mse(output["pred_auto"] - target)
    vel_mask = mask[:, 1:]
    vel_error = error.diff(dim=1).square().mean(dim=-1).masked_fill(~vel_mask, 0)
    vel = (vel_error.sum(dim=1) / vel_mask.sum(dim=1).clamp_min(1)).mean()
    return pos, vel, auto_pos, output["kl"]


@torch.no_grad()
def evaluate(
    model: CPGFlowModel, samples: list[StepSample], stats: dict
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    emg, lengths, _ = make_batch(samples, next(model.parameters()).device)
    output = model(emg, lengths, sample_u=False)
    metrics: dict[str, list[dict]] = {"autonomous": [], "controlled": []}
    trajectories = {}
    for i, sample in enumerate(samples):
        n_frames = len(sample.angle_deg)
        step = {"truth_deg": sample.angle_deg, "z0": output["z0"][i].cpu().numpy()}
        for field in ("z_auto", "z_ctrl", "u_mean"):
            step[field] = output[field][i, :n_frames].cpu().numpy()
        for mode, field in (("autonomous", "pred_auto"), ("controlled", "pred_ctrl")):
            pred_deg = output[field][i, :n_frames].cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
            step[f"{mode}_deg"] = pred_deg
            metrics[mode].append({"scene": sample.scene, **motion_metrics(sample.angle_deg, pred_deg)})
        trajectories[sample.name] = step
    return {mode: summarize_by_scene(records) for mode, records in metrics.items()}, trajectories


@torch.no_grad()
def plot_figures(
    model: CPGFlowModel,
    trajectories: dict[str, dict[str, np.ndarray]],
    control_stats: dict,
    outdir: Path,
) -> None:
    """Plot representative test steps, autonomous flow, and frame-wise control summaries."""
    configure_paper_style()

    representatives = {}
    for name, step in trajectories.items():
        representatives.setdefault(name.split("/")[1], step)

    fig, motion_axes = plt.subplots(5, 2, figsize=(12.0, 10.5), sharex="col")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.06, hspace=0.34, wspace=0.18)
    for row, scene in enumerate(SCENES):
        step = representatives[scene]
        time_s = np.arange(1, len(step["truth_deg"]) + 1) * model.dt
        for col, sign in enumerate((1, -1)):
            ax = motion_axes[row, col]
            # Native knee angles use the opposite sign from the display convention.
            truth_deg = sign * step["truth_deg"][:, col]
            ax.plot(time_s, truth_deg, color=COLORS["truth"], linewidth=4.2, label="Measured")
            ax.plot(time_s, truth_deg, color="#666666", linewidth=0.9)
            ax.plot(time_s, sign * step["controlled_deg"][:, col], color=COLORS["primary"],
                    linewidth=2.4, label="Controlled")
            ax.plot(time_s, sign * step["autonomous_deg"][:, col], color=COLORS["secondary"],
                    linewidth=1.8, linestyle="--", label="Autonomous")
            ax.text(0, 1.02, "abcdefghij"[2 * row + col], transform=ax.transAxes,
                    fontsize=15, fontweight="bold", va="bottom")
        motion_axes[row, 0].set_ylabel(f"{scene}\n(deg)")
    for col, title in enumerate(("Hip", "Knee (flexion positive)")):
        motion_axes[0, col].set_title(title)
        motion_axes[-1, col].set_xlabel("Time (s)")
    handles, labels = motion_axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    save_paper_png(fig, outdir / "fig1_trajectories.png", dpi=400)

    fig, (field_ax, control_ax) = plt.subplots(1, 2, figsize=(11.5, 4.8),
                                               gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.14, wspace=0.28)
    scene_colors = [COLORS[key] for key in ("primary", "secondary", "tertiary", "purple", "orange")]
    grid = torch.linspace(-1.6, 1.6, 17, device=next(model.parameters()).device)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    drift = model.autonomous_drift(torch.stack((x, y), dim=-1)).cpu().numpy()
    field_ax.quiver(x.cpu().numpy(), y.cpu().numpy(), drift[..., 0], drift[..., 1], color=COLORS["truth"])
    state_limit = 1.8
    for scene, color in zip(SCENES, scene_colors):
        z = representatives[scene]["z_ctrl"]
        field_ax.plot(z[:, 0], z[:, 1], color=color, linewidth=2.4, label=scene)
        state_limit = max(state_limit, 1.05 * np.abs(z).max())
    field_ax.set(title="Autonomous flow and paths", xlabel="State 1", ylabel="State 2",
                 xlim=(-state_limit, state_limit), ylim=(-state_limit, state_limit), aspect="equal")
    field_ax.set_box_aspect(1.0)

    ctrl_dim = len(control_stats[SCENES[0]]["mean"])
    positions = np.arange(ctrl_dim)
    bar_width = 0.8 / len(SCENES)
    for i, (scene, color) in enumerate(zip(SCENES, scene_colors)):
        values = control_stats[scene]
        offset = (i - (len(SCENES) - 1) / 2) * bar_width
        control_ax.bar(positions + offset, values["mean"], bar_width, yerr=values["std"], color=color, capsize=2)
    control_ax.set_xticks(positions, [f"u{i + 1}" for i in positions])
    control_ax.set(title="Control input by scene", ylabel="Frame-wise mean ± SD")
    for ax, letter in zip((field_ax, control_ax), "ab"):
        ax.text(0, 1.02, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
    handles, labels = field_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    save_paper_png(fig, outdir / "fig2_flow_and_control.png", dpi=400, exclude_axes=())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and score the Phase 1 gait flow model on S001.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ctrl-dim", type=int, default=3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--split-mode", choices=("all5", "leave_one_out"), default="all5")
    parser.add_argument("--unseen-scene", choices=SCENES, default="StairAscent")
    parser.add_argument("--outdir", default="runs/v0.1.1_phase1_s001_all5")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    epochs = 2 if args.smoke else args.epochs
    eval_every = 1 if args.smoke else 10
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.split_mode == "all5":
        groups = s001_allscenes_groups()
        test_splits = ("test",)
    else:
        groups = s001_multiscene_groups(args.unseen_scene)
        test_splits = ("test_seen", "test_unseen")
    bank, stats = prepare_splits(groups)
    train = make_batch(bank["train"], device)
    valid = make_batch(bank["valid"], device)
    model = CPGFlowModel(ctrl_dim=args.ctrl_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pos, vel, auto_pos, kl = objectives(model, train, sample_u=True)
        beta = args.kl_max * (1.0 - 0.99**epoch)
        (pos + args.vel_weight * vel + args.auto_weight * auto_pos + beta * kl).backward()
        clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % eval_every == 0 or epoch == epochs < eval_every:
            model.eval()
            with torch.no_grad():
                pos, vel, auto_pos, kl = objectives(model, valid, sample_u=False)
                score = (pos + args.vel_weight * vel + args.auto_weight * auto_pos + args.kl_max * kl).item()
            print(f"epoch={epoch} val_obj={score:.6f}", flush=True)
            if score < best_score:
                best_score = score
                best_epoch = epoch
                torch.save(model.state_dict(), outdir / "best.pt")

    model.load_state_dict(torch.load(outdir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    summary = {"config": {**vars(args), "epochs": epochs, "eval_every": eval_every}, "best_epoch": best_epoch}
    trajectories = {}
    archive = {}
    for split in test_splits:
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
    plot_figures(model, trajectories, control_stats, outdir)


if __name__ == "__main__":
    main()
