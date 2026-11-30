from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, "C:/Users/26472/.codex/skills/nature-figure/scripts")
from scripts.run_phase1 import make_batch
from user_paper_style import COLORS, configure_paper_style, save_paper_png
from src.canonical_models import (
    CanonicalCPGFlow, calibrate_process_q, contact_prediction_loss, run_augmented_ukf,
)
from src.contact import contact_metrics, load_step_contact
from src.data import SCENES, StepSample, prepare_splits, s001_allscenes_groups
from src.metrics import motion_metrics, summarize_by_scene

Batch = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


def make_contact_batch(samples: list[StepSample], device: torch.device) -> Batch:
    """Pad frame-two kinematics and contact with a common valid-frame mask."""
    emg, lengths, angles = make_batch(samples, device)
    contact = pad_sequence([load_step_contact(sample) for sample in samples], batch_first=True)
    mask = torch.arange(1, emg.size(1), device=device) < lengths.to(device)[:, None]
    return emg, lengths, angles, contact.to(device), mask


def objective(
    model: CanonicalCPGFlow, batch: Batch, args: argparse.Namespace,
    beta: float, contact_weight: float, *, sample_u: bool,
) -> Tensor:
    """Compute step-averaged kinematics and KL plus multi-horizon contact BCE."""
    emg, lengths, angles, contact, mask = batch
    output = model(emg, lengths, sample_u=sample_u)
    error = output["pred_ctrl"] - angles
    auto_error = output["pred_auto"] - angles
    n_frames = mask.sum(dim=1)
    pos = (error.square().mean(dim=-1).masked_fill(~mask, 0).sum(dim=1) / n_frames).mean()
    auto_pos = (auto_error.square().mean(dim=-1).masked_fill(~mask, 0).sum(dim=1) / n_frames).mean()
    vel_error = error.diff(dim=1).square().mean(dim=-1).masked_fill(~mask[:, 1:], 0)
    vel = (vel_error.sum(dim=1) / (n_frames - 1).clamp_min(1)).mean()
    loss = pos + args.vel_weight * vel + args.auto_weight * auto_pos + beta * output["kl"]
    if contact_weight:
        logits = model.predict_contact_logits(output["z_ctrl"])
        loss = loss + contact_weight * contact_prediction_loss(logits, contact, mask, model.contact_horizons)
    return loss


def fit_contact_probe(model: CanonicalCPGFlow, train: Batch, valid: Batch, epochs: int) -> int:
    """Fit only the contact head on frozen deterministic training trajectories."""
    model.requires_grad_(False)
    model.contact_head.requires_grad_(True)
    with torch.no_grad():
        train_z = model(*train[:2], sample_u=False)["z_ctrl"]
        valid_z = model(*valid[:2], sample_u=False)["z_ctrl"]
    optimizer = torch.optim.Adam(model.contact_head.parameters(), lr=5e-3)
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model.predict_contact_logits(train_z)
        contact_prediction_loss(logits, *train[3:], model.contact_horizons).backward()
        optimizer.step()
        with torch.no_grad():
            logits = model.predict_contact_logits(valid_z)
            score = contact_prediction_loss(logits, *valid[3:], model.contact_horizons).item()
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.clone() for key, value in model.contact_head.state_dict().items()}
    model.contact_head.load_state_dict(best_state)
    return best_epoch


@torch.no_grad()
def evaluate(
    model: CanonicalCPGFlow, samples: list[StepSample], batch: Batch, stats: dict,
    q_diag: Tensor, r_var: float,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Score test kinematics by scene and step, and contact across aligned test frames."""
    output = model(*batch[:2], sample_u=False)
    probs = model.predict_contact_logits(output["z_ctrl"]).sigmoid()
    modes = {"autonomous": [], "controlled": [], "controlled_ukf_hip": []}
    steps = {}
    for i, sample in enumerate(samples):
        n_frames = len(sample.angle_deg)
        z0 = output["z0"][i]
        u_mean = output["u_mean"][i, :n_frames]
        z_filt, u_slow = run_augmented_ukf(model, z0, u_mean, batch[2][i, :n_frames, 0], q_diag, r_var)
        step = {
            "truth_deg": sample.angle_deg,
            "z0": z0.cpu().numpy(),
            "z_auto": output["z_auto"][i, :n_frames].cpu().numpy(),
            "z_ctrl": output["z_ctrl"][i, :n_frames].cpu().numpy(),
            "u_mean": u_mean.cpu().numpy(),
            "z_filt": z_filt.cpu().numpy(),
            "u_slow_filt": u_slow.cpu().numpy(),
            "contact_truth": batch[3][i, :n_frames].cpu().numpy(),
            "contact_probs": probs[i, :n_frames].cpu().numpy(),
        }
        predictions = (
            output["pred_auto"][i, :n_frames], output["pred_ctrl"][i, :n_frames], model.decode(z_filt),
        )
        for (mode, records), prediction in zip(modes.items(), predictions):
            pred_deg = prediction.cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
            step[f"{mode}_deg"] = pred_deg
            records.append({"scene": sample.scene, **motion_metrics(sample.angle_deg, pred_deg)})
        steps[sample.name] = step

    summary = {mode: summarize_by_scene(records) for mode, records in modes.items()}
    summary["contact"] = {}
    for horizon in (0, 10):
        k = model.contact_horizons.index(horizon)
        truth = np.concatenate([step["contact_truth"][horizon:] for step in steps.values()])
        pred = np.concatenate([
            step["contact_probs"][:len(step["contact_truth"]) - horizon, k] for step in steps.values()
        ])
        summary["contact"][f"h{horizon}"] = contact_metrics(truth, pred)
    if model.variant == "3B":
        summary["diffeo_roundtrip_err"] = model.diffeo_readout.roundtrip_error(output["z_ctrl"][batch[4]]).item()
    return summary, steps


def plot_comparison(results: dict, outdir: Path) -> None:
    """Compare macro angle RMSE and both reported horizons of test contact prediction."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.23, top=0.88, wspace=0.34)
    positions = np.arange(len(results))
    colors = [COLORS[key] for key in ("primary", "secondary", "tertiary", "purple")]
    series = (
        (("Controlled", [r["controlled"]["macro"]["rmse_deg"][1] for r in results.values()]),
         ("5D UKF-Hip", [r["controlled_ukf_hip"]["macro"]["rmse_deg"][1] for r in results.values()])),
        (("Hip, controlled", [r["controlled"]["macro"]["rmse_deg"][0] for r in results.values()]),
         ("Knee, autonomous", [r["autonomous"]["macro"]["rmse_deg"][1] for r in results.values()])),
        tuple((f"{label}, {h * 10} ms", [r["contact"][f"h{h}"][key] for r in results.values()])
              for h in (0, 10) for key, label in (("f1", "F1"), ("config_acc", "Config acc."))),
    )
    for ax, title, letter, values in zip(
        axes, ("Knee prediction", "Hip and knee prediction", "Foot contact prediction"), "abc", series
    ):
        width = 0.76 / len(values)
        for i, ((label, scores), color) in enumerate(zip(values, colors)):
            offset = (i - (len(values) - 1) / 2) * width
            ax.bar(positions + offset, scores, width, color=color, label=label)
        ax.set_title(title)
        ax.set_xticks(positions, list(results), rotation=34, ha="right")
        ax.text(0, 1.02, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
        ax.legend(loc="upper center", ncol=2 if letter == "c" else 1, fontsize=9, frameon=False)
        if letter == "c":
            ax.set(ylim=(0, 1.2), yticks=np.linspace(0, 1, 6), ylabel="Score")
        else:
            ax.set_ylabel("RMSE (°)")
            ax.set_ylim(top=1.32 * max(max(scores) for _, scores in values))
    save_paper_png(fig, outdir / "fig1_canonical_comparison.png", dpi=400)


@torch.no_grad()
def plot_contact_maps(
    models: dict[str, CanonicalCPGFlow], results: dict[str, dict[str, dict[str, np.ndarray]]],
    train: Batch, outdir: Path,
) -> None:
    """Plot the dominant contact state, autonomous flow and five held-out paths per model."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.16, top=0.79, wspace=0.24)
    state_colors = ("#E5E5E5", "#1F77B4", "#D62728", "#7A5195")
    state_labels = ("Flight", "Right stance", "Left stance", "Double support")
    cmap = ListedColormap(state_colors)
    scene_colors = [COLORS[key] for key in ("primary", "secondary", "tertiary", "purple", "orange")]
    for ax, name, title, letter in zip(
        axes, ("3A_contact", "3B_contact"), ("3A · FINDR coordinates", "3B · Hopf coordinates"), "ab"
    ):
        model = models[name]
        reference = next(model.parameters())
        if model.variant == "3A":
            train_z = model(*train[:2], sample_u=False)["z_ctrl"][train[4]]
            transform, center = model.canonical_transform_3a(train_z)
        else:
            transform = torch.eye(2, device=reference.device, dtype=reference.dtype)
            center = reference.new_zeros(2)
        representatives = {}
        for step_name, step in results[name].items():
            representatives.setdefault(step_name.split("/")[1], step["z_ctrl"])
        paths = {scene: (reference.new_tensor(representatives[scene]) - center) @ transform for scene in SCENES}
        limit = max(1.2 if model.variant == "3B" else 0.0,
                    1.12 * max(path.abs().max().item() for path in paths.values()))
        grid = torch.linspace(-limit, limit, 89, device=reference.device, dtype=reference.dtype)
        y, x = torch.meshgrid(grid, grid, indexing="ij")
        latent = torch.stack((x, y), dim=-1) @ torch.linalg.inv(transform) + center
        in_contact = model.predict_contact_logits(latent)[..., 0, :] >= 0
        state = (2 * in_contact[..., 0] + in_contact[..., 1]).cpu().numpy()
        x, y = x.cpu().numpy(), y.cpu().numpy()
        ax.pcolormesh(x, y, state, cmap=cmap, vmin=-0.5, vmax=3.5, alpha=0.28, shading="nearest")
        stride = np.s_[::8, ::8]
        drift = (model.autonomous_drift(latent[stride]) @ transform).cpu().numpy()
        ax.quiver(x[stride], y[stride], drift[..., 0], drift[..., 1], color="#616161", angles="xy", width=0.003)
        if model.variant == "3B":
            angle = np.linspace(0, 2 * np.pi, 256)
            ax.plot(np.cos(angle), np.sin(angle), "--", color="#404040", linewidth=1)
        for scene, color in zip(SCENES, scene_colors):
            path = paths[scene].cpu().numpy()
            ax.plot(path[:, 0], path[:, 1], color=color, linewidth=2.1, label=scene)
        ax.set(title=title, xlabel="Latent dimension 1", ylabel="Latent dimension 2",
               xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
        ax.set_box_aspect(1)
        ax.text(0, 1.02, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=5, frameon=False)
    patches = [Patch(facecolor=color, alpha=0.28, label=label) for color, label in zip(state_colors, state_labels)]
    fig.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=False)
    save_paper_png(fig, outdir / "fig2_contact_latent_map.png", dpi=400)


def train_one_config(
    config: tuple[str, str, float], *, args: argparse.Namespace,
    batches: tuple[Batch, Batch, Batch], bank: dict[str, list[StepSample]],
    stats: dict, outdir: Path, r_var: float,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Train one configuration, save its checkpoint, and return test scores and trajectories."""
    name, variant, contact_weight = config
    train, valid, test = batches
    device = train[0].device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = CanonicalCPGFlow(variant, ctrl_dim=args.ctrl_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = outdir / f"best_{name}.pt"
    best_score = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        beta = args.kl_max * (1.0 - 0.99**epoch)
        objective(model, train, args, beta, contact_weight, sample_u=True).backward()
        clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs < args.eval_every:
            model.eval()
            with torch.no_grad():
                score = objective(model, valid, args, args.kl_max, contact_weight, sample_u=False).item()
            if score < best_score:
                best_score, best_epoch = score, epoch
                torch.save(model.state_dict(), checkpoint)
            print(f"{name} epoch={epoch} val_obj={score:.6f}", flush=True)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    fit = {"variant": variant, "contact_weight": contact_weight, "best_epoch": best_epoch, "val_obj": best_score}
    if contact_weight == 0.0:
        fit["probe_best_epoch"] = fit_contact_probe(model, train, valid, args.probe_epochs)
        torch.save(model.state_dict(), checkpoint)
    q_diag = calibrate_process_q(model, bank["valid"], device)
    scores, steps = evaluate(model, bank["test"], test, stats, q_diag, r_var)
    return {**fit, **scores, "q_diag": q_diag.cpu().tolist(), "r_var": r_var}, steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare canonical gait flows and a hip-only augmented UKF.")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ctrl-dim", type=int, default=3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--contact-weight", type=float, default=0.2)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--outdir", default="runs/v0.2.1_canonical_contact_ukf")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    args.epochs, args.probe_epochs = (2, 5) if args.smoke else (args.epochs, 200)
    args.eval_every = 1 if args.smoke else 10
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    bank, stats = prepare_splits(s001_allscenes_groups())
    train, valid, test = (make_contact_batch(bank[split], device) for split in ("train", "valid", "test"))
    r_var = float((args.hip_obs_std_deg / stats["angle_sd"][0]) ** 2)
    configs = (
        ("v011_ref", "v011", 0.0),
        ("3A_base", "3A", 0.0),
        ("3A_contact", "3A", args.contact_weight),
        ("3B_base", "3B", 0.0),
        ("3B_contact", "3B", args.contact_weight),
    )
    train_config = partial(
        train_one_config, args=args, batches=(train, valid, test), bank=bank,
        stats=stats, outdir=outdir, r_var=r_var,
    )
    if args.workers > 1 and args.device == "cpu" and not args.smoke:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(configs)), initializer=torch.set_num_threads, initargs=(1,),
        ) as executor:
            config_results = list(executor.map(train_config, configs))
    else:
        config_results = map(train_config, configs)

    summary = {"config": vars(args), "test": {}}
    results, models, archive = {}, {}, {}
    for (name, variant, _), (scores, steps) in zip(configs, config_results):
        summary["test"][name] = scores
        archive.update({f"test/{name}/{step}/{key}": value
                        for step, fields in steps.items() for key, value in fields.items()})
        if name in ("3A_contact", "3B_contact"):
            model = CanonicalCPGFlow(variant, ctrl_dim=args.ctrl_dim).to(device)
            model.load_state_dict(torch.load(outdir / f"best_{name}.pt", map_location=device, weights_only=True))
            results[name], models[name] = steps, model.eval()

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(outdir / "trajectories.npz", **archive)
    configure_paper_style()
    plot_comparison(summary["test"], outdir)
    plot_contact_maps(models, results, train, outdir)


if __name__ == "__main__":
    main()
