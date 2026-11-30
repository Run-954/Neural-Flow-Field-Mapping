from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_phase5_v050 import (
    PALETTE, FlowBatch, Trajectories, add_panel_labels, evaluate_flow, fit_ukf,
    flow_batch, grouped_bars, kinematic_loss, predict_flow, step_mse,
)
from matplotlib import pyplot as plt
from src.causal_flow import CausalUnifiedHopfFlow, OnlineStreamingFilter, benchmark_streaming_latency
from src.unified_data import FRONTENDS, UnifiedStep, prepare_subject_splits, subject_groups
from src.unified_model import CONTACT_HORIZONS, UKF_QU_GRID, contact_prediction_loss
from user_paper_style import COLORS, configure_paper_style, save_paper_png

ENCODERS = {
    "offline_bigru": "bigru",
    "online_causal_gru": "causal_gru",
    "online_causal_tcn": "causal_tcn",
}
ONLINE_MODELS = ("online_causal_gru", "online_causal_tcn")
MODEL_LABELS = ("Offline BiGRU", "Online Causal GRU", "Online Causal TCN")
FRONTEND_LATENCY_MS = dict(zip(FRONTENDS, (5.0, 8.0, 50.0)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and benchmark causal 3B Hopf models on Gait120.")
    parser.add_argument("--frontend", choices=FRONTENDS, default="rect_only_5ms")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--contact-weight", type=float, default=0.04)
    parser.add_argument("--diffeo-reg", type=float, default=1e-3)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--outdir", default="runs/v0.6.0_online_causal")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs, args.workers, args.device = 2, 1, "cpu"
    return args


def train_model(
    name: str, train_samples: list[UnifiedStep], valid_samples: list[UnifiedStep],
    args: argparse.Namespace, outdir: Path,
) -> dict[str, int | float]:
    """Train one encoder with the Phase 5 objective and restore its validation winner."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train, valid = (flow_batch(samples, device) for samples in (train_samples, valid_samples))
    model = CausalUnifiedHopfFlow(encoder_type=ENCODERS[name]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def objective(batch: FlowBatch, kl_weight: float, sample_u: bool) -> Tensor:
        output = predict_flow(model, batch, sample_u)
        logits = model.predict_contact_logits(output["z_ctrl"])
        return (
            kinematic_loss(output, batch, args.vel_weight)
            + args.auto_weight * step_mse(output["pred_auto"] - batch.angles, batch.mask)
            + kl_weight * output["kl"]
            + args.diffeo_reg * model.diffeo_readout.deformation_energy(output["z_ctrl"][batch.mask])
            + args.contact_weight * contact_prediction_loss(logits, batch.contact, batch.mask)
        )

    best_score = float("inf")
    valid_interval = 1 if args.smoke else min(10, args.epochs)
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        objective(train, args.kl_max * (1 - 0.99**epoch), True).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % valid_interval == 0:
            model.eval()
            with torch.no_grad():
                score = objective(valid, args.kl_max, False).item()
            if score < best_score:
                best_score, best_epoch = score, epoch
                best_state = deepcopy(model.state_dict())
            print(f"{name} epoch={epoch}/{args.epochs} valid={score:.6f} best_epoch={best_epoch}", flush=True)
    torch.save(best_state, outdir / "models" / f"{name}.pt")
    return {"best_epoch": best_epoch, "valid_loss": best_score}


@torch.no_grad()
def compare_streaming(
    model: CausalUnifiedHopfFlow, samples: list[UnifiedStep], steps: Trajectories,
    stats: dict, q_diag: Tensor, r_var: float,
) -> dict[str, float]:
    """Compare both streaming modes with batch angles across all scored Test frames."""
    device = model.raw_omega.device
    stream = OnlineStreamingFilter(model, q_diag, r_var)
    maxima = {}
    for mode, batch_key in (("emg_only", "controlled_deg"), ("emg_plus_ukf", "controlled_ukf_hip_deg")):
        max_diff = 0.0
        for sample in samples:
            emg = sample.emg.to(device)
            hip = sample.angle_std[:, 0].to(device)
            observations = hip if mode == "emg_plus_ukf" else [None] * len(hip)
            stream.reset(emg[0])
            angles = torch.stack([
                stream.step(frame, obs)["angle_std"] for frame, obs in zip(emg[1:], observations)
            ])
            angles_deg = angles.cpu().numpy() * stats["angle_sd"] + stats["angle_mean"]
            step = steps[sample.name]
            step[f"streaming_{mode}_deg"] = angles_deg
            max_diff = max(max_diff, float(np.abs(angles_deg - step[batch_key]).max()))
        maxima[mode] = max_diff
    return maxima


def plot_accuracy(results: dict, outdir: Path) -> None:
    """Plot five-scene angle/contact accuracy and single-thread streaming latency."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.20, top=0.90, wspace=0.51)
    tests = [results[name]["test"] for name in ENCODERS]
    short_labels = ("Offline\nBiGRU", "Online\nGRU", "Online\nTCN")
    grouped_bars(axes[0], short_labels, {
        label: [test[mode]["macro"]["rmse_deg"][1] for test in tests]
        for label, mode in (("EMG only", "controlled"), ("+5D UKF-Hip", "controlled_ukf_hip"))
    })
    axes[0].set_ylabel("Knee RMSE (°)")
    axes[0].margins(y=0.25)
    axes[0].legend(frameon=False, fontsize=9)

    ax = axes[1]
    contact_ax = ax.twinx()
    offsets = (-0.24, 0, 0.24)
    for offset, test, label, color in zip(offsets, tests, MODEL_LABELS, PALETTE):
        ax.bar(offset, test["controlled"]["macro"]["rmse_deg"][0], 0.24, label=label, color=color)
        contact = test["contact"]["h10"]["macro"]
        contact_ax.bar(np.arange(1, 3) + offset, [contact["f1"], contact["auroc"]], 0.24, color=color)
    ax.set(xticks=range(3), xticklabels=("Hip\nRMSE", "Contact\nF1", "Contact\nAUROC"), ylabel="Hip RMSE (°)")
    ax.margins(y=0.55)
    contact_ax.set(ylim=(0, 1.52), yticks=np.linspace(0, 1, 6), ylabel="Contact score (100 ms)")
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    ax.axvline(0.5, color="#999999", lw=0.8)

    ax = axes[2]
    labels = ("GRU\nEMG", "GRU\n+UKF", "TCN\nEMG", "TCN\n+UKF")
    latency = [
        results[name]["latency"][mode]
        for name in ONLINE_MODELS for mode in ("emg_only", "emg_plus_ukf")
    ]
    grouped_bars(ax, labels, {"Mean": [row["mean_ms"] for row in latency], "P99": [row["p99_ms"] for row in latency]})
    ax.axhline(10, color="#C43D3D", linestyle="--", linewidth=1)
    ax.text(0.98, 10, "10 ms (100 Hz)", transform=ax.get_yaxis_transform(),
            color="#C43D3D", ha="right", va="bottom", fontsize=9)
    ax.set(ylabel="CPU latency per frame (ms)", ylim=(0, max(13, 1.15 * max(row["p99_ms"] for row in latency))))
    ax.legend(frameon=False, fontsize=9)
    for panel in axes:
        panel.tick_params(axis="x", labelsize=9)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig1_causal_vs_offline_accuracy.png", dpi=400, exclude_axes=(contact_ax,))


def plot_waveforms(trajectories: dict[str, Trajectories], online_name: str, dt: float, outdir: Path) -> None:
    """Plot knee flexion for Step01 of Trial05 in four representative scenes."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.10, top=0.86, wspace=0.24, hspace=0.42)
    scenes = (
        ("LevelWalking", "Level walking"), ("RampAscent", "Ramp ascent"),
        ("StairAscent", "Stair ascent"), ("StairDescent", "Stair descent"),
    )
    for ax, (scene, title) in zip(axes.flat, scenes):
        key = f"S001/{scene}/Trial05/Step01"
        online = trajectories[online_name][key]
        offline = trajectories["offline_bigru"][key]
        time_s = np.arange(1, len(online["truth_deg"]) + 1) * dt
        for angles, label, color, style in (
            (online["truth_deg"], "Measured", COLORS["truth"], "-"),
            (online["streaming_emg_only_deg"], "Online Causal EMG", PALETTE[0], "--"),
            (online["streaming_emg_plus_ukf_deg"], "Online Causal + UKF", PALETTE[1], "-"),
            (offline["controlled_ukf_hip_deg"], "Offline BiGRU + UKF", PALETTE[2], "-."),
        ):
            ax.plot(time_s, -angles[:, 1], style, color=color, linewidth=1.8, label=label)
        ax.set(xlabel="Time within step (s)", ylabel="Knee flexion (°)", title=title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    add_panel_labels(axes)
    save_paper_png(fig, outdir / "fig2_online_streaming_waveforms.png", dpi=400)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True)
    (outdir / "models").mkdir()
    configure_paper_style()

    splits = subject_groups("S001")
    bank, stats = prepare_subject_splits(splits, args.frontend)
    train, valid, test_samples = (bank[split] for split in ("train", "valid", "test"))
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {name: pool.submit(train_model, name, train, valid, args, outdir) for name in ENCODERS}
            selection = {name: job.result() for name, job in jobs.items()}
    else:
        selection = {name: train_model(name, train, valid, args, outdir) for name in ENCODERS}

    device = torch.device(args.device)
    frontend_ms = FRONTEND_LATENCY_MS[args.frontend]
    results, trajectories = {}, {}
    for name, encoder_type in ENCODERS.items():
        model = CausalUnifiedHopfFlow(encoder_type=encoder_type).to(device).eval()
        model.load_state_dict(torch.load(outdir / "models" / f"{name}.pt", map_location=device, weights_only=True))
        torch.manual_seed(args.seed)
        ukf, q_diag, r_var = fit_ukf(model, valid, stats, args.hip_obs_std_deg)
        print(f"{name} selected q_u={ukf['q_u']}", flush=True)
        test, steps = evaluate_flow(model, test_samples, stats, q_diag=q_diag, r_var=r_var)
        result = {"encoder_type": encoder_type, "validation": selection[name], "ukf": ukf, "test": test}
        if name in ONLINE_MODELS:
            result["streaming_max_diff_deg"] = compare_streaming(model, test_samples, steps, stats, q_diag, r_var)
            n_warmup, n_iters = (2, 10) if args.smoke else (20, 200)
            result["latency"] = benchmark_streaming_latency(
                model, test_samples[0], q_diag, r_var, n_warmup=n_warmup, n_iters=n_iters,
            )
            for row in result["latency"].values():
                row["frontend_plus_mean_ms"] = frontend_ms + row["mean_ms"]
        results[name], trajectories[name] = result, steps

    online_winner = min(ONLINE_MODELS, key=lambda name: results[name]["test"]["controlled_ukf_hip"]["macro"]["rmse_deg"][1])
    plot_accuracy(results, outdir)
    plot_waveforms(trajectories, online_winner, model.dt, outdir)
    np.savez_compressed(outdir / "trajectories.npz", **{
        f"{name}/{step}/{field}": data for name, steps in trajectories.items()
        for step, fields in steps.items() for field, data in fields.items()
    })
    summary = {
        "config": {**vars(args), "contact_horizons": CONTACT_HORIZONS, "ukf_qu_grid": UKF_QU_GRID,
                   "frontend_latency_ms": frontend_ms, "dt_s": model.dt},
        "splits": splits, "step_counts": {split: len(samples) for split, samples in bank.items()},
        "joints": ["hip", "knee"], "waveform_online_model": online_winner, "models": results,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
