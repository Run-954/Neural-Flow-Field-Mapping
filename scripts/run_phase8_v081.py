"""Compare Cartesian and canonical-latent UKFs with one shared PHS readout."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_phase8_v080 import (
    BASE_SCENE, COLORS, DIRECT, PHSStep, SCENE_TITLES, alignment_points, configure_paper_style,
    extract_steps, save_paper_png, score_steps,
)
from src.data import CHANNELS, RAW_CACHE, SCENES
from src.hopf_phs_bridge import (
    AnchoredHopfPHSDform, Field, PHS_DIRS, cycle_area, field_alignment,
    load_frozen_v050_hopf, load_phs_field, phs_velocity,
)
from src.metrics import motion_metrics
from src.single_phs_all5 import (
    V050_CHECKPOINT, V060_CAUSAL_GRU_CHECKPOINT, OnlineLatentPHSUKFFilter,
    _benchmark_streaming, benchmark_latent_phs_latency, benchmark_phs_streaming_latency,
    load_frozen_v060_causal_gru, rollout_phs_closed_loop, run_latent_phs_ukf,
    run_phs_closed_loop_ukf, select_latent_phs_ukf_qu, select_phs_ukf_qu, step_phs_closed_loop,
    unified_phs_alignment_loss,
)
from src.unified_data import GAIT120_ROOT, contact_metrics, prepare_subject_splits, subject_groups
from src.unified_model import UKF_QU_GRID, UnifiedHopfFlow

EMG_ONLY = "single_phs_emg_only"
PHYSICAL = "v080_phys_ukf"
HOPF = "latent_ukf_hopf_phi"
PULLBACK = "latent_ukf_phs_pullback"
CONTROLLED = "phs_ode_ukf_ctrl"
LATENT_MODES = {HOPF: "hopf", PULLBACK: "phs_pullback"}
MODES = (EMG_ONLY, PHYSICAL, PULLBACK, HOPF, CONTROLLED)
STREAMING_TOLERANCE_DEG = 5e-3
LABELS = {
    EMG_ONLY: r"Single-PHS + EMG ($\alpha=1$)",
    PHYSICAL: "v0.8.0 Cartesian Phys-UKF",
    PULLBACK: "v0.8.1 Latent-UKF (PHS pullback)",
    HOPF: r"v0.8.1 Latent-UKF (Hopf + $\Phi_{\mathrm{base}}$)",
}
PALETTE = {
    EMG_ONLY: COLORS["primary"], PHYSICAL: COLORS["purple"],
    PULLBACK: COLORS["secondary"], HOPF: COLORS["tertiary"],
}


def fit_mapping(
    model: UnifiedHopfFlow, g_base: Field, train: list[PHSStep], valid: list[PHSStep],
    *, seed: int, epochs: int, lr: float, **loss_options: float,
) -> tuple[AnchoredHopfPHSDform, dict[str, float]]:
    """Fit the shared mapping on Train and select the lowest Valid objective."""
    torch.manual_seed(seed)
    training, validation = alignment_points(train), alignment_points(valid)
    mapping = AnchoredHopfPHSDform()
    mapping.init_from_pairs(*training[:2])
    with torch.no_grad():
        if torch.linalg.det(mapping.A) <= 0:
            left, scale, right = torch.linalg.svd(mapping.A)
            left[:, -1] *= -1
            mapping.A.copy_((left * scale) @ right)

    optimizer = torch.optim.Adam(mapping.parameters(), lr=lr)
    loss = partial(unified_phs_alignment_loss, model, mapping, model.autonomous_drift, g_base, **loss_options)
    best = {"valid_loss": float("inf")}
    best_state = None
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        train_loss = loss(*training)
        train_loss.backward()
        with torch.no_grad():
            previous_affine = mapping.A.clone()
            optimizer.step()
            if torch.linalg.det(mapping.A) <= 0:
                mapping.A.copy_(previous_affine)
            valid_loss = loss(*validation).item()
        if np.isfinite(valid_loss) and valid_loss < best["valid_loss"]:
            best = {"epoch": epoch, "valid_loss": valid_loss}
            best_state = deepcopy(mapping.state_dict())
        if epoch in (1, epochs) or epoch % 50 == 0:
            print(f"  epoch {epoch:>3}/{epochs}: Train {train_loss.item():.5f}, Valid {valid_loss:.5f}", flush=True)
    if best_state is None:
        raise RuntimeError("Shared mapping fit requires a finite Valid loss for checkpoint selection.")
    mapping.load_state_dict(best_state)
    best["det_A"] = torch.linalg.det(mapping.A).item()
    return mapping.eval().requires_grad_(False), best


@torch.no_grad()
def evaluate_direct_readout(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    test: list[PHSStep], center: Tensor,
) -> dict:
    """Score controlled readout on every Test step and autonomous alignment on LevelWalking."""
    rows = []
    level_steps, level_rows = [], []
    g_base = partial(phs_velocity, shaper)
    for step in test:
        q_hat = mapping(step.z_ctrl)
        prediction_deg = torch.rad2deg(q_hat + center).numpy()
        truth_deg = step.sample.angle_deg
        rows.append({
            **motion_metrics(truth_deg, prediction_deg, fs=1 / model.dt),
            "roundtrip_err": (mapping.inverse(q_hat) - step.z_ctrl).norm(dim=-1).max().item(),
            "chirality_match": bool(np.sign(cycle_area(prediction_deg)) == np.sign(cycle_area(truth_deg))),
        })
        if step.sample.scene == BASE_SCENE:
            _, forward, inverse, residual = field_alignment(
                mapping, model.autonomous_drift, g_base, step.z_auto, step.q_truth, use_speed_warp=True,
            )
            level_steps.append(step)
            level_rows.append({
                "forward_cosine": forward.mean().item(),
                "inverse_cosine": inverse.mean().item(),
                "velocity_residual_deg_s": torch.rad2deg(residual.square().sum(dim=-1).mean().sqrt()).item(),
            })
    report = score_steps(test, rows)
    base = score_steps(level_steps, level_rows)
    report[BASE_SCENE].update(base[BASE_SCENE])
    for name, row in base["steps"].items():
        report["steps"][name].update(row)
    return report


@torch.no_grad()
def evaluate(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform,
    valid: list[PHSStep], test: list[PHSStep], center: Tensor, args: argparse.Namespace,
) -> tuple[dict, dict[str, Tensor], dict[str, Tensor]]:
    """Calibrate each UKF on Valid, then score the five Test paths on native frames."""
    integrator = {"dt": model.dt, "substeps": args.substeps}
    ukf_options = {"hip_obs_std_deg": args.hip_obs_std_deg, **integrator}
    valid_z0 = torch.stack([step.z0 for step in valid])
    valid_z = [torch.cat((step.z0[None], step.z_ctrl)) for step in valid]
    valid_q = [step.q_truth for step in valid]
    valid_u = [step.u_mean for step in valid]
    calibration = {
        PHYSICAL: select_phs_ukf_qu(shaper, model, mapping, valid_z0, valid_q, valid_u, **ukf_options),
    }
    for mode, dynamics in LATENT_MODES.items():
        calibration[mode] = select_latent_phs_ukf_qu(
            shaper, model, mapping, valid_z0, valid_z, valid_q, valid_u, dynamics=dynamics, **ukf_options,
        )
    q_diags = {mode: q_diag for mode, (_, q_diag) in calibration.items()}
    for mode, (q_u, _) in calibration.items():
        print(f"  {mode}: Valid selected q_u={q_u:g}", flush=True)

    z0 = torch.stack([step.z0 for step in test])
    controls = pad_sequence([step.u_mean for step in test])
    hip = pad_sequence([step.q_truth[:, 0] for step in test])
    paths = {EMG_ONLY: rollout_phs_closed_loop(shaper, model, mapping, z0, controls, **integrator)}
    paths[PHYSICAL], _ = run_phs_closed_loop_ukf(
        shaper, model, mapping, z0, controls, hip, q_diags[PHYSICAL], **ukf_options,
    )
    latents = {}
    for mode, dynamics in LATENT_MODES.items():
        paths[mode], latents[mode], u_slow = run_latent_phs_ukf(
            shaper, model, mapping, z0, controls, hip, q_diags[mode], dynamics=dynamics, **ukf_options,
        )
        if mode == HOPF:
            # The current posterior supplies the control bias for the parallel ODE at this frame.
            paths[CONTROLLED] = rollout_phs_closed_loop(
                shaper, model, mapping, z0, (controls + u_slow).to(controls), **integrator,
            )

    horizon = round(0.100 / model.dt)
    index = model.contact_horizons.index(horizon)
    report = {DIRECT: evaluate_direct_readout(shaper, model, mapping, test, center)}
    for mode in MODES:
        rows = []
        for i, step in enumerate(test):
            q = paths[mode][:len(step.q_truth), i]
            prediction_deg = torch.rad2deg(q + center).numpy()
            row = motion_metrics(step.sample.angle_deg, prediction_deg, fs=1 / model.dt)
            z = latents[mode][:len(q), i] if mode in latents else mapping.inverse(q)
            probs = model.predict_contact_logits(z)[:-horizon, index].sigmoid()
            contact = contact_metrics(step.sample.contact[horizon:].numpy(), probs.numpy())
            row.update(contact_100ms_f1=contact["f1"], contact_100ms_auroc=contact["auroc"])
            rows.append(row)
        report[mode] = score_steps(test, rows)
    report["ukf_calibration"] = {
        mode: {"q_u": q_u, "q_diag": q_diag.tolist()} for mode, (q_u, q_diag) in calibration.items()
    }
    return report, paths, q_diags


@torch.no_grad()
def verify_streaming(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, test: list[PHSStep],
    paths: dict[str, Tensor], q_diags: dict[str, Tensor], args: argparse.Namespace,
) -> dict:
    """Check batch-to-stream angle agreement on every Test step in degrees."""
    report = {}
    for mode, dynamics in LATENT_MODES.items():
        stream = OnlineLatentPHSUKFFilter(
            shaper, model, mapping, q_diags[mode], dynamics=dynamics,
            hip_obs_std_deg=args.hip_obs_std_deg, dt=model.dt, substeps=args.substeps,
        )
        differences = {}
        for i, step in enumerate(test):
            emg, hip = step.sample.emg, step.q_truth[:, 0]
            stream.reset(emg[0])
            observed = torch.stack([stream.step(frame, obs)["q"] for frame, obs in zip(emg[1:], hip)])
            expected = paths[mode][:len(hip), i]
            differences[step.sample.name] = torch.rad2deg(observed - expected).abs().max().item()
        max_error = max(differences.values())
        print(f"  {mode}: streaming max diff {max_error} deg, per-step diff (deg) {differences}", flush=True)
        if not all(value < STREAMING_TOLERANCE_DEG for value in differences.values()):
            raise RuntimeError(
                f"{mode} streaming parity requires < {STREAMING_TOLERANCE_DEG:g} deg per step, got {differences}"
            )
        report[mode] = {"max": max_error, "steps": differences}
    return report


@torch.no_grad()
def benchmark_modes(
    shaper: nn.Module, model: UnifiedHopfFlow, mapping: AnchoredHopfPHSDform, sample: PHSStep,
    q_diags: dict[str, Tensor], args: argparse.Namespace, n_warmup: int, n_iters: int,
) -> dict:
    """Time the causal versions of all compared modes, including the paired ODE."""
    emg, hip = sample.sample.emg, sample.q_truth[:, 0]
    options = {
        "dt": model.dt, "hip_obs_std_deg": args.hip_obs_std_deg, "n_warmup": n_warmup, "n_iters": n_iters,
    }
    baseline = benchmark_phs_streaming_latency(
        shaper, model, mapping, emg, hip, q_diags[PHYSICAL], substeps=args.substeps, **options,
    )
    latent = benchmark_latent_phs_latency(
        shaper, model, mapping, emg, hip, q_diags[HOPF], q_diags[PULLBACK],
        substeps_pullback=args.substeps, **options,
    )
    stream = OnlineLatentPHSUKFFilter(
        shaper, model, mapping, q_diags[HOPF], dt=model.dt, hip_obs_std_deg=args.hip_obs_std_deg,
    )
    ode_q: Tensor

    def reset(emg_0: Tensor) -> Tensor:
        nonlocal ode_q
        ode_q = stream.reset(emg_0)
        return ode_q

    def step(emg_t: Tensor, hip_t: Tensor) -> dict[str, Tensor]:
        nonlocal ode_q
        filtered = stream.step(emg_t, hip_t)
        control = (stream.control + filtered["u_slow"]).to(emg_t)
        ode_q = step_phs_closed_loop(
            shaper, model, mapping, ode_q, control, dt=model.dt, substeps=args.substeps,
        )
        return {"q": ode_q, "contact_probs": model.predict_contact_logits(mapping.inverse(ode_q)).sigmoid()}

    controlled = _benchmark_streaming(reset, step, emg, hip, n_warmup, n_iters)
    return {EMG_ONLY: baseline["emg_only"], PHYSICAL: baseline["emg_plus_ukf"], **latent, CONTROLLED: controlled}


def plot_comparison(report: dict, outdir: Path) -> None:
    """Show terrain-specific knee error and signed timing error for the online backbone."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.18, top=0.79, wspace=0.28)
    comparisons = (
        (axes[0], tuple(LABELS), (*SCENES, "macro"), (*SCENE_TITLES, "Macro"), "rmse_deg", "Knee RMSE (°)"),
        (axes[1], (PHYSICAL, PULLBACK, HOPF), SCENES, SCENE_TITLES, "lag_ms", "Knee lag (ms)"),
    )
    for letter, (ax, modes, scenes, titles, metric, ylabel) in zip("ab", comparisons):
        x = np.arange(len(scenes))
        width = 0.78 / len(modes)
        for i, mode in enumerate(modes):
            values = [report[mode][scene][metric][1] for scene in scenes]
            ax.bar(x + width * (i - (len(modes) - 1) / 2), values, 0.94 * width,
                   color=PALETTE[mode], label=LABELS[mode])
        ax.set(xticks=x, xticklabels=[title.replace(" ", "\n") for title in titles], ylabel=ylabel)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.text(-0.07, 1.05, letter, transform=ax.transAxes, weight="bold", fontsize=16)
    axes[1].axhline(0, color="#555555", lw=0.9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save_paper_png(fig, outdir / "fig1_v081_ukf_frame_comparison.png", dpi=400)


def plot_waveforms(
    test: list[PHSStep], paths: dict[str, Tensor], representatives: dict[str, str],
    center: Tensor, dt: float, outdir: Path,
) -> None:
    """Plot the v0.8.0 representative steps in joint space and native time."""
    fig, axes = plt.subplots(2, 5, figsize=(16.8, 6.1))
    fig.subplots_adjust(left=0.069, right=0.98, bottom=0.13, top=0.81, wspace=0.39, hspace=0.48)
    by_name = {step.sample.name: (i, step) for i, step in enumerate(test)}
    signs = np.array([1.0, -1.0])  # Match v0.8.0's positive knee-flexion convention.
    for col, (scene, title) in enumerate(zip(SCENES, SCENE_TITLES)):
        i, step = by_name[representatives[scene]]
        n_frames = len(step.q_truth)
        time_s = dt * np.arange(1, n_frames + 1)
        curves = [(step.sample.angle_deg, "Measured", COLORS["truth"], "-", 3.0)]
        for mode in (PHYSICAL, PULLBACK, HOPF):
            q_deg = torch.rad2deg(paths[mode][:n_frames, i] + center).numpy()
            curves.append((q_deg, LABELS[mode], PALETTE[mode], "--" if mode == PHYSICAL else "-", 1.8))
        phase_ax, time_ax = axes[:, col]
        for values, label, color, linestyle, linewidth in curves:
            hip, knee = (values * signs).T
            phase_ax.plot(hip, knee, linestyle, color=color, lw=linewidth, label=label)
            time_ax.plot(time_s, knee, linestyle, color=color, lw=linewidth)
        phase_ax.set(title=title, xlabel="Hip angle (°)")
        time_ax.set(xlabel="Time within step (s)", ylim=phase_ax.get_ylim())
        for ax, letter in zip((phase_ax, time_ax), ("abcde"[col], "fghij"[col])):
            ax.text(-0.11, 1.08, letter, transform=ax.transAxes, weight="bold", fontsize=15)
            ax.tick_params(labelsize=11)
    axes[0, 0].set_ylabel("Knee flexion (°)")
    axes[1, 0].set_ylabel("Knee flexion (°)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False)
    save_paper_png(fig, outdir / "fig2_v081_all5_waveforms.png", dpi=400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", choices=("rect_only_5ms",), default="rect_only_5ms")
    parser.add_argument("--v080-models-dir", type=Path, default=ROOT / "runs/v0.8.0_single_phs_all5/models")
    mapping_mode = parser.add_mutually_exclusive_group()
    mapping_mode.add_argument("--reuse-v080-mapping", action="store_true", help="Load the frozen v0.8.0 mappings")
    mapping_mode.add_argument("--fit-mapping", action="store_true", help="Fit fresh mappings (the default)")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--w-dir", type=float, default=1.0)
    parser.add_argument("--w-spd", type=float, default=0.2)
    parser.add_argument("--w-anc", type=float, default=100.0)
    parser.add_argument("--w-reg", type=float, default=1e-3)
    parser.add_argument("--off-cycle-field-weight", type=float, default=0.05)
    parser.add_argument("--hip-obs-std-deg", type=float, default=2.0)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=ROOT / "runs/v0.8.1_latent_ukf_single_phs")
    parser.add_argument("--smoke", action="store_true", help="Run the comparison with a short CPU latency benchmark")
    args = parser.parse_args()
    if args.substeps < 1 or not np.isfinite(args.hip_obs_std_deg) or args.hip_obs_std_deg <= 0:
        parser.error("substeps and hip observation standard deviation must be positive")
    if args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs and learning rate must be positive")
    weights = (args.w_dir, args.w_spd, args.w_anc, args.w_reg, args.off_cycle_field_weight)
    if any(not np.isfinite(weight) or weight < 0 for weight in weights):
        parser.error("mapping loss weights must be finite and nonnegative")
    return args


def print_macro(report: dict) -> None:
    print("  Test Macro                      RMSE hip/knee (deg)    Lag hip/knee (ms)  Contact AUROC @100 ms")
    for mode in MODES:
        row = report[mode]["macro"]
        hip_rmse, knee_rmse = row["rmse_deg"]
        hip_lag, knee_lag = row["lag_ms"]
        print(f"  {mode:30s} {hip_rmse:8.2f} / {knee_rmse:5.2f}      "
              f"{hip_lag:+7.1f} / {knee_lag:+5.1f}        {row['contact_100ms_auroc']:.4f}", flush=True)


def main() -> None:
    args = parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise FileExistsError(f"Output directory is nonempty: {args.outdir}. Choose a new --outdir.")
    checkpoints = {"offline_v050": V050_CHECKPOINT, "online_v060": V060_CAUSAL_GRU_CHECKPOINT}
    reuse_checkpoints = {}
    if args.reuse_v080_mapping:
        for backbone in checkpoints:
            checkpoint = args.v080_models_dir / f"{backbone}_single_phs_dform.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Requested v0.8.0 mapping checkpoint is missing: {checkpoint}")
            reuse_checkpoints[backbone] = checkpoint
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = subject_groups("S001")
    bank, stats = prepare_subject_splits(groups, args.frontend)
    shaper, center = load_phs_field(PHS_DIRS[BASE_SCENE])
    args.outdir.mkdir(parents=True, exist_ok=True)
    n_warmup, n_iters = (5, 20) if args.smoke else (20, 200)
    fit_options = {
        "epochs": args.epochs, "lr": args.lr, "w_dir": args.w_dir, "w_spd": args.w_spd,
        "w_anc": args.w_anc, "w_reg": args.w_reg, "off_cycle_field_weight": args.off_cycle_field_weight,
    }
    results = {}
    for backbone, load_model in (("offline_v050", load_frozen_v050_hopf), ("online_v060", load_frozen_v060_causal_gru)):
        model = load_model(checkpoints[backbone])
        valid = extract_steps(model, bank["valid"], center)
        test = extract_steps(model, bank["test"], center)
        if args.reuse_v080_mapping:
            checkpoint = reuse_checkpoints[backbone]
            print(f"{backbone}: reusing {checkpoint}", flush=True)
            mapping = AnchoredHopfPHSDform()
            mapping.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            mapping.eval().requires_grad_(False)
            selection = {"source": "v0.8.0"}
        else:
            print(f"{backbone}: fitting a new shared mapping on Train", flush=True)
            train = extract_steps(model, bank["train"], center)
            mapping, fit_selection = fit_mapping(
                model, partial(phs_velocity, shaper), train, valid, seed=args.seed, **fit_options,
            )
            selection = {**fit_selection, "source": "fresh_fit"}
            checkpoint = args.outdir / "models" / f"{backbone}_v081_single_phs_dform.pt"
            checkpoint.parent.mkdir(exist_ok=True)
            torch.save(mapping.state_dict(), checkpoint)
        report, paths, q_diags = evaluate(shaper, model, mapping, valid, test, center, args)
        results[backbone] = {
            **report, "mapping_selection": selection, "mapping_checkpoint": str(checkpoint),
            "mapping_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        print_macro(report)
        if backbone == "online_v060":
            online = results[backbone]
            online["streaming_max_diff_deg"] = verify_streaming(shaper, model, mapping, test, paths, q_diags, args)
            online["streaming_latency"] = benchmark_modes(shaper, model, mapping, test[0], q_diags, args, n_warmup, n_iters)
            for mode, row in online["streaming_latency"].items():
                print(f"  {mode}: CPU " + ", ".join(f"{key}={value:.3f}" for key, value in row.items()), flush=True)
            representatives = {}
            for scene in SCENES:
                names = [step.sample.name for step in test if step.sample.scene == scene]
                representatives[scene] = names[len(names) // 2]  # Same chronological selection as v0.8.0.
            online["representative_steps"] = representatives
            configure_paper_style()
            plot_comparison(online, args.outdir)
            plot_waveforms(test, paths, representatives, center, model.dt, args.outdir)

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    if diff:
        (args.outdir / "tracked_changes.patch").write_bytes(diff)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "subject": "S001", "scenes": SCENES, "split_trials": groups,
        "split_steps": {key: [s.name for s in samples] for key, samples in bank.items()},
        "emg_channels": CHANNELS, "raw_emg_fs_hz": 2000, "frame_fs_hz": 100,
        "raw_cache": str(RAW_CACHE), "motion_capture_root": str(GAIT120_ROOT),
        "preprocessing_stats": {key: value.tolist() for key, value in stats.items()},
        "base_phs_dir": str(PHS_DIRS[BASE_SCENE]), "phs_center_rad": center.tolist(),
        "backbone_checkpoints": {key: str(value) for key, value in checkpoints.items()},
        "mapping_fit_options": None if args.reuse_v080_mapping else fit_options,
        "ukf_qu_grid": UKF_QU_GRID, "slow_tau_s": 0.30, "streaming_tolerance_deg": STREAMING_TOLERANCE_DEG,
        "latency_warmup": n_warmup, "latency_iterations": n_iters, "latency_cpu_threads": 1,
        "latency_frontend_assumed_ms": 5.0, "contact_horizon_ms": 100,
        "motion_metric_joint_order": ["hip", "knee"], "aggregation": "equal-step mean",
    }
    summary = {"git_commit": git_commit, "dirty": bool(git_status), "git_status": git_status,
               "config": config, "results": results}
    (args.outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved summary and figures to {args.outdir}", flush=True)


if __name__ == "__main__":
    main()
