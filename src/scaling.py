from __future__ import annotations

import argparse
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from scripts.run_phase5_v050 import (
    FlowBatch, evaluate_flow, fit_epochs, fit_ukf, flow_batch, kinematic_loss, predict_flow, step_mse,
)
from .data import CACHE_SCENES, CHANNELS, RAW_CACHE, SCENES
from .unified_data import (
    FOOT_MARKERS, GAIT120_ROOT, UnifiedStep, _fit_stats, _load_trial, _step_frames,
    extract_trial_rect, subject_groups,
)
from .unified_model import UnifiedHopfFlow, contact_prediction_loss

SOURCE_POOL_16 = (
    "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008",
    "S009", "S010", "S011", "S012", "S013", "S015", "S016", "S018",
)
SCALING_TIERS = (4, 8, 16)
TARGET_SUBJECTS = ("S014", "S019", "S020", "S021")


def subject_trc_path_any(sample_name: str, gait_root: Path = GAIT120_ROOT) -> Path:
    """Resolve a cache step to its native Gait120 TRC for subjects S001–S040."""
    subject, scene, trial, step_name = sample_name.split("/")
    idx = int(subject[1:])
    lo = ((idx - 1) // 10) * 10 + 1
    group = f"Gait120_{lo:03d}_to_{lo + 9:03d}"
    return gait_root / group / subject / "MotionCapture" / CACHE_SCENES.get(scene, scene) / "TRC" / trial / f"{step_name}.trc"


def load_step_contact_any(
    sample_name: str, n_angle_frames: int, speed_thresh_m_s: float = 0.35,
    dt: float = 0.01, gait_root: Path = GAIT120_ROOT,
) -> Tensor:
    """Return [angle frames, left/right] contact aligned from TRC frame two."""
    lines = subject_trc_path_any(sample_name, gait_root).read_text(encoding="utf-8").splitlines()
    header = lines[3].split("\t")
    columns = [header.index(marker) for marker in FOOT_MARKERS]
    rows = [line.split("\t") for line in lines[6:] if line.strip()]
    points_mm = np.asarray([[row[col:col + 3] for col in columns] for row in rows], dtype=np.float64)
    speed_m_s = np.linalg.norm(np.gradient(points_mm, dt, axis=0) / 1000.0, axis=-1)
    foot_speed_m_s = np.minimum(speed_m_s[:, (0, 2)], speed_m_s[:, (1, 3)])
    return torch.from_numpy((foot_speed_m_s[:n_angle_frames] < speed_thresh_m_s).astype(np.float32))


def prepare_subject_splits_any(
    groups: dict[str, list[str]], frontend: str = "rect_only_5ms", *,
    angle_stats: dict | None = None, cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict]:
    """Align causal EMG to native 100 Hz steps using Train-only EMG statistics."""
    trial_ids = dict.fromkeys(trial for ids in groups.values() for trial in ids)
    trials = {trial: _load_trial(trial, cache) for trial in trial_ids}
    train_raw = np.concatenate([trials[trial]["emg_raw"] for trial in groups["train"]])
    raw_emg_mean = train_raw.mean(axis=0, dtype=np.float64)
    rect_trials = {
        trial: extract_trial_rect(raw["emg_raw"], raw_emg_mean, frontend)
        for trial, raw in trials.items()
    }
    train_rect = np.concatenate([
        rect[50 * spf:] for rect, spf in (rect_trials[trial] for trial in groups["train"])
    ])
    rect_p999, rect_p95 = np.percentile(train_rect, [99.9, 95], axis=0)

    steps_by_trial = {}
    for trial, raw in trials.items():
        rect, spf = rect_trials[trial]
        scaled = np.minimum(rect, rect_p999) / rect_p95
        steps_by_trial[trial] = steps = []
        for start, n_frames, angles in _step_frames(raw):
            # The causal 10 ms boxcar ends at each native motion frame.
            window = scaled[start * spf - spf + 1:(start + n_frames - 1) * spf + 1]
            rect_100 = window.reshape(n_frames, spf, len(CHANNELS)).mean(axis=1)
            steps.append((rect_100, np.log1p(rect_100), angles))

    train_steps = [step for trial in groups["train"] for step in steps_by_trial[trial]]
    emg_stats = _fit_stats("emg", np.concatenate([step[1] for step in train_steps]))
    if angle_stats is None:
        angle_stats = _fit_stats("angle", np.concatenate([step[2] for step in train_steps]))
    stats = {
        "raw_emg_mean": raw_emg_mean, "rect_p999": rect_p999, "rect_p95": rect_p95, **emg_stats,
        "angle_mean": angle_stats["angle_mean"], "angle_sd": angle_stats["angle_sd"],
    }
    bank = {}
    for split, ids in groups.items():
        bank[split] = samples = []
        for trial in ids:
            subject, scene, _ = trial.split("/")
            for i, (rect, log_emg, angles) in enumerate(steps_by_trial[trial], 1):
                name = f"{trial}/Step{i:02d}"
                samples.append(UnifiedStep(
                    name=name, subject=subject, scene=scene,
                    emg=torch.as_tensor((log_emg - stats["emg_mean"]) / stats["emg_sd"], dtype=torch.float32),
                    emg_rect=torch.as_tensor(rect, dtype=torch.float32),
                    angle_std=torch.as_tensor(
                        (angles - stats["angle_mean"]) / stats["angle_sd"], dtype=torch.float32,
                    ),
                    angle_deg=angles,
                    contact=load_step_contact_any(name, len(angles), gait_root=gait_root),
                    phase=torch.from_numpy(np.linspace(0, 1, len(rect), endpoint=False, dtype=np.float32)),
                ))
    return bank, stats


def prepare_multisubject_pool(
    subjects: tuple[str, ...], frontend: str = "rect_only_5ms", *,
    cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict]:
    """Fit shared motion statistics on source Train trials and EMG per source subject."""
    groups_by_subject = [subject_groups(subject) for subject in subjects]
    train_angles = np.concatenate([
        angles for groups in groups_by_subject for trial in groups["train"]
        for _, _, angles in _step_frames(_load_trial(trial, cache))
    ])
    shared_angle_stats = _fit_stats("angle", train_angles)
    merged_bank = {split: [] for split in ("train", "valid", "test")}
    for groups in groups_by_subject:
        bank, _ = prepare_subject_splits_any(
            groups, frontend, angle_stats=shared_angle_stats, cache=cache, gait_root=gait_root,
        )
        for split, samples in merged_bank.items():
            samples.extend(bank[split])
    return merged_bank, shared_angle_stats


def adapt_with_dropout(
    model: UnifiedHopfFlow, emg: Tensor, lengths: Tensor, subjects: list[str], *,
    adapter_dropout: float, sample_u: bool,
) -> dict[str, Tensor]:
    """Route each [time, channels] sample through both subject modules or neither."""
    if model.training and adapter_dropout > 0:
        dropped = torch.rand(len(subjects)) < adapter_dropout
        subjects = ["" if drop else subject for subject, drop in zip(subjects, dropped.tolist())]
    return model(emg, lengths, subjects, sample_u=sample_u)


def train_scaling_tier(
    n_sources: int, source_subjects: tuple[str, ...], train_samples: list[UnifiedStep],
    valid_samples: list[UnifiedStep], args: argparse.Namespace, outdir: Path,
) -> dict:
    """Fit one source model for a fixed number of Adam steps and save the best checkpoint."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    model = UnifiedHopfFlow(source_subjects).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    batch_size = min(args.batch_size, len(train_samples))
    valid = flow_batch(valid_samples, device)

    def objective(batch: FlowBatch, beta: float, adapter_dropout: float) -> Tensor:
        output = adapt_with_dropout(
            model, batch.emg, batch.lengths, batch.subjects,
            adapter_dropout=adapter_dropout, sample_u=model.training,
        )
        logits = model.predict_contact_logits(output["z_ctrl"])
        return (
            kinematic_loss(output, batch, args.vel_weight)
            + args.auto_weight * step_mse(output["pred_auto"] - batch.angles, batch.mask)
            + beta * output["kl"]
            + args.diffeo_reg * model.diffeo_readout.deformation_energy(output["z_ctrl"][batch.mask])
            + args.contact_weight * contact_prediction_loss(logits, batch.contact, batch.mask)
        )

    best_loss = float("inf")
    for step in range(1, args.grad_steps + 1):
        model.train()
        batch = flow_batch(rng.sample(train_samples, batch_size), device)
        beta = args.kl_max * (1 - 0.99 ** (step / 2.0))
        optimizer.zero_grad()
        objective(batch, beta, args.adapter_dropout).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.grad_steps:
            model.eval()
            with torch.no_grad():
                valid_loss = objective(valid, args.kl_max, 0.0).item()
            if valid_loss < best_loss:
                best_loss, best_step = valid_loss, step
                best_state = deepcopy(model.state_dict())
            print(f"N={n_sources} step={step}/{args.grad_steps} valid={valid_loss:.6f} best_step={best_step}", flush=True)

    models_dir = outdir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, models_dir / f"source_n{n_sources}.pt")
    return {
        "n_sources": n_sources, "source_subjects": source_subjects,
        "n_train_steps": len(train_samples), "n_valid_steps": len(valid_samples),
        "best_step": best_step, "valid_loss": best_loss,
    }


def evaluate_target_scenario_a(
    model_path: Path, source_subjects: tuple[str, ...], target_subject: str,
    source_angle_stats: dict, args: argparse.Namespace,
) -> dict:
    """Evaluate target Trial05 transfer with calibration and UKF selection on level trials."""
    device = torch.device(args.device)
    model = UnifiedHopfFlow(source_subjects).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval().requires_grad_(False)
    torch.manual_seed(args.seed)

    groups = subject_groups(target_subject, (SCENES[0],))
    groups["test"] = subject_groups(target_subject)["test"]
    bank, _ = prepare_subject_splits_any(groups, args.frontend, angle_stats=source_angle_stats)
    zero_shot, _ = evaluate_flow(model, bank["test"], source_angle_stats)

    model.add_subject(target_subject)
    parameters = model.freeze_for_subject_calibration(target_subject)
    optimizer = torch.optim.Adam(parameters, lr=args.calib_lr)
    train, valid = (flow_batch(bank[key], device) for key in ("train", "valid"))
    adapter = model.adapters[target_subject]
    calibrator = model.calibrators[target_subject]

    def objective(is_training: bool, _epoch: int) -> Tensor:
        batch = train if is_training else valid
        readin_l2 = sum(parameter.square().sum() for parameter in adapter.parameters())
        return (
            kinematic_loss(predict_flow(model, batch), batch, args.vel_weight)
            + 0.05 * calibrator.identity_penalty()
            + 0.01 * readin_l2
        )

    calibration = fit_epochs(f"{target_subject} calib_level", model, optimizer, args.calib_epochs, objective)
    ukf, q_diag, r_var = fit_ukf(model, bank["valid"], source_angle_stats, args.hip_obs_std_deg)
    calibrated, _ = evaluate_flow(model, bank["test"], source_angle_stats, q_diag=q_diag, r_var=r_var)
    return {
        "target_subject": target_subject,
        "target_splits": groups,
        "zero_shot": {"kinematics": zero_shot["controlled"], "contact": zero_shot["contact"]},
        "calib_level": {
            "validation": calibration, "kinematics": calibrated["controlled"], "contact": calibrated["contact"],
        },
        "calib_level_ukf": {
            "ukf": ukf, "kinematics": calibrated["controlled_ukf_hip"], "contact": calibrated["contact"],
        },
    }
