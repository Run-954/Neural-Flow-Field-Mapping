from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import io, signal
from scipy.stats import rankdata
from torch import Tensor

from .data import CACHE_SCENES, CHANNELS, RAW_CACHE, SCENES, rectify_trial_500hz

GAIT120_ROOT = Path("D:/FDUROP/2025Gait120")
FOOT_MARKERS = ("LHEE", "LTOE", "RHEE", "RTOE")
FRONTENDS = ("rect_only_5ms", "hp10_rect_8ms", "filtered_50ms")
CORRUPTIONS = ("clean", "snr10", "snr5", "drop2")
SOURCE_SUBJECTS = ("S001", "S002", "S003", "S004")
TARGET_SUBJECT = "S014"


@dataclass
class UnifiedStep:
    """One native 100 Hz step. Angles and bilateral contact start at frame two."""

    name: str
    subject: str
    scene: str
    emg: Tensor
    emg_rect: Tensor
    angle_std: Tensor
    angle_deg: np.ndarray
    contact: Tensor
    phase: Tensor


def subject_groups(subject: str, scenes: tuple[str, ...] = SCENES) -> dict[str, list[str]]:
    """Assign whole trials 01–03, 04 and 05 to Train, Valid and Test."""
    return {
        split: [f"{subject}/{scene}/Trial{i:02d}" for scene in scenes for i in trials]
        for split, trials in (("train", range(1, 4)), ("valid", (4,)), ("test", (5,)))
    }


def subject_trc_path(sample_name: str, gait_root: Path = GAIT120_ROOT) -> Path:
    """Resolve a cache step name to its native motion-capture TRC."""
    subject, scene, trial, step_name = sample_name.split("/")
    group = "Gait120_001_to_010" if int(subject[1:]) <= 10 else "Gait120_011_to_020"
    return gait_root / group / subject / "MotionCapture" / CACHE_SCENES.get(scene, scene) / "TRC" / trial / f"{step_name}.trc"


def load_step_contact(
    sample_name: str, n_angle_frames: int, speed_thresh_m_s: float = 0.35,
    dt: float = 0.01, gait_root: Path = GAIT120_ROOT,
) -> Tensor:
    """Estimate [frames, left/right] contact from heel and toe speeds in m/s."""
    lines = subject_trc_path(sample_name, gait_root).read_text(encoding="utf-8").splitlines()
    header = lines[3].split("\t")
    columns = [header.index(marker) for marker in FOOT_MARKERS]
    rows = [line.split("\t") for line in lines[6:] if line.strip()]
    points_mm = np.asarray([[row[col:col + 3] for col in columns] for row in rows], dtype=np.float64)
    speed = np.linalg.norm(np.gradient(points_mm, dt, axis=0) / 1000.0, axis=-1)
    foot_speed = np.minimum(speed[:, (0, 2)], speed[:, (1, 3)])
    return torch.from_numpy((foot_speed[:n_angle_frames] < speed_thresh_m_s).astype(np.float32))

def extract_trial_rect(
    raw_emg: np.ndarray, train_mean: np.ndarray, frontend: str,
) -> tuple[np.ndarray, int]:
    """Rectify a whole 2 kHz trial causally and return samples per 100 Hz frame."""
    if frontend == "filtered_50ms":
        return rectify_trial_500hz(raw_emg, train_mean), 5
    centered = np.asarray(raw_emg, dtype=np.float64) - train_mean
    if frontend == "hp10_rect_8ms":
        sos = signal.butter(1, 10.0, btype="highpass", fs=2000.0, output="sos")
        centered = signal.sosfilt(sos, centered, axis=0)
    return np.abs(centered), 20


def _load_trial(trial_id: str, cache: Path) -> dict:
    subject, scene, trial = trial_id.split("/")
    return io.loadmat(cache / f"{subject}_{CACHE_SCENES.get(scene, scene)}_{trial}.mat", simplify_cells=True)


def _step_frames(raw: dict) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield step start, frame count and scored native angles with shared endpoints removed."""
    steps = raw["steps"]
    steps = sorted([steps] if isinstance(steps, dict) else steps, key=lambda step: int(step["target_frame"][0]))
    for i, step in enumerate(steps):
        start, end = map(int, step["target_frame"][:2])
        shares_endpoint = i + 1 < len(steps) and int(steps[i + 1]["target_frame"][0]) == end
        n_frames = end - start + 1 - int(shares_endpoint)
        yield start - int(raw["total_frame"][0]), n_frames, np.asarray(step["motion_deg"], dtype=np.float32)[1:n_frames]


def _fit_stats(key: str, values: np.ndarray) -> dict[str, np.ndarray]:
    return {f"{key}_mean": values.mean(axis=0), f"{key}_sd": values.std(axis=0).clip(min=1e-6)}


def prepare_subject_splits(
    groups: dict[str, list[str]], frontend: str = "rect_only_5ms", *,
    angle_stats: dict | None = None, emg_stats: dict | None = None,
    cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict]:
    """Align whole-trial causal EMG to native motion frames using training statistics."""
    trial_ids = dict.fromkeys(trial for ids in groups.values() for trial in ids)
    trials = {trial: _load_trial(trial, cache) for trial in trial_ids}
    fit_emg = emg_stats is None
    if fit_emg:
        train_raw = np.concatenate([trials[trial]["emg_raw"] for trial in groups["train"]])
        emg_stats = {"raw_emg_mean": train_raw.mean(axis=0, dtype=np.float64)}
    rect_trials = {
        trial: extract_trial_rect(raw["emg_raw"], emg_stats["raw_emg_mean"], frontend)
        for trial, raw in trials.items()
    }
    if fit_emg:
        train_rect = np.concatenate([
            rect[50 * spf:] for rect, spf in (rect_trials[trial] for trial in groups["train"])
        ])
        emg_stats["rect_p999"], emg_stats["rect_p95"] = np.percentile(train_rect, [99.9, 95], axis=0)

    steps_by_trial = {}
    for trial, raw in trials.items():
        rect, spf = rect_trials[trial]
        scaled = np.minimum(rect, emg_stats["rect_p999"]) / emg_stats["rect_p95"]
        steps_by_trial[trial] = steps = []
        for start, n_frames, angles in _step_frames(raw):
            # Causal 10 ms boxcar before decimation. Each window ends at its motion frame.
            window = scaled[start * spf - spf + 1:(start + n_frames - 1) * spf + 1]
            rect_100 = window.reshape(n_frames, spf, len(CHANNELS)).mean(axis=1)
            steps.append((rect_100, np.log1p(rect_100), angles))

    if fit_emg:
        emg_stats.update(_fit_stats("emg", np.concatenate([
            step[1] for trial in groups["train"] for step in steps_by_trial[trial]
        ])))
    if angle_stats is None:
        angle_stats = _fit_stats("angle", np.concatenate([
            step[2] for trial in groups["train"] for step in steps_by_trial[trial]
        ]))

    bank = {}
    for split, ids in groups.items():
        bank[split] = samples = []
        for trial in ids:
            subject, scene, _ = trial.split("/")
            for i, (rect, log_emg, angles) in enumerate(steps_by_trial[trial], 1):
                name = f"{trial}/Step{i:02d}"
                samples.append(UnifiedStep(
                    name=name, subject=subject, scene=scene,
                    emg=torch.as_tensor((log_emg - emg_stats["emg_mean"]) / emg_stats["emg_sd"], dtype=torch.float32),
                    emg_rect=torch.as_tensor(rect, dtype=torch.float32),
                    angle_std=torch.as_tensor(
                        (angles - angle_stats["angle_mean"]) / angle_stats["angle_sd"], dtype=torch.float32,
                    ),
                    angle_deg=angles,
                    contact=load_step_contact(name, len(angles), gait_root=gait_root),
                    phase=torch.from_numpy(np.linspace(0, 1, len(rect), endpoint=False, dtype=np.float32)),
                ))
    stats = {key: emg_stats[key] for key in ("raw_emg_mean", "rect_p999", "rect_p95", "emg_mean", "emg_sd")}
    stats.update({key: angle_stats[key] for key in ("angle_mean", "angle_sd")})
    return bank, stats


def prepare_multisubject_splits(
    subjects: tuple[str, ...], frontend: str = "rect_only_5ms", *,
    cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict]:
    """Pool Train motion across subjects and preserve subject-specific Train EMG scaling."""
    groups_by_subject = [subject_groups(subject) for subject in subjects]
    angles = np.concatenate([
        angles for groups in groups_by_subject for trial in groups["train"]
        for _, _, angles in _step_frames(_load_trial(trial, cache))
    ])
    shared_angle_stats = _fit_stats("angle", angles)
    merged = {split: [] for split in ("train", "valid", "test")}
    for groups in groups_by_subject:
        bank, _ = prepare_subject_splits(
            groups, frontend, angle_stats=shared_angle_stats, cache=cache, gait_root=gait_root,
        )
        for split in merged:
            merged[split].extend(bank[split])
    return merged, shared_angle_stats

def zero_phase_ref_envelope(emg_rect: np.ndarray, cutoff_hz: float = 5.0, fs: float = 100.0) -> np.ndarray:
    """Return the offline [time, channels] reference for evaluation only."""
    sos = signal.butter(4, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, emg_rect, axis=0).clip(min=0.0).astype(np.float32)


def corrupt_emg_batch(emg_in: Tensor, lengths: Tensor, mode: str, seed: int) -> Tensor:
    """Perturb [batch, time, channels] model inputs with a local RNG."""
    if mode == "clean":
        return emg_in
    generator = torch.Generator(device=emg_in.device).manual_seed(seed)
    if mode == "drop2":
        corrupted = emg_in.clone()
        for step in corrupted:
            channels = torch.randperm(step.size(-1), generator=generator, device=emg_in.device)[:2]
            step[:, channels] = 0
        return corrupted

    snr_db = {"snr10": 10.0, "snr5": 5.0}[mode]
    mask = torch.arange(emg_in.size(1), device=emg_in.device) < lengths[:, None]
    rms = emg_in[mask].square().mean(dim=0).sqrt()
    noise_std = rms * (10.0 ** (-snr_db / 20.0))
    corrupted = emg_in.clone()
    valid_shape = (mask.sum().item(), emg_in.size(-1))
    noise = torch.randn(valid_shape, generator=generator, device=emg_in.device, dtype=emg_in.dtype)
    corrupted[mask] += noise * noise_std
    return corrupted


def binary_auroc(truth: np.ndarray, score: np.ndarray) -> float:
    """Compute Mann–Whitney AUROC with average ranks for ties."""
    positive = truth.astype(bool)
    n_pos = positive.sum()
    n_neg = positive.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = rankdata(score)[positive].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def contact_metrics(truth: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Score frame-wise contact [time, left/right] and the joint four-state label."""
    truth = truth.astype(bool)
    predicted = probs >= 0.5
    true_positive = (predicted & truth).sum(axis=0)
    f1_denom = predicted.sum(axis=0) + truth.sum(axis=0)
    f1 = np.divide(2 * true_positive, f1_denom, out=np.zeros(2), where=f1_denom > 0)
    truth_state = 2 * truth[:, 0] + truth[:, 1]
    predicted_state = 2 * predicted[:, 0] + predicted[:, 1]
    return {
        "accuracy": float((predicted == truth).mean()),
        "f1": float(f1.mean()),
        "auroc": float(np.mean([binary_auroc(truth[:, i], probs[:, i]) for i in range(2)])),
        "config_acc": float((predicted_state == truth_state).mean()),
    }
