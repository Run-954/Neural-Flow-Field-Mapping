from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy import io, signal
from torch import Tensor

from src.data import CACHE_SCENES, CHANNELS, RAW_CACHE, StepSample, rectify_trial_500hz

FRONTENDS = ("filtered_50ms", "rect_only_5ms", "hp10_rect_8ms")
CORRUPTIONS = ("clean", "snr10", "snr5", "drop2")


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


def prepare_frontend_splits(
    groups: dict[str, list[str]], frontend: str, cache: Path = RAW_CACHE,
) -> tuple[dict[str, list[StepSample]], dict]:
    """Build native 100 Hz steps with scaling fitted only on training trials."""
    trials = {}
    for trial_id in dict.fromkeys(trial for group in groups.values() for trial in group):
        subject, scene, trial = trial_id.split("/")
        filename = f"{subject}_{CACHE_SCENES.get(scene, scene)}_{trial}.mat"
        trials[trial_id] = io.loadmat(cache / filename, simplify_cells=True)

    train_raw = np.concatenate([trials[trial_id]["emg_raw"] for trial_id in groups["train"]])
    train_mean = np.asarray(train_raw, dtype=np.float64).mean(axis=0)
    rect_trials = {
        trial_id: extract_trial_rect(raw["emg_raw"], train_mean, frontend)
        for trial_id, raw in trials.items()
    }
    train_rect = np.concatenate([rect[50 * spf:] for rect, spf in (
        rect_trials[trial_id] for trial_id in groups["train"]
    )])
    rect_p999, rect_p95 = np.percentile(train_rect, [99.9, 95], axis=0)
    stats = {"raw_emg_mean": train_mean, "rect_p999": rect_p999, "rect_p95": rect_p95}

    steps_by_group: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for split, trial_ids in groups.items():
        steps_by_group[split] = samples = []
        for trial_id in trial_ids:
            raw = trials[trial_id]
            steps = raw["steps"]
            steps = sorted([steps] if isinstance(steps, dict) else steps, key=lambda step: int(step["target_frame"][0]))
            rect, spf = rect_trials[trial_id]
            scaled = np.minimum(rect, rect_p999) / rect_p95
            for i, step in enumerate(steps):
                start, end = map(int, step["target_frame"][:2])
                next_start = int(steps[i + 1]["target_frame"][0]) if i + 1 < len(steps) else None
                scored_end = end - int(next_start == end)
                local_start = start - int(raw["total_frame"][0])
                n_frames = scored_end - start + 1
                # The last sample of each averaging window lands on its motion frame.
                window = scaled[local_start * spf - (spf - 1) : (local_start + n_frames - 1) * spf + 1]
                rect_100 = window.reshape(n_frames, spf, len(CHANNELS)).mean(axis=1)
                angle_deg = np.asarray(step["motion_deg"], dtype=np.float32)[1:n_frames]
                samples.append((f"{trial_id}/Step{i + 1:02d}", rect_100, np.log1p(rect_100), angle_deg))

    for key, column in (("emg", 2), ("angle", 3)):
        values = np.concatenate([sample[column] for sample in steps_by_group["train"]])
        stats[f"{key}_mean"] = values.mean(axis=0)
        stats[f"{key}_sd"] = values.std(axis=0).clip(min=1e-6)

    bank: dict[str, list[StepSample]] = {}
    for split, samples in steps_by_group.items():
        bank[split] = []
        for name, rect, log_emg, angle_deg in samples:
            subject, scene, _, _ = name.split("/")
            bank[split].append(StepSample(
                name=name,
                subject=subject,
                scene=scene,
                emg=torch.as_tensor((log_emg - stats["emg_mean"]) / stats["emg_sd"], dtype=torch.float32),
                emg_rect=torch.as_tensor(rect, dtype=torch.float32),
                angle_std=torch.as_tensor((angle_deg - stats["angle_mean"]) / stats["angle_sd"], dtype=torch.float32),
                angle_deg=angle_deg,
                phase=torch.from_numpy(np.linspace(0.0, 1.0, len(rect), endpoint=False, dtype=np.float32)),
            ))
    return bank, stats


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
