from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import io, signal
from torch import Tensor

RAW_CACHE = Path("D:/Projects/cebra-lfads-gait120-v010/datasets/gait120_v010_raw_trials")
SCENES = ("LevelWalking", "RampAscent", "RampDescent", "StairAscent", "StairDescent")
CHANNELS = ("VL", "RF", "VM", "TA", "BF", "ST", "GM", "GL", "SM", "SL", "PL", "PB")
CACHE_SCENES = {"RampAscent": "SlopeAscent", "RampDescent": "SlopeDescent"}


@dataclass
class StepSample:
    """One gait step at 100 Hz, with hip and knee targets starting at frame two."""

    name: str
    subject: str
    scene: str
    emg: Tensor
    emg_rect: Tensor
    angle_std: Tensor
    angle_deg: np.ndarray
    phase: Tensor


def rectify_trial_500hz(raw_emg: np.ndarray, train_mean: np.ndarray) -> np.ndarray:
    """Filter one [samples, channels] trial causally from zero state, retaining the 50.5 ms FIR delay."""
    x = np.asarray(raw_emg, dtype=np.float64) - train_mean
    b, a = signal.iirnotch(60.0, 30.0, fs=2000.0)
    x = signal.lfilter(b, a, x, axis=0)
    sos = signal.butter(4, (20.0, 500.0), btype="bandpass", fs=2000.0, output="sos")
    x = np.abs(signal.sosfilt(sos, x, axis=0))
    fir = signal.firwin(203, 225.0, fs=2000.0, window=("kaiser", 7.85726))
    x = signal.lfilter(fir, [1.0], x, axis=0)
    return np.maximum(x[::4], 0.0)


def prepare_splits(
    groups: dict[str, list[str]], cache: Path = RAW_CACHE, stats: dict | None = None
) -> tuple[dict[str, list[StepSample]], dict]:
    """Read trial splits, fit or reuse training statistics, and return aligned steps."""
    trials = {}
    cache_scenes = CACHE_SCENES if cache.resolve() == RAW_CACHE.resolve() else {}
    for trial_id in dict.fromkeys(trial for group in groups.values() for trial in group):
        subject, scene, trial = trial_id.split("/")
        cache_id = "/".join((subject, cache_scenes.get(scene, scene), trial))
        trials[trial_id] = io.loadmat(cache / (cache_id.replace("/", "_") + ".mat"), simplify_cells=True)

    fit_stats = stats is None
    if fit_stats:
        train_emg = np.concatenate([trials[trial_id]["emg_raw"] for trial_id in groups["train"]])
        stats = {"raw_emg_mean": np.asarray(train_emg, dtype=np.float64).mean(axis=0)}
    rect_trials = {
        trial_id: rectify_trial_500hz(raw["emg_raw"], stats["raw_emg_mean"])
        for trial_id, raw in trials.items()
    }
    if fit_stats:
        train_rect = np.concatenate([rect_trials[trial_id][250:] for trial_id in groups["train"]])
        stats["rect_p999"], stats["rect_p95"] = np.percentile(train_rect, [99.9, 95], axis=0)

    steps_by_group: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for split, trial_ids in groups.items():
        steps_by_group[split] = samples = []
        for trial_id in trial_ids:
            raw = trials[trial_id]
            steps = raw["steps"]
            steps = sorted([steps] if isinstance(steps, dict) else steps, key=lambda step: int(step["target_frame"][0]))
            x_500 = np.minimum(rect_trials[trial_id], stats["rect_p999"]) / stats["rect_p95"]
            for i, step in enumerate(steps):
                start, end = map(int, step["target_frame"][:2])
                next_start = int(steps[i + 1]["target_frame"][0]) if i + 1 < len(steps) else None
                scored_end = end - int(next_start == end)
                local_start = start - int(raw["total_frame"][0])
                n_frames = scored_end - start + 1
                # Each five-sample window ends at its corresponding native motion frame.
                rect_100 = x_500[local_start * 5 - 4 : (local_start + n_frames - 1) * 5 + 1]
                rect_100 = rect_100.reshape(n_frames, 5, len(CHANNELS)).mean(axis=1)
                angle_deg = np.asarray(step["motion_deg"], dtype=np.float32)[1:n_frames]
                phase = np.linspace(0.0, 1.0, n_frames, endpoint=False, dtype=np.float32)
                samples.append((f"{trial_id}/Step{i + 1:02d}", rect_100, np.log1p(rect_100), angle_deg, phase))

    if fit_stats:
        for key, column in (("emg", 2), ("angle", 3)):
            values = np.concatenate([sample[column] for sample in steps_by_group["train"]])
            stats[f"{key}_mean"] = values.mean(axis=0)
            stats[f"{key}_sd"] = values.std(axis=0).clip(min=1e-6)

    bank: dict[str, list[StepSample]] = {}
    for split, samples in steps_by_group.items():
        bank[split] = []
        for name, rect, log_emg, angle_deg, phase in samples:
            subject, scene, _, _ = name.split("/")
            bank[split].append(StepSample(
                name=name,
                subject=subject,
                scene=scene,
                emg=torch.as_tensor((log_emg - stats["emg_mean"]) / stats["emg_sd"], dtype=torch.float32),
                emg_rect=torch.as_tensor(rect, dtype=torch.float32),
                angle_std=torch.as_tensor((angle_deg - stats["angle_mean"]) / stats["angle_sd"], dtype=torch.float32),
                angle_deg=angle_deg,
                phase=torch.from_numpy(phase),
            ))
    return bank, stats


def s001_multiscene_groups(unseen_scene: str = "StairAscent") -> dict[str, list[str]]:
    """Split S001 by whole trial and reserve all five trials of one scene."""
    seen = [scene for scene in SCENES if scene != unseen_scene]
    return {
        "train": [f"S001/{scene}/Trial{i:02d}" for scene in seen for i in range(1, 4)],
        "valid": [f"S001/{scene}/Trial04" for scene in seen],
        "test_seen": [f"S001/{scene}/Trial05" for scene in seen],
        "test_unseen": [f"S001/{unseen_scene}/Trial{i:02d}" for i in range(1, 6)],
    }


def s001_allscenes_groups() -> dict[str, list[str]]:
    """Split each S001 scene into disjoint train, validation, and test trials."""
    return {
        "train": [f"S001/{scene}/Trial{i:02d}" for scene in SCENES for i in range(1, 4)],
        "valid": [f"S001/{scene}/Trial04" for scene in SCENES],
        "test": [f"S001/{scene}/Trial05" for scene in SCENES],
    }
