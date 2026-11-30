from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from .data import CACHE_SCENES, StepSample

S001_TRC_ROOT = Path("D:/FDUROP/2025Gait120/Gait120_001_to_010/S001/MotionCapture")
FOOT_MARKERS = ("LHEE", "LTOE", "RHEE", "RTOE")


def load_step_contact(
    sample: StepSample, trc_root: Path = S001_TRC_ROOT, speed_thresh_m_s: float = 0.35, dt: float = 0.01
) -> Tensor:
    """Estimate frame-two-aligned contact [time, left/right] from TRC marker speeds."""
    _, scene, trial, step_name = sample.name.split("/")
    path = trc_root / CACHE_SCENES.get(scene, scene) / "TRC" / trial / f"{step_name}.trc"
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[3].split("\t")
    columns = [header.index(marker) for marker in FOOT_MARKERS]
    rows = [line.split("\t") for line in lines[6:] if line.strip()]
    points_mm = np.asarray([[row[col:col + 3] for col in columns] for row in rows], dtype=np.float64)
    # Centered differences in the interior, one-sided at the segment endpoints.
    velocity_m_s = np.gradient(points_mm, dt, axis=0) / 1000.0
    speed = np.linalg.norm(velocity_m_s, axis=-1)
    left_speed = np.minimum(speed[:, 0], speed[:, 1])
    right_speed = np.minimum(speed[:, 2], speed[:, 3])
    foot_speed = np.stack((left_speed, right_speed), axis=-1)[:len(sample.angle_deg)]
    return torch.from_numpy((foot_speed < speed_thresh_m_s).astype(np.float32))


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
