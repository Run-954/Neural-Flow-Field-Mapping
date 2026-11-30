from collections import defaultdict

import numpy as np


def motion_metrics(truth_deg: np.ndarray, pred_deg: np.ndarray, fs: float = 100.0) -> dict:
    """Score aligned [time, 2] hip and knee angles for one step, in physical units."""
    error = pred_deg - truth_deg
    truth_centered = truth_deg - truth_deg.mean(axis=0)
    pred_centered = pred_deg - pred_deg.mean(axis=0)
    vel_error = (np.diff(pred_deg, axis=0) - np.diff(truth_deg, axis=0)) * fs
    n_frames = len(truth_deg)
    max_lag = min(20, n_frames - 1)
    lags = np.arange(-max_lag, max_lag + 1)
    # Positive lag pairs an earlier truth frame with a later prediction frame.
    correlation = np.stack([
        (truth_centered[max(-lag, 0) : n_frames - max(lag, 0)]
         * pred_centered[max(lag, 0) : n_frames - max(-lag, 0)]).sum(axis=0)
        for lag in lags
    ])
    return {
        "rmse_deg": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "r2": (1 - np.sum(error**2, axis=0) / np.sum(truth_centered**2, axis=0)).tolist(),
        "lag_ms": (lags[correlation.argmax(axis=0)] * (1000.0 / fs)).tolist(),
        "jerk_rms_deg_s3": np.sqrt(np.mean((np.diff(pred_deg, n=3, axis=0) * fs**3)**2, axis=0)).tolist(),
        "vel_rmse_deg_s": np.sqrt(np.mean(vel_error**2, axis=0)).tolist(),
    }


def summarize_by_scene(records: list[dict]) -> dict:
    """Compute equal-step averages within each scene and over all steps."""
    groups = defaultdict(list)
    for record in records:
        groups[record["scene"]].append(record)
    groups["macro"] = records
    return {
        scene: {
            metric: np.mean([record[metric] for record in steps], axis=0).tolist()
            for metric in steps[0]
            if metric != "scene"
        }
        for scene, steps in groups.items()
    }
