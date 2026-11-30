from __future__ import annotations

from copy import copy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .causal_flow import CausalUnifiedHopfFlow, OnlineStreamingFilter
from .data import CACHE_SCENES, CHANNELS, RAW_CACHE, SCENES
from .metrics import motion_metrics, summarize_by_scene
from .unified_data import (
    FOOT_MARKERS, GAIT120_ROOT, UnifiedStep, _fit_stats, _load_trial, _step_frames,
    contact_metrics, extract_trial_rect, subject_groups,
)

SOURCE_POOL_16 = (
    "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008",
    "S009", "S010", "S011", "S012", "S013", "S015", "S016", "S018",
)
TARGET_SUBJECTS = ("S014", "S019", "S020", "S021")


def subject_trc_path_any(sample_name: str, gait_root: Path = GAIT120_ROOT) -> Path:
    """Resolve the native TRC for a Gait120 step from S001 through S040."""
    subject, scene, trial, step = sample_name.split("/")
    first = (int(subject[1:]) - 1) // 10 * 10 + 1
    group = f"Gait120_{first:03d}_to_{first + 9:03d}"
    return gait_root / group / subject / "MotionCapture" / CACHE_SCENES.get(scene, scene) / "TRC" / trial / f"{step}.trc"


def _step_contact(name: str, n_frames: int, gait_root: Path) -> Tensor:
    lines = subject_trc_path_any(name, gait_root).read_text(encoding="utf-8").splitlines()
    header = lines[3].split("\t")
    columns = [header.index(marker) for marker in FOOT_MARKERS]
    rows = [line.split("\t") for line in lines[6:] if line.strip()]
    points_mm = np.asarray([[row[col:col + 3] for col in columns] for row in rows], dtype=np.float64)
    speed_m_s = np.linalg.norm(np.gradient(points_mm, 0.01, axis=0) / 1000, axis=-1)
    foot_speed_m_s = np.minimum(speed_m_s[:, (0, 2)], speed_m_s[:, (1, 3)])
    return torch.from_numpy((foot_speed_m_s[:n_frames] < 0.35).astype(np.float32))


def prepare_subject_splits_any(
    groups: dict[str, list[str]], frontend: str = "rect_only_5ms", *,
    angle_stats: dict[str, np.ndarray] | None = None,
    cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict[str, np.ndarray]]:
    """Align causal EMG to 100 Hz motion using this subject's Train EMG statistics."""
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
            # Average a causal 10 ms boxcar ending at each native motion frame.
            window = scaled[start * spf - spf + 1:(start + n_frames - 1) * spf + 1]
            rect_100 = window.reshape(n_frames, spf, len(CHANNELS)).mean(axis=1)
            steps.append((rect_100, np.log1p(rect_100), angles))

    train_steps = [step for trial in groups["train"] for step in steps_by_trial[trial]]
    emg_stats = _fit_stats("emg", np.concatenate([log_emg for _, log_emg, _ in train_steps]))
    if angle_stats is None:
        angle_stats = _fit_stats("angle", np.concatenate([angles for _, _, angles in train_steps]))
    stats = {"raw_emg_mean": raw_emg_mean, "rect_p999": rect_p999, "rect_p95": rect_p95, **emg_stats, **angle_stats}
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
                    angle_std=torch.as_tensor((angles - stats["angle_mean"]) / stats["angle_sd"], dtype=torch.float32),
                    angle_deg=angles, contact=_step_contact(name, len(angles), gait_root),
                    phase=torch.from_numpy(np.linspace(0, 1, len(rect), endpoint=False, dtype=np.float32)),
                ))
    return bank, stats


def prepare_multisubject_pool_any(
    subjects: tuple[str, ...], frontend: str = "rect_only_5ms", *,
    cache: Path = RAW_CACHE, gait_root: Path = GAIT120_ROOT,
) -> tuple[dict[str, list[UnifiedStep]], dict[str, np.ndarray]]:
    """Pool source Train angles while fitting each subject's Train EMG separately."""
    groups_by_subject = [subject_groups(subject) for subject in subjects]
    train_angles = np.concatenate([
        angles for groups in groups_by_subject for trial in groups["train"]
        for _, _, angles in _step_frames(_load_trial(trial, cache))
    ])
    stats = _fit_stats("angle", train_angles)
    merged = {split: [] for split in ("train", "valid", "test")}
    for groups in groups_by_subject:
        bank, _ = prepare_subject_splits_any(groups, frontend, angle_stats=stats, cache=cache, gait_root=gait_root)
        for split, samples in merged.items():
            samples.extend(bank[split])
    return merged, stats


def adapt_with_dropout(
    model: CausalUnifiedHopfFlow, emg: Tensor, lengths: Tensor, subjects: list[str], *,
    adapter_dropout: float, sample_u: bool,
) -> dict[str, Tensor]:
    """Route each training sample through both private modules or through neither."""
    if model.training:
        dropped = (torch.rand(len(subjects)) < adapter_dropout).tolist()
        subjects = ["" if drop else subject for subject, drop in zip(subjects, dropped)]
    return model(emg, lengths, subjects, sample_u=sample_u)


@torch.no_grad()
def fit_static_zero_offset(model: CausalUnifiedHopfFlow, level_train: list[UnifiedStep]) -> Tensor:
    """Estimate the two standardized offsets over valid Level Train frames."""
    emg = pad_sequence([sample.emg for sample in level_train], batch_first=True).to(model.raw_omega)
    lengths = torch.tensor([len(sample.emg) for sample in level_train])
    truth_std = pad_sequence([sample.angle_std for sample in level_train], batch_first=True).to(emg)
    mask = torch.arange(1, emg.size(1), device=emg.device) < lengths.to(emg.device)[:, None]
    pred_ctrl = model(emg, lengths, sample_u=False)["pred_ctrl"]
    return (truth_std - pred_ctrl)[mask].mean(dim=0)


@torch.no_grad()
def install_zero_offset_calibrator(model: CausalUnifiedHopfFlow, target: str, offset_std: Tensor) -> None:
    """Install identity modules and set only the two standardized angle biases."""
    model.add_subject(target)
    model.calibrators[target].bias.copy_(offset_std)


class SubjectStreamingFilter(OnlineStreamingFilter):
    """Apply the subject read-in per EMG frame and the calibrator to every decode."""

    def __init__(
        self, model: CausalUnifiedHopfFlow, q_diag: Tensor | None, r_var: float, *, subject: str | None = None,
    ) -> None:
        # Keep the subject-bound decoder local to this stream, including UKF sigma-point decoding.
        stream_model = copy(model)
        stream_model.decode = partial(model.decode, subject=subject)
        process_diag = model.raw_omega.new_zeros(2 + model.ctrl_dim) if q_diag is None else q_diag
        super().__init__(stream_model, process_diag, r_var)
        self.subject = subject

    def _encode_frame(self, emg_t: Tensor) -> Tensor:
        if self.subject in self.model.adapters:
            emg_t = self.model.adapters[self.subject](emg_t)
        return super()._encode_frame(emg_t)


def _scene_averages(scenes: dict[str, dict]) -> dict:
    return {
        **{scene: scenes[scene] for scene in SCENES},
        "seen_level": scenes[SCENES[0]],
        **{
            name: {key: np.mean([scenes[scene][key] for scene in group], axis=0).tolist()
                   for key in scenes[group[0]]}
            for name, group in (("unseen_4scenes", SCENES[1:]), ("macro", SCENES))
        },
    }


@torch.no_grad()
def stream_evaluate_target(
    model: CausalUnifiedHopfFlow, samples: list[UnifiedStep], stats: dict, *,
    subject: str | None, q_diag: Tensor | None, r_var: float,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """Score frame-two-aligned motion and contact using independent 100 Hz step streams."""
    stream = SubjectStreamingFilter(model, q_diag, r_var, subject=subject)
    records, trajectories = [], {}
    by_scene = {scene: [] for scene in SCENES}
    for sample in samples:
        emg = sample.emg.to(model.raw_omega)
        hip = sample.angle_std[:, 0].to(emg) if q_diag is not None else [None] * (len(emg) - 1)
        stream.reset(emg[0])
        outputs = [stream.step(frame, obs) for frame, obs in zip(emg[1:], hip)]
        pred_std = torch.stack([row["angle_std"] for row in outputs]).cpu().numpy()
        pred_deg = pred_std * stats["angle_sd"] + stats["angle_mean"]
        step = {
            "truth_deg": sample.angle_deg, "pred_deg": pred_deg,
            "contact_truth": sample.contact.numpy(),
            "contact_probs": torch.stack([row["contact_probs"] for row in outputs]).cpu().numpy(),
        }
        trajectories[sample.name] = step
        by_scene[sample.scene].append(step)
        records.append({"scene": sample.scene, **motion_metrics(sample.angle_deg, pred_deg, fs=1 / model.dt)})

    contact = {}
    for horizon in (0, 10):
        index = model.contact_horizons.index(horizon)
        contact[f"h{horizon}"] = _scene_averages({
            scene: contact_metrics(
                np.concatenate([step["contact_truth"][horizon:] for step in steps]),
                np.concatenate([step["contact_probs"][:max(0, len(step["contact_truth"]) - horizon), index] for step in steps]),
            )
            for scene, steps in by_scene.items()
        })
    return {"kinematics": _scene_averages(summarize_by_scene(records)), "contact": contact}, trajectories
