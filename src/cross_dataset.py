from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io.matlab import MatReadError
from torch import Tensor, nn
from torch.nn import functional as F

from .causal_flow import CausalUnifiedHopfFlow
from .data import CACHE_SCENES, CHANNELS, RAW_CACHE, SCENES
from .online_capstone import TARGET_SUBJECTS, SubjectStreamingFilter, subject_trc_path_any
from .unified_data import FOOT_MARKERS, GAIT120_ROOT, _fit_stats, _load_trial, _step_frames, subject_groups

GAIT120_EXTRA_CACHE = Path(__file__).resolve().parents[1] / "runs" / "_cache_gait120_s23_s40"
GAIT9_ALIGNED = Path("D:/FDUROP/实验数据/Data/DataAligned.mat")
GAIT9_NORMALIZED = Path("D:/FDUROP/实验数据/Data/DataNormalized.mat")
GAIT9_SUBJECTS = ("Lv", "Zhou", "Song", "Trial_9", "Trial_11")
SPEEDS_KMH = dict(zip(("S2x0", "S2x5", "S3x0", "S3x5", "S4x0", "S4x5"), np.arange(2.0, 5.0, 0.5)))
CONDITIONS = {"treadmill": tuple(SPEEDS_KMH), "slope": ("ascent", "descent"),
              "stairs": ("u4", "u5", "d4", "d5")}
DATASET_CHANNELS = {"gait120": 12, "gait9": 14}
SPLITS = ("train", "valid", "test")
BOXCAR_SAMPLES = 20
LOGGER = logging.getLogger(__name__)


@dataclass
class CrossDatasetStep:
    """Native 100 Hz step with frame-aligned EMG, angles [hip, knee] and contact [left, right]."""

    name: str
    dataset: str
    subject: str
    scene: str
    emg: Tensor
    angle_std: Tensor
    angle_deg: np.ndarray
    contact: Tensor


@dataclass
class _NativeStep:
    name: str
    scene: str
    raw_emg: np.ndarray
    emg_indices: np.ndarray
    angle_deg: np.ndarray
    contact: np.ndarray


def _read_gait120_trial(trial: str) -> dict:
    subject, scene, trial_name = trial.split("/")
    filename = f"{subject}_{CACHE_SCENES.get(scene, scene)}_{trial_name}.mat"
    for cache in (RAW_CACHE, GAIT120_EXTRA_CACHE):
        if (cache / filename).is_file():
            return _load_trial(trial, cache)
    raise FileNotFoundError(f"{trial}: expected {filename} in either Gait120 cache")


def _trc_contact(name: str, motion_time_s: np.ndarray, gait_root: Path) -> np.ndarray:
    """Derive the bilateral marker-speed proxy from the native 100 Hz TRC."""
    lines = subject_trc_path_any(name, gait_root).read_text(encoding="utf-8-sig").splitlines()
    header = lines[3].rstrip("\t").split("\t")
    columns = [header.index(marker) for marker in FOOT_MARKERS]
    rows = [line.split() for line in lines[5:] if line.strip()]
    values = np.asarray(rows, dtype=np.float64)
    if (values.ndim != 2 or values.shape[0] != len(motion_time_s)
            or values.shape[1] != 2 + 3 * int(lines[2].split()[3]) or not np.isfinite(values).all()
            or not np.allclose(values[:, 1], motion_time_s, rtol=0, atol=5.1e-4)):
        raise ValueError(f"{name}: expected {len(motion_time_s)} finite TRC rows aligned with MOT timestamps")
    points_mm = values[:, np.asarray(columns)[:, None] + np.arange(3)]
    speed_m_s = np.linalg.norm(np.gradient(points_mm, 0.01, axis=0), axis=-1) / 1000
    return (np.minimum(speed_m_s[:, (0, 2)], speed_m_s[:, (1, 3)]) < 0.35).astype(np.float32)


def _gait120_steps(trial: str, raw: dict, gait_root: Path) -> list[_NativeStep]:
    emg = raw["emg_raw"]
    first, last = map(int, raw["total_frame"])
    if (raw["emg_fs_hz"] != 2000 or raw["motion_fs_hz"] != 100
            or len(raw["channel_names"]) != len(CHANNELS)
            or emg.shape != ((last - first + 1) * BOXCAR_SAMPLES, len(CHANNELS))
            or not np.isfinite(emg).all()):
        raise ValueError(f"{trial}: expected finite 2 kHz EMG with 12 channels and 20 samples per motion frame")
    steps = raw["steps"]
    steps = sorted([steps] if isinstance(steps, dict) else steps, key=lambda s: s["target_frame"][0])
    if not steps:
        raise ValueError(f"{trial}: expected at least one step")
    result = []
    for step_index, (start, n_frames, _) in enumerate(_step_frames(raw)):
        step = steps[step_index]
        name = f"{trial}/{step['name']}"
        angles = np.asarray(step["motion_deg"], dtype=np.float32)
        full_frames = int(np.diff(step["target_frame"])[0]) + 1
        time_s = np.asarray(step["time_s"], dtype=np.float64)
        if (angles.shape != (full_frames, 2) or not np.isfinite(angles).all()
                or time_s.shape != (full_frames,) or not np.isfinite(time_s).all()
                or not np.allclose(np.diff(time_s), 0.01, atol=1e-5)
                or not 0 <= start < start + full_frames <= last - first + 1 or n_frames < 2):
            raise ValueError(f"{name}: expected finite hip/knee angles over TargetFrame within TotalFrame")
        contact = _trc_contact(name, time_s, gait_root)
        # Match v0.7.0: a boxcar ends at frame * 20, including samples before the cycle.
        indices = (start + np.arange(n_frames)) * BOXCAR_SAMPLES
        result.append(_NativeStep(name, trial.split("/")[1], emg, indices, angles[:n_frames], contact[:n_frames]))
    return result


def discover_clean_gait120_subjects(exclude: tuple[str, ...] = TARGET_SUBJECTS) -> tuple[str, ...]:
    """Audit all 25 trials per candidate and return ordered, complete Gait120 subject IDs."""
    clean = []
    for index in range(1, 41):
        subject = f"S{index:03d}"
        if subject in exclude:
            continue
        trials = [trial for trials in subject_groups(subject).values() for trial in trials]
        try:
            for trial in trials:
                _gait120_steps(trial, _read_gait120_trial(trial), GAIT120_ROOT)
        except (OSError, ValueError, IndexError, KeyError, TypeError, MatReadError) as error:
            LOGGER.info("Excluding %s at %s: %s", subject, trial, error)
            continue
        clean.append(subject)
    return tuple(clean)


def _rect_scaled(steps: list[_NativeStep], stats: dict[str, np.ndarray]) -> list[np.ndarray]:
    offsets = np.arange(1 - BOXCAR_SAMPLES, 1)
    return [
        (np.minimum(np.abs(step.raw_emg[np.maximum(step.emg_indices[:, None] + offsets, 0)]
                          - stats["raw_emg_mean"]), stats["rect_p999"]) / stats["rect_p95"]).mean(axis=1)
        for step in steps
    ]


def _emg_stats(train_raw: np.ndarray, train_steps: list[_NativeStep], *,
               percentile_start: np.ndarray | None = None) -> dict[str, np.ndarray]:
    mean = train_raw.mean(axis=0, dtype=np.float64)
    percentile_raw = train_raw if percentile_start is None else train_raw[percentile_start]
    p999, p95 = np.percentile(np.abs(percentile_raw - mean), [99.9, 95], axis=0)
    stats = {"raw_emg_mean": mean, "rect_p999": p999, "rect_p95": p95.clip(min=1e-8)}
    log_emg = np.log1p(np.concatenate(_rect_scaled(train_steps, stats)))
    return {**stats, **_fit_stats("emg", log_emg)}


def _standardize_steps(
    steps: list[_NativeStep], subject: str, dataset: str, emg_stats: dict[str, np.ndarray],
    angle_stats: dict[str, np.ndarray],
) -> list[CrossDatasetStep]:
    rows = []
    for step, rect in zip(steps, _rect_scaled(steps, emg_stats)):
        rows.append(CrossDatasetStep(
            step.name, dataset, subject, step.scene,
            torch.as_tensor((np.log1p(rect) - emg_stats["emg_mean"]) / emg_stats["emg_sd"], dtype=torch.float32),
            torch.as_tensor((step.angle_deg - angle_stats["angle_mean"]) / angle_stats["angle_sd"], dtype=torch.float32),
            step.angle_deg, torch.from_numpy(step.contact),
        ))
    return rows


def load_gait120_subject(subject: str, *, level_calibration: bool = False) -> tuple[
    dict[str, list[CrossDatasetStep]], dict[str, np.ndarray],
]:
    """Fit native EMG scaling on Trial01–03 and keep untouched degree-valued targets."""
    native = {}
    train_emg = []
    groups = subject_groups(subject, (SCENES[0],)) if level_calibration else subject_groups(subject)
    groups["test"] = subject_groups(subject)["test"]
    for split, trials in groups.items():
        native[split] = []
        for trial in trials:
            raw = _read_gait120_trial(trial)
            native[split].extend(_gait120_steps(trial, raw, GAIT120_ROOT))
            if split == "train":
                train_emg.append(raw["emg_raw"])
    percentile_mask = np.concatenate([np.arange(len(emg)) >= 50 * BOXCAR_SAMPLES for emg in train_emg])
    emg_stats = _emg_stats(np.concatenate(train_emg), native["train"], percentile_start=percentile_mask)
    identity = {"angle_mean": np.zeros(2), "angle_sd": np.ones(2)}
    return {split: _standardize_steps(steps, subject, "gait120", emg_stats, identity)
            for split, steps in native.items()}, emg_stats


def _gait9_mode(subject: str, mode: str, aligned: h5py.Group, normalized: h5py.Group) -> dict[str, list[_NativeStep]]:
    steps_by_condition = {condition: [] for condition in CONDITIONS[mode]}
    emg = aligned["EMG"]
    n_emg = emg.shape[1]
    n_joint = aligned["Jointangle"].shape[1]
    if not n_joint or abs(n_emg / n_joint - 20.0) > 1.5:
        LOGGER.warning("Skipping %s/%s: EMG/motion ratio %s outside 20 ± 1.5",
                       subject, mode, n_emg / n_joint if n_joint else None)
        return steps_by_condition
    if emg.shape[0] < 14 or aligned["Jointangle"].shape[0] < 7:
        raise ValueError(f"{subject}/{mode}: expected at least 14 EMG and seven joint-angle rows")
    angles = np.rad2deg(aligned["Jointangle"][[0, 6], :].T)
    angles[:, 1] *= -1
    grf = aligned["GRF"][...]
    if grf.ndim != 2 or grf.shape[0] != 2 or grf.shape[1] == 0:
        raise ValueError(f"{subject}/{mode}: expected [left, right] by time GRF")
    grf_indices = np.rint(np.arange(n_joint) * (grf.shape[1] / n_joint)).astype(int).clip(max=grf.shape[1] - 1)
    contact_threshold = np.asarray([max(15, 0.08 * np.percentile(foot[np.isfinite(foot)], 95))
                                    if np.isfinite(foot).any() else np.nan for foot in grf])
    indexed_grf = grf[:, grf_indices].T
    contact = (indexed_grf > contact_threshold).astype(np.float32)

    intervals = []
    for condition in steps_by_condition:
        if condition not in normalized:
            continue
        boundaries = normalized[condition]["GRF"]
        starts, ends = (boundaries[key][...].ravel() for key in ("start", "end"))
        if starts.shape != ends.shape:
            raise ValueError(f"{subject}/{mode}/{condition}: GRF start/end must have matching shapes")
        for ordinal, (start, end) in enumerate(zip(starts, ends), 1):
            if np.isfinite([start, end]).all() and start == int(start) and end == int(end):
                # Preserve inclusive MATLAB endpoints except where the next step shares one.
                intervals.append((int(start) - 1, int(end), condition, ordinal))

    intervals.sort()
    bounded = [(start, stop, condition, ordinal) for start, stop, condition, ordinal in intervals
               if 0 <= start < stop <= n_joint and 50 <= stop - start <= 261]
    overlapping = set()
    for left, (_, stop, _, _) in enumerate(bounded):
        for right in range(left + 1, len(bounded)):
            if bounded[right][0] >= stop - 1:
                break
            overlapping.update((left, right))
    if overlapping:
        LOGGER.warning("Skipping %d overlapping intervals in %s/%s", len(overlapping), subject, mode)

    shared_starts = {start for start, _, _, _ in bounded}
    for index, (start, stop, condition, ordinal) in enumerate(bounded):
        if index in overlapping:
            continue
        stop -= int(stop - 1 in shared_starts)
        if not 50 <= stop - start <= 260:
            continue
        indices = np.rint(np.arange(start, stop) * (n_emg / n_joint)).astype(int).clip(max=n_emg - 1)
        # Pad at the cycle's first raw sample so a window never includes another split.
        raw = emg[:14, indices[0]:indices[-1] + 1].T
        if not (np.isfinite(raw).all() and np.isfinite(angles[start:stop]).all()
                and np.isfinite(indexed_grf[start:stop]).all()):
            continue
        name = f"{subject}/{mode}/{condition}/Step{ordinal:03d}"
        steps_by_condition[condition].append(
            _NativeStep(name, condition, raw, indices - indices[0],
                        angles[start:stop].astype(np.float32), contact[start:stop])
        )
    return steps_by_condition


def load_gait9_pool(
    angle_stats: dict[str, np.ndarray], frontend: str = "rect_only_5ms", *,
    subjects: tuple[str, ...] = GAIT9_SUBJECTS,
    normalization: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, list[CrossDatasetStep]]:
    """Join v7.3 aligned signals to normalized-file cycle bounds without rescaling durations."""
    if frontend != "rect_only_5ms":
        raise ValueError(f"Gait9 frontend {frontend!r}: expected rect_only_5ms")
    pool = {split: [] for split in SPLITS}
    with h5py.File(GAIT9_ALIGNED) as aligned, h5py.File(GAIT9_NORMALIZED) as normalized:
        for subject in subjects:
            raw = aligned[f"DataAligned/{subject}"]
            bounds = normalized[f"DataNormalized/{subject}/R"]
            native = {split: [] for split in SPLITS}
            for mode in CONDITIONS:
                if mode not in raw or mode not in bounds:
                    LOGGER.warning("Skipping missing Gait9 mode %s/%s", subject, mode)
                    continue
                for steps in _gait9_mode(subject, mode, raw[mode], bounds[mode]).values():
                    train_end = 3 * len(steps) // 5
                    valid_end = 4 * len(steps) // 5
                    for split, rows in zip(SPLITS, (steps[:train_end], steps[train_end:valid_end], steps[valid_end:])):
                        native[split].extend(rows)
            if not native["train"]:
                raise ValueError(f"Gait9/{subject}: no clean training cycles")
            train_raw = np.concatenate([step.raw_emg for step in native["train"]])
            emg_stats = _emg_stats(train_raw, native["train"])
            if normalization is not None:
                normalization[subject] = emg_stats
            for split in SPLITS:
                pool[split].extend(_standardize_steps(native[split], subject, "gait9", emg_stats, angle_stats))
    return pool


class CrossDatasetHopfFlow(CausalUnifiedHopfFlow):
    """Project each dataset to 32 features before shared causal GRU/Hopf dynamics."""

    def __init__(self, subjects: tuple[str, ...] = (), *, adapter_dropout: float = 0.25) -> None:
        super().__init__(in_channels=32)
        if not 0 <= adapter_dropout <= 1:
            raise ValueError(f"adapter_dropout={adapter_dropout}: expected probability in [0, 1]")
        self.adapter_dropout = adapter_dropout
        self.dataset_readins = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(channels, self.in_channels), nn.LayerNorm(self.in_channels))
            for name, channels in DATASET_CHANNELS.items()
        })
        self.raw_to_dir = nn.Parameter(torch.tensor([0.0, 1.0]))
        for subject in subjects:
            self.add_subject(subject)

    def forward(
        self, emg: Tensor, lengths: Tensor, subjects: list[str] | None = None, *,
        dataset: str | list[str] = "gait120", sample_u: bool = True,
    ) -> dict[str, Tensor]:
        """Route a homogeneous batch or mixed batch right-padded across channels."""
        if isinstance(dataset, str):
            projected = self.dataset_readins[dataset](emg)
        else:
            if len(dataset) != len(emg) or set(dataset).difference(self.dataset_readins):
                raise ValueError("Expected one known dataset ID per EMG row")
            projected = emg.new_empty((*emg.shape[:2], self.in_channels))
            for name in dict.fromkeys(dataset):
                rows = [i for i, value in enumerate(dataset) if value == name]
                channels = DATASET_CHANNELS[name]
                if emg.size(-1) < channels:
                    raise ValueError(f"{name}: mixed EMG batch needs at least {channels} channels")
                projected[rows] = self.dataset_readins[name](emg[rows, :, :channels])
        if subjects is not None and len(subjects) != len(emg):
            raise ValueError("Expected one subject ID per EMG row")
        if self.training and subjects and self.adapter_dropout:
            drop = torch.rand(len(subjects), device=emg.device) < self.adapter_dropout
            subjects = ["" if dropped else subject for subject, dropped in zip(subjects, drop.tolist())]
        return super().forward(projected, lengths, subjects, sample_u=sample_u)


def contact_event_phase_loss(z_ctrl: Tensor, contact: Tensor, mask: Tensor, raw_to_dir: Tensor) -> Tensor:
    """Align right-foot contact transitions using synchronized [batch, time] masks."""
    right = contact[..., 1] > 0.5
    valid_pair = mask[:, :-1] & mask[:, 1:]
    hs = ~right[:, :-1] & right[:, 1:] & valid_pair
    toe_off = right[:, :-1] & ~right[:, 1:] & valid_pair
    unit = F.normalize(z_ctrl[:, 1:], dim=-1, eps=1e-6)
    hs_error = 1 - unit[..., 0]
    to_error = 1 - (unit * F.normalize(raw_to_dir, dim=-1)).sum(dim=-1)
    counts = torch.stack((hs.sum(), toe_off.sum()))
    error = torch.stack((hs_error.masked_fill(~hs, 0).sum(), to_error.masked_fill(~toe_off, 0).sum()))
    return (error / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


class CrossDatasetStreamingFilter(SubjectStreamingFilter):
    """Apply the same dataset and subject read-ins in a causal 100 Hz, 5D UKF stream."""

    def __init__(
        self, model: CrossDatasetHopfFlow, q_diag: Tensor | None = None, r_var: float = 0.0, *,
        dataset: str = "gait120", subject: str | None = None,
    ) -> None:
        if q_diag is not None and (q_diag.shape != (5,) or not r_var > 0):
            raise ValueError("UKF expects five process variances and positive hip observation variance")
        super().__init__(model, q_diag, r_var, subject=subject)
        self.dataset_readin = model.dataset_readins[dataset]

    def _encode_frame(self, emg_t: Tensor) -> Tensor:
        return super()._encode_frame(self.dataset_readin(emg_t))


def heel_strike_circular_std_rad(subject_phases: dict[str, list[float]]) -> float | None:
    """Compute circular dispersion with equal weight per subject with observed events."""
    resultants = [np.exp(1j * np.asarray(phases)).mean() for phases in subject_phases.values() if phases]
    if not resultants:
        return None
    radius = np.clip(abs(np.mean(resultants)), np.finfo(float).tiny, 1.0)
    return float(np.sqrt(-2.0 * np.log(radius)))
