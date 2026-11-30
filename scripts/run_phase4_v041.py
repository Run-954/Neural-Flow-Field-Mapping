from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_phase1 import evaluate, make_batch, objectives
from src.cross_subject import (
    SUBJECTS,
    CanonicalFlowSubject,
    Field,
    PlanarFieldAligner,
    evaluate_field_alignment,
    fit_subject_alignment,
    make_canonical_field,
    scene_phase_anchors,
    subject_allscenes_groups,
)
from src.data import StepSample, prepare_splits

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from audit_panel_alignment import require_matplotlib_panel_alignment
from user_paper_style import COLORS, configure_paper_style

VARIANTS = ("3A", "3B")
MODES = ("affine", "dform")
PLOT_SCENES = ("LevelWalking", "StairAscent")
Trajectory = tuple[str, Tensor, Tensor]
Anchors = dict[tuple[str, int], Tensor]


def train_subject(
    variant: str, subject: str, args: argparse.Namespace, device: torch.device, model_path: Path,
) -> tuple[CanonicalFlowSubject, dict[str, list[StepSample]], dict, dict]:
    """Train on whole trials and reload the checkpoint selected by validation loss."""
    bank, stats = prepare_splits(subject_allscenes_groups(subject))
    train = make_batch(bank["train"], device)
    valid = make_batch(bank["valid"], device)
    torch.manual_seed(args.seed)
    model = CanonicalFlowSubject(variant).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score = float("inf")
    eval_every = 1 if args.smoke else 10

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        pos, vel, auto_pos, kl = objectives(model, train, sample_u=True)
        beta = args.kl_max * (1.0 - 0.99**epoch)
        (pos + args.vel_weight * vel + args.auto_weight * auto_pos + beta * kl).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % eval_every == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                pos, vel, auto_pos, kl = objectives(model, valid, sample_u=False)
                score = (pos + args.vel_weight * vel + args.auto_weight * auto_pos + args.kl_max * kl).item()
            print(f"{variant} {subject} epoch={epoch} val_obj={score:.6f}", flush=True)
            if score < best_score:
                best_score, best_epoch = score, epoch
                torch.save(model.state_dict(), model_path)

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval().requires_grad_(False)
    return model, bank, stats, {"best_epoch": best_epoch, "valid_objective": best_score}


def train_and_score_subject(
    variant: str, subject: str, args: argparse.Namespace, device: torch.device, model_path: Path,
) -> tuple[dict[str, list[StepSample]], dict, dict[str, dict[str, np.ndarray]], np.ndarray]:
    """Save the selected checkpoint and return the prepared steps and held-out scores."""
    model, bank, stats, selection = train_subject(variant, subject, args, device, model_path)
    test_metrics, test_steps = evaluate(model, bank["test"], stats)
    return bank, {**selection, "test": test_metrics}, test_steps, torch.get_rng_state().numpy()


@torch.no_grad()
def canonical_trajectories(
    model: CanonicalFlowSubject, bank: dict[str, list[StepSample]],
    test_steps: dict[str, dict[str, np.ndarray]],
) -> tuple[Field, dict[str, list[Trajectory]], Tensor]:
    """Use controlled states from frame two and fit 3A coordinates on Train only."""
    device = next(model.parameters()).device
    emg, lengths, _ = make_batch(bank["train"], device)
    train_states = model(emg, lengths, sample_u=False)["z_ctrl"]
    train_paths = [z[:len(sample.phase) - 1] for sample, z in zip(bank["train"], train_states)]
    test_paths = [torch.from_numpy(test_steps[sample.name]["z_ctrl"]).to(device) for sample in bank["test"]]
    to_canon, _, field = make_canonical_field(model, torch.cat(train_paths))
    trajectories = {
        split: [
            (sample.scene, to_canon(z), sample.phase[1:].to(device))
            for sample, z in zip(bank[split], paths)
        ]
        for split, paths in (("train", train_paths), ("test", test_paths))
    }
    return field, trajectories, torch.cat(test_paths)


def paired_anchors(src: Anchors, dst: Anchors) -> tuple[Tensor, Tensor]:
    """Pair only phase bins occupied by both subjects in the same split."""
    keys = sorted(src.keys() & dst.keys())
    return torch.stack([src[key] for key in keys]), torch.stack([dst[key] for key in keys])


def align_subjects(
    subjects: list[str], fields: dict[str, Field], points: dict[str, dict[str, Tensor]],
    anchors: dict[str, dict[str, Anchors]], steps: int,
) -> tuple[dict, dict[str, PlanarFieldAligner]]:
    """Fit every ordered pair on Train and score on Test in both directions."""
    results = {}
    reference_maps = {}
    for mode in MODES:
        similarity = np.eye(len(subjects))
        anchor_l2 = np.zeros_like(similarity)
        pairs = {}
        for (i, src), (j, dst) in product(enumerate(subjects), repeat=2):
            if i == j:
                continue
            aligner = fit_subject_alignment(
                fields[src], fields[dst], points[src]["train"], points[dst]["train"],
                *paired_anchors(anchors[src]["train"], anchors[dst]["train"]), mode=mode, steps=steps,
            )
            scores = evaluate_field_alignment(
                aligner, fields[src], fields[dst], points[src]["test"], points[dst]["test"],
                *paired_anchors(anchors[src]["test"], anchors[dst]["test"]),
            )
            similarity[i, j] = scores["dform_similarity"]
            anchor_l2[i, j] = scores["anchor_l2"]
            pairs[f"{src}->{dst}"] = scores
            if mode == "dform" and j == 0:
                reference_maps[src] = aligner

        def off_diagonal(matrix: np.ndarray) -> dict[str, float | None]:
            values = matrix[~np.eye(len(subjects), dtype=bool)]
            return {"mean": float(values.mean()), "std": float(values.std())} if values.size else {
                "mean": None, "std": None,
            }

        results[mode] = {
            "dform_similarity": similarity.tolist(), "anchor_l2": anchor_l2.tolist(),
            "off_diagonal": {
                "dform_similarity": off_diagonal(similarity), "anchor_l2": off_diagonal(anchor_l2),
            },
            "pairs": pairs,
        }
    return results, reference_maps


@torch.no_grad()
def archive_reference_fields(
    variant: str, subjects: list[str], fields: dict[str, Field],
    trajectories: dict[str, dict[str, list[Trajectory]]], reference_maps: dict[str, PlanarFieldAligner],
    archive: dict[str, np.ndarray],
) -> None:
    """Archive trajectories and push each drift onto one reference-space grid."""
    reference = subjects[0]
    ref_points = torch.cat([z for _, z, _ in trajectories[reference]["test"]])
    center = 0.5 * (ref_points.amax(dim=0) + ref_points.amin(dim=0))
    if variant == "3B":
        center = torch.zeros_like(center)
    radius = 1.1 * (ref_points - center).abs().amax()
    if variant == "3B":
        radius = radius.clamp_min(1.25)
    grid_axis = torch.linspace(-1, 1, 17, device=ref_points.device)
    y, x = torch.meshgrid(grid_axis, grid_axis, indexing="ij")
    grid = torch.stack((x, y), dim=-1) * radius + center
    archive[f"{variant}/reference_grid"] = grid.cpu().numpy()

    for subject in subjects:
        prefix = f"{variant}/{subject}"
        if subject == reference:
            velocity = fields[subject](grid)
        else:
            mapping = reference_maps[subject]
            source_grid = mapping.inverse(grid)
            _, velocity = torch.func.jvp(mapping, (source_grid,), (fields[subject](source_grid),))
        archive[f"{prefix}/reference_velocity"] = velocity.cpu().numpy()
        for split, paths in trajectories[subject].items():
            aligned = paths if subject == reference else [
                (scene, reference_maps[subject](z), phase) for scene, z, phase in paths
            ]
            for i, ((scene, z, phase), (_, aligned_z, _)) in enumerate(zip(paths, aligned)):
                path_key = f"{prefix}/{split}/{scene}/{i:03d}"
                archive[f"{path_key}/canonical"] = z.cpu().numpy()
                archive[f"{path_key}/phase"] = phase.cpu().numpy()
                archive[f"{path_key}/aligned"] = aligned_z.cpu().numpy()
            if split == "test":
                for space, steps in (("canonical", paths), ("aligned", aligned)):
                    anchors = scene_phase_anchors(steps)
                    for scene in PLOT_SCENES:
                        loop = torch.stack([z for (name, _), z in anchors.items() if name == scene])
                        archive[f"{prefix}/{space}_loops/{scene}"] = torch.cat((loop, loop[:1])).cpu().numpy()


def export_png(fig: Figure, path: Path, exclude_axes: tuple[Axes, ...] = ()) -> None:
    """Embed the rendered panel alignment report in the PNG."""
    alignment = require_matplotlib_panel_alignment(
        fig, require_panel_labels=True, strict=True, exclude_axes=exclude_axes,
    )
    fig.savefig(path, dpi=400, metadata={"PanelAlignment": json.dumps(alignment)})
    plt.close(fig)


def plot_figures(summary: dict, archive: dict[str, np.ndarray], outdir: Path) -> None:
    """Draw held-out similarities and phase-averaged trajectories at 400 dpi."""
    configure_paper_style()
    subjects = summary["config"]["subjects"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2))
    fig.subplots_adjust(left=0.08, right=0.86, bottom=0.07, top=0.92, wspace=0.30, hspace=0.32)
    for ax, (variant, mode), label in zip(axes.flat, product(VARIANTS, MODES), "abcd"):
        result = summary["alignment"][variant][mode]
        matrix = result["dform_similarity"]
        stats = result["off_diagonal"]["dform_similarity"]
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        title = f"{variant} {mode.upper() if mode == 'dform' else 'Affine'}"
        if len(subjects) > 1:
            title += f"  ({stats['mean']:.2f} ± {stats['std']:.2f})"
        ax.set_title(title)
        ax.set_xticks(range(len(subjects)), subjects)
        ax.set_yticks(range(len(subjects)), subjects)
        ax.set_xlabel("Target subject")
        ax.set_ylabel("Source subject")
        ax.text(0, 1.02, label, transform=ax.transAxes, fontweight="bold", va="bottom")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if value < 0.55 else "black")
    color_ax = fig.add_axes((0.90, 0.20, 0.018, 0.60))
    fig.colorbar(image, cax=color_ax, label="DFORM similarity")
    export_png(fig, outdir / "fig1_subject_similarity_matrices.png", exclude_axes=(color_ax,))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.08, top=0.86, wspace=0.24, hspace=0.34)
    colors = [COLORS[key] for key in ("primary", "secondary", "tertiary", "purple", "orange")]
    for ax, (variant, space), label in zip(axes.flat, product(VARIANTS, ("canonical", "aligned")), "abcd"):
        for i, subject in enumerate(subjects):
            for scene, linestyle in zip(PLOT_SCENES, ("-", "--")):
                loop = archive[f"{variant}/{subject}/{space}_loops/{scene}"]
                ax.plot(*loop.T, color=colors[i % len(colors)], linestyle=linestyle, linewidth=1.7)
        if space == "aligned":
            grid = archive[f"{variant}/reference_grid"]
            velocity = archive[f"{variant}/{subjects[0]}/reference_velocity"]
            ax.quiver(grid[..., 0], grid[..., 1], velocity[..., 0], velocity[..., 1],
                      color=COLORS["truth"], angles="xy", zorder=0)
        coordinates = "SVD+PCA" if variant == "3A" else "Hopf"
        title = f"{variant} {coordinates}" if space == "canonical" else f"{variant} DFORM → {subjects[0]}"
        ax.set(title=title, xlabel="Canonical state 1", ylabel="Canonical state 2")
        ax.text(0, 1.02, label, transform=ax.transAxes, fontweight="bold", va="bottom")

    for row in axes:
        bounds = np.concatenate([ax.dataLim.get_points() for ax in row])
        lower, upper = bounds.min(axis=0), bounds.max(axis=0)
        center, radius = (lower + upper) / 2, 0.55 * (upper - lower).max()
        for ax in row:
            ax.set(xlim=(center[0] - radius, center[0] + radius),
                   ylim=(center[1] - radius, center[1] + radius), aspect="equal")

    handles = [Line2D([], [], color=colors[i % len(colors)], label=subject) for i, subject in enumerate(subjects)]
    handles += [Line2D([], [], color="#333333", linestyle=style, label=scene)
                for scene, style in zip(PLOT_SCENES, ("-", "--"))]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 5), frameon=False)
    export_png(fig, outdir / "fig2_aligned_subject_fields.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and align independent 2D subject flows.")
    parser.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=list(SUBJECTS))
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--align-steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kl-max", type=float, default=0.05)
    parser.add_argument("--vel-weight", type=float, default=5.0)
    parser.add_argument("--auto-weight", type=float, default=0.2)
    parser.add_argument("--outdir", default="runs/v0.4.1_cross_subject_flow")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.subjects, args.epochs, args.align_steps = ["S001", "S002"], 2, 5
    device = torch.device("cpu" if args.smoke else args.device)
    torch.set_num_threads(1)

    outdir = Path(args.outdir)
    model_dir = outdir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_paths = {
        (variant, subject): model_dir / f"{variant}_{subject}.pt"
        for variant, subject in product(VARIANTS, args.subjects)
    }
    jobs = {}
    if args.workers > 1 and device.type == "cpu" and not args.smoke:
        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(model_paths)), initializer=torch.set_num_threads, initargs=(1,),
        ) as pool:
            jobs = {
                (variant, subject): pool.submit(train_and_score_subject, variant, subject, args, device, path)
                for (variant, subject), path in model_paths.items()
            }

    summary = {"config": {**vars(args), "device": str(device)}, "models": {}, "alignment": {}}
    archive = {}
    for variant in VARIANTS:
        fields, trajectories, points, anchors = {}, {}, {}, {}
        summary["models"][variant] = {}
        for subject in args.subjects:
            key = (variant, subject)
            model_path = model_paths[key]
            bank, result, test_steps, rng_state = (
                jobs[key].result() if jobs else train_and_score_subject(variant, subject, args, device, model_path)
            )
            model = CanonicalFlowSubject(variant).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
            model.eval().requires_grad_(False)
            # Continue from training's CPU RNG state so alignment keeps its seeded sampling.
            torch.set_rng_state(torch.from_numpy(rng_state))
            field, paths, test_latents = canonical_trajectories(model, bank, test_steps)
            fields[subject], trajectories[subject] = field, paths
            points[subject] = {split: torch.cat([z for _, z, _ in steps]) for split, steps in paths.items()}
            anchors[subject] = {split: scene_phase_anchors(steps) for split, steps in paths.items()}
            if variant == "3B":
                result["diffeo_roundtrip_err"] = model.diffeo_readout.roundtrip_error(test_latents).item()
            summary["models"][variant][subject] = result
        alignment, reference_maps = align_subjects(args.subjects, fields, points, anchors, args.align_steps)
        summary["alignment"][variant] = alignment
        archive_reference_fields(variant, args.subjects, fields, trajectories, reference_maps, archive)
        print(f"{variant} alignment complete", flush=True)

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(outdir / "aligned_fields.npz", **archive)
    plot_figures(summary, archive, outdir)


if __name__ == "__main__":
    main()
