import itertools

import torch

from src.cross_subject import (
    CanonicalFlowSubject,
    evaluate_field_alignment,
    fit_subject_alignment,
    make_canonical_field,
    scene_phase_anchors,
    subject_allscenes_groups,
)
from src.data import SCENES


def test_3a_canonical_isometry_and_decode() -> None:
    torch.manual_seed(0)
    model = CanonicalFlowSubject("3A")
    z = torch.randn(100, 2) + torch.tensor([1.0, -0.5])
    to_canon, from_canon, _ = make_canonical_field(model, z)
    decoded = model.decode(z)
    zc = to_canon(z)
    assert (model.decode(from_canon(zc)) - decoded).abs().max() < 1e-5
    assert (torch.pdist(zc) - torch.pdist(decoded)).abs().max() < 1e-5
    scatter = zc.T @ zc
    assert scatter[0, 0] >= scatter[1, 1]
    assert scatter[0, 1].abs() < 1e-5


def test_3b_hopf_and_nonlinear_readout_roundtrip() -> None:
    torch.manual_seed(0)
    model = CanonicalFlowSubject("3B")
    z = torch.randn(100, 2)
    with torch.no_grad():
        model.diffeo_readout.ode_net[-1].weight.normal_(std=0.1)
        model.diffeo_readout.A.copy_(torch.tensor([[0.8, 0.2], [-0.1, 1.1]]))
        model.diffeo_readout.b.fill_(0.2)
        assert model.diffeo_readout.roundtrip_error(z) < 1e-4
        torch.testing.assert_close(model.decode(z), model.diffeo_readout(z))
        unit = z / z.norm(dim=-1, keepdim=True)
        assert (model.autonomous_drift(unit) * unit).sum(dim=-1).abs().max() < 1e-5


def test_dform_alignment_of_deformed_hopf_fields() -> None:
    torch.manual_seed(0)
    rotation = torch.tensor([[0.8, -0.6], [0.6, 0.8]])

    def hopf(z):
        tangent = torch.stack((-z[..., 1], z[..., 0]), dim=-1)
        return tangent + (1 - z.square().sum(dim=-1, keepdim=True)) * z

    def warp(z):
        x, y = (z @ rotation.T).unbind(dim=-1)
        return torch.stack((x, y + 0.35 * x.square()), dim=-1)

    def warped_hopf(w):
        x, y = w.unbind(dim=-1)
        z = torch.stack((x, y - 0.35 * x.square()), dim=-1) @ rotation
        _, pushed = torch.func.jvp(warp, (z,), (hopf(z),))
        return pushed / 1.3

    train = 1.3 * (2 * torch.rand(96, 2) - 1)
    test = 1.3 * (2 * torch.rand(96, 2) - 1)
    aligner = fit_subject_alignment(
        hopf, warped_hopf, train, warp(train), train[:32], warp(train[:32]),
        mode="dform", steps=150,
    )
    scores = evaluate_field_alignment(
        aligner, hopf, warped_hopf, test, warp(test), test[:32], warp(test[:32])
    )
    assert scores["dform_similarity"] > 0.95
    assert scores["roundtrip_err"] < 1e-3


def test_subject_trial_splits() -> None:
    groups = subject_allscenes_groups("S014")
    assert set(groups) == {"train", "valid", "test"}
    for a, b in itertools.combinations(groups.values(), 2):
        assert set(a).isdisjoint(b)
    for split, trials in (("train", (1, 2, 3)), ("valid", (4,)), ("test", (5,))):
        assert set(groups[split]) == {
            f"S014/{scene}/Trial{i:02d}" for scene in SCENES for i in trials
        }


def test_scene_phase_anchors_match_by_key_and_skip_empty_bins() -> None:
    z = torch.tensor([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]])
    phase = torch.tensor([0.0, 0.24, 0.5])
    anchors = scene_phase_anchors([
        ("StairAscent", z, phase), ("LevelWalking", z[:1], phase[1:2]),
        ("StairAscent", z[2:], phase[:1]),
    ], n_bins=4)
    assert list(anchors) == [("LevelWalking", 0), ("StairAscent", 0), ("StairAscent", 2)]
    torch.testing.assert_close(anchors["StairAscent", 0], z.mean(dim=0))
