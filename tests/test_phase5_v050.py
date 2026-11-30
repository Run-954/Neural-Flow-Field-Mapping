import numpy as np
import pytest
import torch

from src.unified_data import prepare_subject_splits
from src.unified_model import (
    UKF_QU_GRID, AffineCalibrator, GammaBRAIDBranch, UnifiedHopfFlow, gamma_nll,
    run_augmented_ukf, select_ukf_qu,
)


@pytest.fixture(scope="module", params=("S001", "S014"))
def level_trial(request: pytest.FixtureRequest) -> tuple:
    groups = {"train": [f"{request.param}/LevelWalking/Trial01"]}
    bank, stats = prepare_subject_splits(groups, frontend="rect_only_5ms")
    return bank["train"], stats


def test_native_frames_and_contact(level_trial: tuple) -> None:
    samples, _ = level_trial
    for sample in samples:
        n_frames = len(sample.angle_deg)
        assert sample.emg.shape == sample.emg_rect.shape == (n_frames + 1, 12)
        assert sample.angle_std.shape == sample.contact.shape == (n_frames, 2)
        assert sample.phase.shape == (n_frames + 1,)
        assert torch.isfinite(sample.emg_rect).all()
        assert (sample.emg_rect >= 0).all()
        assert set(sample.contact.unique().tolist()) <= {0.0, 1.0}


def test_hopf_readout_and_identity() -> None:
    model = UnifiedHopfFlow()
    assert not hasattr(model, "shape_net")
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.2, 0.0]])
    drift = model.autonomous_drift(z)
    radial = (z * drift).sum(-1)
    torch.testing.assert_close(radial[:2], torch.zeros(2))
    assert radial[2] > 0 and radial[3] < 0
    with torch.no_grad():
        model.diffeo_readout.ode_net[-1].weight.fill_(0.02)
    assert model.diffeo_readout.roundtrip_error(z) < 1e-4
    calibrator = AffineCalibrator()
    torch.testing.assert_close(calibrator(z), z, rtol=0, atol=0)
    assert calibrator.identity_penalty().item() == 0


def test_only_target_adapter_and_calibrator_change() -> None:
    torch.manual_seed(17)
    model = UnifiedHopfFlow(("S001",))
    model.add_subject("S014")
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    active = model.freeze_for_subject_calibration("S014")
    optimizer = torch.optim.Adam(active, lr=0.01)
    emg = torch.randn(2, 26, 12)
    output = model(emg, torch.tensor([26, 23]), ["S001", "S014"], sample_u=False)
    (output["pred_ctrl"] - 1).square().mean().backward()
    optimizer.step()
    changed = set()
    for name, parameter in model.named_parameters():
        is_target = name.startswith(("adapters.S014.", "calibrators.S014."))
        assert parameter.requires_grad == is_target
        if not torch.equal(parameter, before[name]):
            assert is_target, name
            changed.add(name.split(".")[0])
    assert changed == {"adapters", "calibrators"}


def test_subject_conditioned_ukf(level_trial: tuple) -> None:
    torch.manual_seed(21)
    samples, stats = level_trial
    sample = samples[0]
    model = UnifiedHopfFlow((sample.subject,)).eval()
    with torch.no_grad():
        model.calibrators[sample.subject].bias[0] = 0.3
    device = torch.device("cpu")
    r_var = (2 / float(stats["angle_sd"][0])) ** 2
    q_u, q_diag = select_ukf_qu(model, [sample], stats, r_var, device, use_subjects=True)
    assert q_u in UKF_QU_GRID
    assert q_diag.shape == (5,) and torch.isfinite(q_diag).all()
    with torch.no_grad():
        output = model(sample.emg[None], torch.tensor([len(sample.emg)]), [sample.subject], sample_u=False)
    args = (model, output["z0"][0], output["u_mean"][0], sample.angle_std[:, 0], q_diag, r_var)
    z, u = run_augmented_ukf(*args, subject=sample.subject)
    z_uncalibrated, _ = run_augmented_ukf(*args)
    assert z.shape == (len(sample.angle_deg), 2)
    assert u.shape == (len(sample.angle_deg), 3)
    assert torch.isfinite(z).all() and torch.isfinite(u).all()
    assert not torch.allclose(z, z_uncalibrated)


def test_gamma_braid_forecasts() -> None:
    torch.manual_seed(23)
    model = GammaBRAIDBranch()
    emg = torch.rand(2, 32, 12)
    x1_prev, x1 = model.rollout_stage1(emg)
    x2 = model.rollout_stage2(emg, x1_prev, x1)
    for h in (2, 10):
        state1, state2 = x1[h][:, :-h], x2[h][:, :-h]
        assert state1.shape == (2, 32 - h, 3)
        assert state2.shape == (2, 32 - h, 6)
        for residual in (None, state2):
            drive, mean = model.predict_emg(state1, residual)
            assert mean.shape == emg[:, h:].shape
            assert torch.isfinite(mean).all() and (mean > 0).all()
            assert torch.isfinite(gamma_nll(emg[:, h:], drive, model.raw_shape)).all()
    # Later inputs cannot change forecasts computed from an identical causal prefix.
    altered = emg.clone()
    altered[:, 15:] += np.float32(4)
    previous, future = model.rollout_stage1(altered)
    residual = model.rollout_stage2(altered, previous, future)
    torch.testing.assert_close(future[10][:, :15], x1[10][:, :15])
    torch.testing.assert_close(residual[10][:, :15], x2[10][:, :15])
