import numpy as np
import pytest
import torch

from src.causal_flow import CausalUnifiedHopfFlow
from src.hip_vs_ukf import (
    STRESS_MODES, DirectHipGRU, DirectHipMLP, DropoutAwareStreamingUKF,
    corrupt_hip_obs, load_frozen_models,
)
from src.online_capstone import SOURCE_POOL_16, SubjectStreamingFilter


@torch.no_grad()
def test_direct_hip_models_are_strictly_causal():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        hip = torch.randn(2, 12)
        changed = hip.clone()
        changed[:, 6:] += 20
        for estimator in (DirectHipMLP(), DirectHipGRU()):
            prediction = estimator(hip)
            assert prediction.shape == hip.shape
            torch.testing.assert_close(prediction[:, :6], estimator(changed)[:, :6])
            torch.testing.assert_close(prediction[:, :6], estimator(hip[:, :6]))
            assert not torch.allclose(prediction[:, 6:], estimator(changed)[:, 6:])


@torch.no_grad()
def test_dropout_aware_ukf_propagates_covariance_and_relocks():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        model = CausalUnifiedHopfFlow().eval()
        q_diag = torch.tensor([0.002, 0.003, 0.01, 0.01, 0.01])
        observed = DropoutAwareStreamingUKF(model, q_diag, 0.04)
        unobserved = DropoutAwareStreamingUKF(model, q_diag, 0.04)
        reference = SubjectStreamingFilter(model, q_diag, 0.04)
        emg = torch.randn(34, 12)
        for stream in (observed, unobserved, reference):
            stream.reset(emg[0])
        hip = torch.tensor(0.4)
        for stream in (observed, unobserved, reference):
            stream.step(emg[1], hip)
        torch.testing.assert_close(observed.state, reference.state)
        torch.testing.assert_close(observed.covariance, reference.covariance)

        for frame in emg[2:-1]:
            previous_state = observed.state.clone()
            previous_cov = observed.covariance.clone()
            observed.step(frame, None)
            unobserved.step(frame, None)
            torch.testing.assert_close(observed.state[2:], observed.decay * previous_state[2:])
            # Cholesky jitter is added in sigma-point space, after spread scaling.
            slow_cov = previous_cov[2:, 2:] + observed.jitter[2:, 2:] / observed.spread
            torch.testing.assert_close(
                observed.covariance[2:, 2:],
                observed.decay**2 * slow_cov + observed.process_cov[2:, 2:],
            )
            assert not torch.equal(observed.covariance, previous_cov)
            assert torch.linalg.eigvalsh(observed.covariance).min() > 0

        prior_hip = unobserved.step(emg[-1], None)["angle_std"][0]
        returning_hip = prior_hip + 0.5
        posterior_hip = observed.step(emg[-1], returning_hip)["angle_std"][0]
        assert abs(posterior_hip - returning_hip) < abs(prior_hip - returning_hip)
        assert observed.covariance.trace() < unobserved.covariance.trace()


def test_corrupt_hip_obs_modes_and_reproducibility():
    hip = np.arange(101, dtype=np.float32)
    expected_dropout = np.ones(len(hip), dtype=bool)
    expected_dropout[35:65] = False
    for mode in STRESS_MODES:
        corrupted, mask = corrupt_hip_obs(hip, mode, 72)
        assert mask.dtype == np.bool_
        assert not np.shares_memory(corrupted, hip)
        repeated, repeated_mask = corrupt_hip_obs(hip, mode, 72)
        np.testing.assert_array_equal(repeated, corrupted)
        np.testing.assert_array_equal(repeated_mask, mask)
        if mode == "dropout_300ms":
            np.testing.assert_array_equal(mask, expected_dropout)
            np.testing.assert_array_equal(corrupted[~mask], hip[34])
            np.testing.assert_array_equal(corrupted[mask], hip[mask])
        else:
            assert mask.all()
    clean, _ = corrupt_hip_obs(hip, "clean", 72)
    noisy, _ = corrupt_hip_obs(hip, "noise_5deg", 72)
    other_noise, _ = corrupt_hip_obs(hip, "noise_5deg", 73)
    biased, _ = corrupt_hip_obs(hip, "offset_10deg", 72)
    np.testing.assert_array_equal(clean, np.arange(101))
    np.testing.assert_allclose(noisy - hip, np.random.default_rng(72).normal(0, 5, len(hip)))
    assert not np.array_equal(noisy, other_noise)
    np.testing.assert_array_equal(biased, hip + 10)
    with pytest.raises(ValueError, match="Unknown hip stress mode"):
        corrupt_hip_obs(hip, "unknown", 72)


@torch.no_grad()
def test_v060_and_v070_checkpoints_load_cleanly():
    s001, n16 = load_frozen_models()
    assert not s001.adapters
    assert tuple(n16.adapters) == SOURCE_POOL_16
    for model in (s001, n16):
        assert not model.training
        assert not any(param.requires_grad for param in model.parameters())
        assert model.encoder.hidden_size == 128
        prediction = model(torch.zeros(1, 5, 12), torch.tensor([5]), sample_u=False)["pred_ctrl"]
        assert prediction.shape == (1, 4, 2)
        assert torch.isfinite(prediction).all()
