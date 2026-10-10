"""Channel model tests: Rician power normalization and phase-noise smoke checks."""

import numpy as np
import pytest

from phylayer.channels import phase_noise, rician_taps


@pytest.mark.parametrize("k_db", [-3.0, 0.0, 3.0, 10.0])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_rician_scatter_power_is_exact(k_db, seed):
    """Scatter part (taps minus the LOS term on tap 0) has power exactly 1/(K+1)."""
    n_taps, decay = 5, 12.0
    k = 10.0 ** (k_db / 10.0)
    h = rician_taps(n_taps, k_db, decay, rng=np.random.default_rng(seed))
    scatter = h.copy()
    scatter[0] -= np.sqrt(k / (k + 1.0))
    assert np.sum(np.abs(scatter) ** 2) == pytest.approx(1.0 / (k + 1.0), rel=1e-10)


@pytest.mark.parametrize("k_db", [-3.0, 0.0, 3.0, 10.0])
def test_rician_total_power_is_unity_on_average(k_db):
    """Total channel power E[sum|h|^2] = 1 (LOS + scatter), averaged over seeds."""
    powers = [
        np.sum(np.abs(rician_taps(5, k_db, 12.0, rng=np.random.default_rng(s))) ** 2)
        for s in range(2000)
    ]
    assert np.mean(powers) == pytest.approx(1.0, rel=0.03)


def test_phase_noise_smoke():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)) / np.sqrt(2)
    y = phase_noise(x, level_db=-30.0, rng=np.random.default_rng(1))
    assert y.shape == x.shape
    assert np.iscomplexobj(y)
    # pure phase rotation: per-sample magnitude (and hence total power) is preserved
    np.testing.assert_allclose(np.abs(y), np.abs(x), rtol=1e-12)
    np.testing.assert_allclose(np.mean(np.abs(y) ** 2), np.mean(np.abs(x) ** 2), rtol=1e-12)


def test_phase_noise_variance_scales_with_level():
    """Wiener phase: after n steps, phase variance ~ n * 10^(level_db/10).

    Levels are chosen so the accumulated std stays well below pi, otherwise
    np.angle wraps the phase and the variance is no longer measurable.
    """
    n = 200
    x = np.ones(n, dtype=complex)
    for level_db in (-40.0, -30.0):
        ph = np.array([np.angle(phase_noise(x, level_db, np.random.default_rng(s))[-1])
                       for s in range(800)])
        expected = n * 10.0 ** (level_db / 10.0)
        assert np.var(ph) == pytest.approx(expected, rel=0.2)


def test_phase_noise_tiny_level_is_near_identity():
    x = np.exp(1j * np.linspace(0, 3, 128))
    y = phase_noise(x, level_db=-200.0, rng=np.random.default_rng(0))
    np.testing.assert_allclose(y, x, atol=1e-9)
