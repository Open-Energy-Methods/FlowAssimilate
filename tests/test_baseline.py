import numpy as np
import pytest
from flowassimilate.spectral import modes, features
from flowassimilate.gaussian import condition, predict
from flowassimilate.benchmark import run


def test_periodicity_and_divergence():
    p = np.random.default_rng(42).random((12, 2))
    k = modes(3)
    b, d = features(p, k)
    np.testing.assert_allclose(b, features(p + [1, -2], k)[0], atol=1e-13)
    np.testing.assert_allclose(d, 0, atol=1e-13)
    eps = 1e-6
    dx = (features(p + [eps, 0], k)[0] - features(p - [eps, 0], k)[0]) / (2 * eps)
    dy = (features(p + [0, eps], k)[0] - features(p - [0, eps], k)[0]) / (2 * eps)
    np.testing.assert_allclose(dx[:, 0] + dy[:, 1], d, atol=1e-8)


def test_matched_marginal_covariance():
    p = np.random.default_rng(2).random((10, 2))
    b, _ = features(p, modes(2))
    i, d = features(p, modes(2), constrained=False)
    for c in range(2):
        np.testing.assert_allclose(b[:, c] @ b[:, c].T, i[:, c] @ i[:, c].T)
    np.testing.assert_allclose(i[:, 0] @ i[:, 1].T, 0)
    assert np.linalg.norm(d) > 0


def test_posterior_against_observation_space():
    rng = np.random.default_rng(23)
    h, g, y = rng.normal(size=(8, 13)), rng.normal(size=(5, 13)), rng.normal(size=8)
    sigma = 0.2
    m, l = condition(h, y, sigma)
    mu, var = predict(g, m, l)
    c = h @ h.T + sigma**2 * np.eye(len(y))
    cross = g @ h.T
    np.testing.assert_allclose(mu, cross @ np.linalg.solve(c, y), atol=1e-11)
    np.testing.assert_allclose(var, np.diag(g @ g.T - cross @ np.linalg.solve(c, cross.T)), atol=1e-11)


def test_no_observations_and_noise_validation():
    m, l = condition(np.zeros((0, 3)), np.zeros(0), 0.1)
    np.testing.assert_allclose(m, 0)
    np.testing.assert_allclose(l, np.eye(3))
    with pytest.raises(ValueError):
        condition(np.eye(3), np.zeros(3), 0)


def test_smoke_reproducibility():
    a = run(trials=2, budgets=(4,))
    assert a == run(trials=2, budgets=(4,))
    assert len(a["trials"]) == 12
    for row in a["trials"]:
        assert 0 <= row["coverage90"] <= 1
        assert np.isfinite(row["nlpd"])
        if row["model"] == "constrained":
            assert row["divergence_rms"] < 1e-12
