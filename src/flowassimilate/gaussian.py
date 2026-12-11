"""Exact conditioning for a standard-normal latent linear model."""
import numpy as np


def condition(design, observations, noise_std):
    """Posterior coefficient mean and lower Cholesky factor of precision."""
    h = np.asarray(design, dtype=float)
    y = np.asarray(observations, dtype=float)
    sigma = float(noise_std)
    if (h.ndim != 2 or y.shape != (h.shape[0],) or
            not np.isfinite(h).all() or not np.isfinite(y).all() or
            not np.isfinite(sigma) or sigma <= 0):
        raise ValueError("finite compatible design/data and positive noise required")
    a = h / sigma
    l = np.linalg.cholesky(np.eye(h.shape[1]) + a.T @ a)
    mean = np.linalg.solve(l.T, np.linalg.solve(l, a.T @ (y / sigma)))
    return mean, l


def predict(design, mean, precision_cholesky):
    """Latent marginal means and variances, excluding observation noise."""
    h = np.asarray(design, dtype=float)
    flat = h.reshape(-1, h.shape[-1])
    whitened = np.linalg.solve(precision_cholesky, flat.T)
    var = np.sum(whitened**2, axis=0)
    return (flat @ mean).reshape(h.shape[:-1]), var.reshape(h.shape[:-1])
