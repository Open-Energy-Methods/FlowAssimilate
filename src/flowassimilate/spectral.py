"""Finite-rank periodic Gaussian priors on the dimensionless unit torus."""
import numpy as np


def modes(kmax: int, kmin: int = 1) -> np.ndarray:
    """One representative of each +/- wavevector pair; square spectral cutoff."""
    if not 1 <= kmin <= kmax:
        raise ValueError("Require 1 <= kmin <= kmax")
    return np.array([(i, j) for i in range(kmax + 1)
                     for j in range(-kmax, kmax + 1)
                     if (i > 0 or j > 0) and max(i, abs(j)) >= kmin],
                    dtype=float)


def features(points, wavevectors, *, constrained=True, amplitude=1.0):
    """Return velocity features (N, 2, M) and divergence features (N, M).

    Standard normal coefficients; transverse polarization and velocity mode
    amplitude |k|^-1.5. Independent baseline retains each component's exact
    marginal covariance but uses separate coefficients. Zero mean mode omitted.
    """
    p = np.asarray(points, dtype=float)
    k = np.asarray(wavevectors, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("points must be finite (N, 2)")
    if k.ndim != 2 or k.shape[1] != 2 or not np.isfinite(k).all():
        raise ValueError("wavevectors must be finite (K, 2)")
    norm = np.linalg.norm(k, axis=1)
    if np.any(norm == 0) or not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("nonzero modes and positive finite amplitude required")
    phase = 2 * np.pi * p @ k.T
    f = np.concatenate((np.cos(phase), np.sin(phase)), axis=1)
    d = np.concatenate((-np.sin(phase), np.cos(phase)), axis=1)
    pol = np.column_stack((k[:, 1], -k[:, 0])) / norm[:, None]
    weights = amplitude * norm**(-1.5)
    b = f[:, None, :] * np.tile((pol * weights[:, None]).T, (1, 2))[None, :, :]
    dx = d * np.tile(2 * np.pi * k[:, 0] * pol[:, 0] * weights, 2)
    dy = d * np.tile(2 * np.pi * k[:, 1] * pol[:, 1] * weights, 2)
    if constrained:
        return b, dx + dy
    z = np.zeros_like(b[:, 0, :])
    independent = np.stack((np.concatenate((b[:, 0, :], z), axis=1),
                            np.concatenate((z, b[:, 1, :]), axis=1)), axis=1)
    return independent, np.concatenate((dx, dy), axis=1)
