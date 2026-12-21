"""Prospective observation stress generators; no truth-dependent site selection."""
import numpy as np


def sensor_sites(n, budget, family, seed):
    if not isinstance(n, int) or not isinstance(budget, int) or n < 2 or not 1 <= budget <= n*n:
        raise ValueError("invalid grid or budget")
    rng = np.random.default_rng(seed)
    xy = np.indices((n,n)).reshape(2,-1).T
    center = rng.integers(n,size=2)
    delta = abs(xy-center)
    dist = np.sum(np.minimum(delta,n-delta)**2,axis=1)
    order = rng.permutation(n*n)
    if family == "random":
        return order[:budget]
    if family == "clustered":
        return order[np.argsort(dist[order],kind="stable")][:budget]
    if family == "blind_region":
        return order[np.argsort(-dist[order],kind="stable")][:budget]
    if family == "uniform":
        chosen = [int(order[0])]
        nearest = np.full(n*n,np.inf)
        while len(chosen)<budget:
            d = abs(xy-xy[chosen[-1]])
            nearest = np.minimum(nearest,np.sum(np.minimum(d,n-d)**2,axis=1))
            nearest[chosen] = -1
            chosen.append(int(order[np.argmax(nearest[order])]))
        return np.array(chosen)
    raise ValueError("unknown geometry")


def standardized_noise(frames, budget, family, seed, rho=.5):
    """Unit marginal variance in expectation, not per-realization normalization."""
    if frames < 1 or budget < 1 or not 0 <= rho < 1:
        raise ValueError("invalid noise configuration")
    rng = np.random.default_rng(seed)
    shape = (frames,2*budget)
    if family == "gaussian":
        return rng.standard_normal(shape)
    if family == "student_t":
        return rng.standard_t(4,size=shape)/np.sqrt(2)
    if family == "correlated":
        return np.sqrt(1-rho)*rng.standard_normal(shape)+np.sqrt(rho)*rng.standard_normal((frames,1))
    raise ValueError("unknown noise family")
