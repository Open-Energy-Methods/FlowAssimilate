"""Sparse-data training and frozen-prior test of spectral discrepancy.

All quantities dimensionless; stationary manufactured fields, not DNS.
"""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
from .spectral import features, modes

LEVELS = {50: .6744897501960817, 80: 1.2815515655446004,
          90: 1.6448536269514722, 95: 1.959963984540054}
MODELS = ("truncated", "independent", "white_residual", "spectral_learned", "oracle")
SCENARIOS = ("in_distribution", "low_noise", "high_noise", "no_discrepancy",
             "strong_discrepancy", "shifted_band")


def geometry():
    x = np.arange(24) / 24
    points = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    result = {}
    for name, k, constrained in (("low", modes(3), True),
                                ("independent", modes(3), False),
                                ("high", modes(5, 4), True),
                                ("shifted", modes(7, 6), True)):
        b, d = features(points, k, constrained=constrained)
        result[name] = (b.reshape(2*len(points), -1), d)
    # Equal expected high-band velocity energy, different spectral support.
    b, d = result["shifted"]
    scale = np.linalg.norm(result["high"][0]) / np.linalg.norm(b)
    result["shifted"] = (b*scale, d*scale)
    return points, result


def scalar_indices(sites):
    return (2*np.asarray(sites)[:, None] + np.arange(2)).ravel()


def nll(y, cov):
    l = np.linalg.cholesky(cov)
    z = np.linalg.solve(l, y)
    return float(np.log(np.diag(l)).sum() + .5*z @ z)


def fit_scale(training, grid, *, white=False):
    """Marginal likelihood on sparse TRAINING observations only.

    training contains (y, low covariance, high covariance, noise variance).
    grid is standard deviation, not variance; zero is allowed.
    """
    grid = np.asarray(grid, float)
    if grid.ndim != 1 or len(grid) < 2 or np.any(grid < 0) or not np.isfinite(grid).all():
        raise ValueError("invalid amplitude grid")
    losses = np.zeros(len(grid))
    for y, kl, kh, noise2 in training:
        eye = np.eye(len(y))
        delta = eye if white else kh
        for i, amplitude in enumerate(grid):
            losses[i] += nll(y, kl + amplitude**2*delta + noise2*eye)
    return float(grid[np.argmin(losses)]), losses


def posterior(b, d, obs, test, y, noise_std, white_std=0.):
    """Observation-space posterior, including latent white residual if requested.

    White residual is independent between scalar grid components. It is not a
    differentiable field; no full-field divergence score exists for that model.
    Observation noise is separate and never added to latent test variance.
    """
    if noise_std <= 0 or white_std < 0 or np.intersect1d(obs, test).size:
        raise ValueError("positive noise, nonnegative residual, disjoint indices required")
    h, g = b[obs], b[test]
    l = np.linalg.cholesky(h @ h.T + (noise_std**2 + white_std**2)*np.eye(len(obs)))
    z = np.linalg.solve(l, y)
    coef = h.T @ np.linalg.solve(l.T, z)
    w = np.linalg.solve(l, h @ g.T)
    var = np.sum(g*g, 1) + white_std**2 - np.sum(w*w, 0)
    if np.min(var) < -1e-9:
        raise ArithmeticError("negative posterior variance")
    return g @ coef, np.maximum(var, 1e-14), d @ coef, coef


def metrics(truth, mean, var, div):
    e = truth-mean
    z = e/np.sqrt(var)
    m = dict(rmse=float(np.sqrt(np.mean(e*e))),
             nlpd=float(np.mean(.5*(np.log(2*np.pi*var)+z*z))),
             width90=float(2*LEVELS[90]*np.mean(np.sqrt(var))),
             divergence_rms=None if div is None else float(np.sqrt(np.mean(div*div))))
    m.update({f"coverage{p}": float(np.mean(abs(z) <= q)) for p,q in LEVELS.items()})
    return m


def training_data(rng, low, high, nfields):
    records = []
    for _ in range(nfields):
        truth = low @ rng.standard_normal(low.shape[1]) + high @ rng.standard_normal(high.shape[1])
        obs = scalar_indices(rng.choice(len(truth)//2, 32, replace=False))
        h, g = low[obs], high[obs]
        y = truth[obs] + .15*rng.standard_normal(len(obs))
        records.append((y, h @ h.T, g @ g.T, .15**2))
    return records


def combine(low, high, scale):
    return np.column_stack((low[0], scale*high[0])), np.column_stack((low[1], scale*high[1]))


def run(ntrain=64, trials=100, seed=20261212, budgets=(4, 12, 32)):
    if ntrain < 1 or trials < 1 or any(n < 1 or n >= 576 for n in budgets):
        raise ValueError("invalid sample sizes")
    points, geo = geometry()
    low, high, shifted = geo["low"], geo["high"], geo["shifted"]
    # Independent deterministic streams; never fit on test fields.
    seeds = np.random.SeedSequence(seed).spawn(3)
    trng, rng, brng = [np.random.default_rng(s) for s in seeds]
    training = training_data(trng, low[0], high[0], ntrain)
    grid = np.linspace(0, 2.5, 101)
    white_grid = np.linspace(0, 1.5, 101)
    amplitude, loss = fit_scale(training, grid)
    white, wloss = fit_scale(training, white_grid, white=True)
    learned = combine(low, high, amplitude)
    scenarios = {"in_distribution": (high, 1., .15), "low_noise": (high, 1., .05),
                 "high_noise": (high, 1., .30), "no_discrepancy": (high, 0., .15),
                 "strong_discrepancy": (high, 2., .15), "shifted_band": (shifted, 1., .15)}
    records, examples = [], {}
    for i in range(trials):
        a = rng.standard_normal(low[0].shape[1])
        h = rng.standard_normal(high[0].shape[1])
        s = rng.standard_normal(shifted[0].shape[1])
        noise = rng.standard_normal(2*len(points))
        order = rng.permutation(len(points))
        for scenario, (band, amp, sigma) in scenarios.items():
            truth = low[0] @ a + amp*(band[0] @ (s if scenario=="shifted_band" else h))
            oracle = combine(low, band, amp)
            for budget in budgets:
                obs, test = scalar_indices(order[:budget]), scalar_indices(order[budget:])
                y = truth[obs] + sigma*noise[obs]
                for name, basis, residual in (("truncated", low, 0.),
                                               ("independent", geo["independent"], 0.),
                                               ("white_residual", low, white),
                                               ("spectral_learned", learned, 0.),
                                               ("oracle", oracle, 0.)):
                    m, v, d, coef = posterior(*basis, obs, test, y, sigma, residual)
                    records.append(dict(trial=i, scenario=scenario, budget=budget, model=name,
                                        **metrics(truth[test], m, v, None if residual else d[order[budget:]])))
                    if i==0 and budget==max(budgets) and scenario in ("in_distribution","shifted_band"):
                        ex = examples.setdefault(scenario, dict(truth=truth.tolist(), sites=order[:budget].tolist()))
                        ex[name] = dict(mean=(basis[0] @ coef).tolist(), test=test.tolist(),
                                        std=np.sqrt(v).tolist())
    summary, paired = [], []
    idx = brng.integers(0, trials, (2000, trials))
    keys = ("rmse", "nlpd", "width90", "coverage50", "coverage80", "coverage90",
            "coverage95", "divergence_rms")
    for scenario in SCENARIOS:
        for budget in budgets:
            groups = {name:[r for r in records if r["scenario"]==scenario and
                           r["budget"]==budget and r["model"]==name] for name in MODELS}
            for name, rows in groups.items():
                entry = dict(scenario=scenario, budget=budget, model=name)
                for key in keys:
                    if rows[0][key] is None:
                        entry[key] = None
                        continue
                    v = np.array([r[key] for r in rows])
                    entry[key] = float(v.mean())
                    entry[key+"_ci95"] = np.quantile(v[idx].mean(1), [.025,.975]).tolist()
                summary.append(entry)
            for other in ("truncated","independent","white_residual"):
                for key in ("rmse","nlpd","coverage90","width90"):
                    delta = np.array([a[key]-b[key] for a,b in
                                     zip(groups["spectral_learned"], groups[other])])
                    paired.append(dict(scenario=scenario,budget=budget,reference=other,metric=key,
                                       difference=float(delta.mean()),
                                       ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist()))
    return dict(config=dict(ntrain=ntrain,trials=trials,seed=seed,budgets=list(budgets),
                            train_noise=.15,train_sensors=32,grid=24,
                            python=platform.python_version(),numpy=np.__version__),
                fit=dict(spectral_std=amplitude,white_std=white,grid=grid.tolist(),
                         nll=(loss-loss.min()).tolist(),white_grid=white_grid.tolist(),
                         white_nll=(wloss-wloss.min()).tolist()),
                summary=summary,paired=paired,examples=examples,records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=int, default=64)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--output", type=Path, default=Path("results/discrepancy.json"))
    a = p.parse_args()
    result = run(a.train,a.trials,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,allow_nan=False)+"\n",encoding="utf-8")
    print("FIT", json.dumps({k:result["fit"][k] for k in ("spectral_std","white_std")}))
    for row in result["summary"]:
        if row["budget"]==32:
            print("RESULT", json.dumps({k:row[k] for k in ("scenario","model","rmse","coverage90","width90","nlpd","divergence_rms")}))
    for row in result["paired"]:
        if row["budget"]==32 and row["reference"]=="truncated" and row["metric"] in ("rmse","nlpd"):
            print("PAIRED",json.dumps(row))


if __name__=="__main__":
    main()
