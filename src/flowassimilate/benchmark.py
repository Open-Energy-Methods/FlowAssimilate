"""Paired, reproducible manufactured-field experiment (not turbulence DNS)."""
import argparse
import json
from pathlib import Path
import numpy as np
from .spectral import modes, features
from .gaussian import condition, predict


def scores(truth, mean, var, div):
    error = truth - mean
    var = np.maximum(var, np.finfo(float).tiny)
    half = 1.6448536269514722 * np.sqrt(var)
    return dict(rmse=float(np.sqrt(np.mean(error**2))),
                coverage90=float(np.mean(np.abs(error) <= half)),
                width90=float(np.mean(2 * half)),
                nlpd=float(np.mean(0.5 * (np.log(2 * np.pi * var) + error**2 / var))),
                divergence_rms=float(np.sqrt(np.mean(div**2))))


def run(trials=100, seed=20261211, noise_std=0.15, budgets=(4, 12, 32)):
    if (trials < 1 or not budgets or min(budgets) < 1 or max(budgets) >= 24**2
            or not np.isfinite(noise_std) or noise_std <= 0):
        raise ValueError("invalid experiment configuration")
    rng = np.random.default_rng(seed)
    axis = np.arange(24) / 24
    points = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    k = modes(3)
    b, d = features(points, k)
    bi, di = features(points, k, constrained=False)
    extra, _ = features(points, modes(5, 4), amplitude=1.0)
    records = []
    for trial in range(trials):
        low = b @ rng.standard_normal(b.shape[-1])
        high = extra @ rng.standard_normal(extra.shape[-1])
        order = rng.permutation(len(points))
        noise = rng.normal(0, noise_std, low.shape)
        for budget in budgets:
            obs, test = order[:budget], order[budget:]
            for scenario, truth in (("matched", low), ("unresolved_modes", low + high)):
                y = (truth + noise)[obs].ravel()
                for name, f, div in (("constrained", b, d), ("independent", bi, di)):
                    mu, l = condition(f[obs].reshape(-1, f.shape[-1]), y, noise_std)
                    m, v = predict(f[test], mu, l)
                    records.append(dict(trial=trial, scenario=scenario, budget=budget,
                                        model=name, **scores(truth[test], m, v, div[test] @ mu)))
                records.append(dict(trial=trial, scenario=scenario, budget=budget,
                                    model="prior", **scores(truth[test], np.zeros_like(truth[test]),
                                    np.sum(b[test]**2, axis=-1), np.zeros(len(test)))))
    summary = []
    keys = ("rmse", "coverage90", "width90", "nlpd", "divergence_rms")
    for scenario in ("matched", "unresolved_modes"):
        for budget in budgets:
            groups = {model: [r for r in records if r["scenario"] == scenario and
                              r["budget"] == budget and r["model"] == model]
                      for model in ("constrained", "independent", "prior")}
            for model, rows in groups.items():
                summary.append(dict(scenario=scenario, budget=budget, model=model,
                                    **{k: float(np.mean([r[k] for r in rows])) for k in keys}))
            # Bootstrap independent trials, not spatially correlated grid cells.
            if trials > 1:
                brng = np.random.default_rng(seed + budget)
                idx = brng.integers(0, trials, size=(2000, trials))
                delta = np.array([a["rmse"] - b_["rmse"] for a, b_ in
                                  zip(groups["constrained"], groups["independent"])])
                summary.append(dict(scenario=scenario, budget=budget,
                                    model="paired_rmse_difference_constrained_minus_independent",
                                    mean=float(delta.mean()),
                                    ci95=np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()))
    return dict(config=dict(trials=trials, seed=seed, noise_std=noise_std, budgets=list(budgets),
                            grid=24, inference_kmax=3, extra_kmax=5),
                summary=summary, trials=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--output", type=Path, default=Path("results/baseline.json"))
    args = parser.parse_args()
    result = run(trials=args.trials, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
