"""Independent observation-space reproduction of the fixed benchmark.

Does not import the package's spectral or Gaussian implementation. Compare
against the package outputs only after computing the independent scores.
"""
import json
import sys
import platform
from pathlib import Path
import numpy as np


def audit():
    rng = np.random.default_rng(20261211)
    a = np.arange(24) / 24
    p = np.stack(np.meshgrid(a, a, indexing="ij"), axis=-1).reshape(-1, 2)

    def basis(lo, hi):
        k = np.array([(i, j) for i in range(hi + 1)
                      for j in range(-hi, hi + 1)
                      if (i > 0 or j > 0) and max(i, abs(j)) >= lo])
        n = np.linalg.norm(k, axis=1)
        t = 2 * np.pi * p @ k.T
        f = np.column_stack([np.cos(t), np.sin(t)])
        d = np.column_stack([-np.sin(t), np.cos(t)])
        w = np.column_stack([k[:, 1], -k[:, 0]]) / n[:, None]**2.5
        b = f[:, None, :] * np.tile(w.T, (1, 2))[None, :, :]
        dx = d * np.tile(2 * np.pi * k[:, 0] * w[:, 0], 2)
        dy = d * np.tile(2 * np.pi * k[:, 1] * w[:, 1], 2)
        return b, dx, dy

    b, dx, dy = basis(1, 3)
    extra, *_ = basis(4, 5)
    z = np.zeros_like(b[:, 0])
    bi = np.stack([np.column_stack([b[:, 0], z]),
                   np.column_stack([z, b[:, 1]])], axis=1)
    di = np.column_stack([dx, dy])
    sigma = .15
    results = {}
    for trial in range(100):
        low = b @ rng.standard_normal(b.shape[-1])
        high = extra @ rng.standard_normal(extra.shape[-1])
        order = rng.permutation(len(p))
        noise = rng.normal(0, sigma, low.shape)
        for n in (4, 12, 32):
            obs, test = order[:n], order[n:]
            for scenario, truth in (("matched", low), ("unresolved_modes", low + high)):
                y = (truth + noise)[obs].ravel()
                for name, f, d in (("constrained", b, dx + dy),
                                   ("independent", bi, di), ("prior", b, dx + dy)):
                    g = f[test].reshape(-1, f.shape[-1])
                    v = (g * g).sum(1)
                    if name != "prior":
                        h = f[obs].reshape(-1, f.shape[-1])
                        c = h @ h.T + sigma**2 * np.eye(2*n)
                        cross = g @ h.T
                        coef = h.T @ np.linalg.solve(c, y)
                        m = g @ coef
                        v -= np.sum(cross * np.linalg.solve(c, cross.T).T, axis=1)
                        div = d[test] @ coef
                    else:
                        m = np.zeros(len(g))
                        div = np.zeros(len(test))
                    e = truth[test].ravel() - m
                    half = 1.6448536269514722 * np.sqrt(v)
                    s = [np.sqrt(np.mean(e**2)), np.mean(abs(e) <= half),
                         np.mean(2*half), np.mean(.5*(np.log(2*np.pi*v)+e**2/v)),
                         np.sqrt(np.mean(div**2))]
                    results.setdefault((scenario, n, name), []).append(s)
    keys = ("rmse", "coverage90", "width90", "nlpd", "divergence_rms")
    rows = []
    for (scenario, budget, model), values in results.items():
        rows.append(dict(scenario=scenario, budget=budget, model=model,
                         **dict(zip(keys, np.mean(values, axis=0).tolist()))))
    for scenario in ("matched", "unresolved_modes"):
        for n in (4, 12, 32):
            delta = (np.array(results[scenario, n, "constrained"])[:, 0]
                     - np.array(results[scenario, n, "independent"])[:, 0])
            idx = np.random.default_rng(20261211+n).integers(0, 100, (2000, 100))
            rows.append(dict(scenario=scenario, budget=n,
                             model="paired_rmse_difference_constrained_minus_independent",
                             mean=float(delta.mean()),
                             ci95=np.quantile(delta[idx].mean(1), [.025, .975]).tolist()))
    return dict(environment=dict(python=platform.python_version(), numpy=np.__version__),
                summary=rows)


if __name__ == "__main__":
    result = audit()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/baseline.json")
    primary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    lookup = {(r["scenario"], r["budget"], r["model"]): r for r in primary}
    assert len(lookup) == len(result["summary"])
    for row in result["summary"]:
        expected = lookup[row["scenario"], row["budget"], row["model"]]
        for key in row.keys() - {"scenario", "budget", "model"}:
            np.testing.assert_allclose(row[key], expected[key], rtol=1e-8, atol=1e-9)
    output = path.with_name("observation_space_audit.json")
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Independent observation-space comparison passed for all summary metrics.")
