# Initial independent numerical check

The independent observation-space calculation was executed on 2026-12-11 in a separate Python environment. The committed package uses a latent-precision Cholesky formulation; the independent calculation conditions in observation space. These are synthetic, dimensionless fields, not DNS or experiments. Values are rounded from 100 trials with the protocol in RESEARCH_PLAN.md. CI for the original implementation passed tests and a 3-trial smoke run on Python 3.10 and 3.12. A full cross-formulation reproduction is added as a separate CI job; its status must be checked before release.

| Scenario | Sensors | Prior RMSE | Independent RMSE | Constrained RMSE | Independent 90% coverage | Constrained 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Matched | 4 | 1.284 | 0.985 | 0.935 | 91.10% | 91.14% |
| Matched | 12 | 1.283 | 0.738 | 0.624 | 90.18% | 90.03% |
| Matched | 32 | 1.284 | 0.415 | 0.246 | 90.19% | 89.94% |
| Unresolved modes | 4 | 1.341 | 1.082 | 1.043 | 87.31% | 86.85% |
| Unresolved modes | 12 | 1.341 | 0.898 | 0.832 | 80.46% | 75.74% |
| Unresolved modes | 32 | 1.341 | 0.765 | 0.700 | 60.52% | 43.38% |

Matched 32-sensor paired RMSE difference (constrained minus independent): -0.16905, 95% trial bootstrap CI [-0.18250, -0.15619]. Unresolved modes: -0.06475, CI [-0.07854, -0.05050]. At 32 sensors, the unresolved-mode constrained posterior has worse latent marginal negative log predictive density (3.847 vs 2.013) despite lower RMSE. The constrained basis has zero analytic divergence to floating point precision. This is a deliberately matched synthetic comparison, not evidence that the same advantage holds on turbulence data.

The key negative result is that enforcing incompressibility cannot compensate for missing spatial scales. Credible intervals can shrink while coverage deteriorates. Next: explicitly model unresolved spectral energy and assess held-out calibration using independent truths, then move to dynamical and published-data benchmarks.

Reproduce the full results:
```sh
python -m flowassimilate.benchmark --trials 100 --output results/baseline.json
python scripts/audit_observation_space.py results/baseline.json
```
The audit compares each summary metric and paired interval across the two formulations. The full CI job uploads the primary and independent JSON files.
