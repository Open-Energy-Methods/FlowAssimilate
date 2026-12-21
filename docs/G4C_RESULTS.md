# G4c — forecast calibration under measurement interruptions and noise shifts

## Completed execution

The interrupted monolithic run was recovered without changing the model
selection, simulation inputs, or held-out gate. See the [recovery protocol](G4C_EXECUTION_RECOVERY.md)
and [predeclared study](ROBUSTNESS_STUDY.md).

- Source commit: `4f9b6d187038a40af93b8f152dbc95fc386714d5`
- [Completed scientific run 50274165565](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/50274165565), 18 December 2026.
- [Aggregate job 155068913243](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/50274165565/job/155068913243)
- Selected tuple (alpha, gamma, beta) = (0.001, 1, 1).
- Validation replay, all eight test shards, aggregation, independent arithmetic
  audit and plotting completed. Audit records: 5,256 validation records,
  30,144 test records, 1,256 summaries, 64 aggregate rows and 144 paired
  comparisons. All predeclared scientific gates passed.
- [Full artifact](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/50274165565/artifacts/17217740294)
  (temporary GitHub Actions artifact).

## Selected held-out mean forecast metrics

24 sensor sites; late steps 6–19, 24 held-out numerical trajectories. Aggregate
metrics describe the defined marginal evaluation, not joint field calibration.

| Scenario | Model | Full RMSE | Full NLPD | Full 90% coverage |
|---|---|---:|---:|---:|
| Nominal | Frozen hybrid | 0.048585 | -1.61663 | 97.97% |
| Nominal | Selected hybrid | 0.045895 | -1.82368 | 87.11% |
| Nominal | ETKF | 0.054969 | -1.33197 | 72.10% |
| Nominal | Open loop | 0.084911 | -1.00616 | 99.85% |
| Outage | Frozen hybrid | 0.051999 | -1.47241 | 99.15% |
| Outage | Selected hybrid | 0.053714 | -1.72975 | 87.37% |
| Known noise shift | Frozen hybrid | 0.054146 | -1.53881 | 97.71% |
| Known noise shift | Selected hybrid | 0.050906 | -1.74085 | 87.15% |

The nominal selected-vs-frozen forecast RMSE difference is -0.002690
(95% trajectory-bootstrap interval [-0.003181,-0.002213]). The outage RMSE
difference is +0.001716 [0.000607,0.002869]; the selected filter forecasts
slightly worse point estimates in the outage scenario despite better
marginal calibration and NLPD. Preserve this trade-off. No general
noise/outage robustness or transformer-oil application is established.

## Archive scope and checks

[Compact committed log summary](../results/g4c_log_summary.json) is directly
transcribed from the machine-readable GATE, AGG, PAIR and AUDIT lines emitted
by the source aggregate job. It retains all 64 printed aggregate rows and
96 printed paired contrasts (RMSE and NLPD); the audit reports 144 paired
contrasts in the underlying full artifact. It is not a copy of the full
raw result and does not reconstruct the original audit, bootstrap samples,
lead-dependent distributions or numerical trajectories.

    python scripts/check_g4c_log.py
    python -m pytest -q tests/test_g4c_log_archive.py

Checks cover complete key sets, paired point estimates, finite metrics,
missing-measurement accounting in printed steps and consistent gate
transcription. For full reproduction use the sharded workflow and its source
pinned archive; results and figures must be retained beyond artifact expiry
before tagging v0.5.0. The archive is external simulated forced 2D flow,
not PIV, transformer oil, or experimentally measured velocity.

## Recovered full artifact and reproduced arithmetic audit (21 December 2026)

The original ZIP was retrieved from the completed workflow artifact. The
existing independent audit script was run locally against its 44,796,754-byte
`robustness.json` and original lock. It returned PASS with the same counts
and scientific gate. The replayed audit JSON was byte-identical to the
workflow's original audit JSON. This rechecks the arithmetic, split and
bookkeeping; it does not rerun the simulation or independently verify the
external data source.

The [durable evidence manifest](../results/g4c_archive/manifest.json) records
the ZIP and individual source-file SHA256 hashes, replay environment and
audit. The repository now includes every one of the 64 full aggregate
records, all 144 paired contrasts, the exact locked selection and compact
time-resolved scores for all 1,256 summaries, grouped by budget/scenario.
The log subset is checked against these retrieved records in unit tests.
The complete raw 35,400 validation/test records and original figures remain
in the downloadable source artifact; the original ZIP still needs durable
release storage before artifact expiry. No raw-data claim is made for this
compact archive.
