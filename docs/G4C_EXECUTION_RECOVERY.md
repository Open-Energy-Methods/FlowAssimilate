# G4c execution recovery: interrupted monolithic run

## Evidence prior to recovery

- Original scientific commit: c2686f9129be6c21777ec931e843da3ce135fef5.
- [Run 48954299499](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48954299499), job 150568557235: training cap qualification passed; validation finished and printed its lock; test execution was cancelled at the 30-minute job limit. No complete test artifact or test outcome was emitted.
- [Run 48954674323](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48954674323): training-only preflight passed. Maximum relative cap discrepancy was 2.7747463397446772e-05 against 1e-4; all eight row/scenario/model checks had correct phase/count bookkeeping and divergence below 3e-17.
- [Run 48954299440](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48954299440): all eight regression jobs succeeded.
- The exact LOCK JSON printed by the cancelled study is archived verbatim as [g4c_interrupted_lock.json](g4c_interrupted_lock.json). Its manifest hash is 274aa4112e756ec94f9feb0322045d518011a15c492e0b9847f6b041fa610247.

The selected tuple is (alpha, gamma, beta) = (0.001, 1, 1). Alpha is the spectral replenishment coefficient; gamma is the multiplier on learned process covariance. Validation supports reduced spectral replenishment, not a held-out conclusion.

| Late validation group | Frozen full 90% coverage | Selected full 90% coverage | Selected resolved 90% coverage |
|---|---:|---:|---:|
| Nominal forecast | 98.38% | 89.54% | 89.77% |
| Nominal analysis | 91.13% | 88.33% | 88.86% |
| Outage forecast | 99.52% | 90.62% | 90.73% |
| Outage analysis | 94.41% | 90.33% | 90.86% |

Selected equally weighted mean NLPD: -1.96709347 versus -1.76162034 frozen. Two of six candidates satisfied all validation coverage guardrails; the selected candidate had the lowest mean NLPD among them.

## Recovery protocol

This is execution recovery, **not a new model-selection study**. Keep the original raw-data SHA, strict train/validation/test row lists, seed, candidate grid, scenarios, dimensions, metrics, and gate. The original held-out rows were already scheduled and may have been computed before cancellation, but no metric was emitted or used for choices. No model or evaluation parameter is modified after seeing the validation log.

1. Replay the original validation to regenerate raw validation records; require all candidate classifications and the selection to match the archived lock, and metric differences to be at most 1e-6 absolute. A mismatch stops the workflow rather than selecting a different model.
2. Publish the regenerated lock and validation records before any held-out job starts.
3. Compute the existing test grid in eight disjoint fixed shards of three trajectories each. Each checks lock hash, data SHA, training scale, and commit identity; each publishes its own results. The fixed row ordering is restored during assembly. No shard results inform selection.
4. Require all eight shards. Recompute the same trajectory-bootstrap summaries and comparison gate once from the complete population, not from averages of shard aggregates.
5. Run the existing independent arithmetic audit on the combined artifact, then render the figures. A failed gate is reported as a scientific failure even if CI itself succeeds; a missing shard is an incomplete evaluation, not a failure of the model.

The dependency versions for NumPy and SciPy are pinned to those observed in the original run; the code refactor does not alter filtering equations. Timing in the combined report is total compute-stage time, not elapsed wall time. This does not constitute a new independent held-out set, measured-flow experiment or data-custody authentication.
