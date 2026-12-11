# G3c — verified full-rank covariance calibration repair

Source: [successful workflow 48837676306](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48837676306), [raw JSON, lock and six figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48837676306/artifacts/16553287462), implementation commit `5e6c86660096c963a67416430ed616441b010e45`. Both Python versions passed 28 tests; all eight jobs passed. The full study took 670.83 s including training and validation. The compact checked-in JSON preserves the measured log subset, not raw records. Reproduction: [CALIBRATION_STUDY.md](CALIBRATION_STUDY.md).

## Validation-only selection
| Alpha | Q multiplier | Time-mean NLPD | Full coverage | Resolved coverage | Final RMSE | Eligible |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 0.2798 | 70.98% | 67.66% | 0.2336 | no |
| 0 | 1 | 0.2013 | 78.33% | 77.11% | 0.2256 | no |
| 0.025 | 1 | 0.1796 | 87.32% | 87.29% | 0.2330 | yes |
| 0.05 | 1 | 0.1888 | 89.15% | 89.46% | 0.2393 | yes |
| 0.1 | 1 | 0.2050 | 90.53% | 90.78% | 0.2477 | yes |
| 0.2 | 1 | 0.2278 | 91.33% | 91.90% | 0.2584 | yes |
| 0.05 | 0 | 0.2061 | 87.26% | 87.12% | 0.2426 | yes |
| 0.1 | 0 | 0.2153 | 89.62% | 89.76% | 0.2502 | yes |
Locked: alpha=0.025, gamma=1; SHA256 `614e4a2cff29e3f5bbe655834e644637d2c47eb67c22e00d79dfc0bea1eb2aa6`. Test trajectories generated after lock, not the previously inspected G3b test set. Procedural lock, not independent custodian.

## Fresh test at t=1
| Sites | Model | Full RMSE | Resolved RMSE | Full coverage | Resolved coverage | Full NLPD | Scalar observations |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | R_only | 0.4611 | 0.4582 | 65.76% | 64.76% | 1.1722 | 176 |
| 8 | enkf | 0.4656 | 0.4627 | 65.88% | 65.25% | 1.1796 | 176 |
| 8 | enkf96 | 0.4312 | 0.4281 | 73.91% | 73.54% | 0.7806 | 176 |
| 8 | hybrid | 0.3563 | 0.3525 | 90.84% | 90.73% | 0.3516 | 176 |
| 8 | inflated | 0.4867 | 0.4840 | 82.23% | 82.08% | 0.7081 | 176 |
| 8 | no_discrepancy | 0.4813 | 0.4786 | 58.53% | 59.04% | 1.6516 | 176 |
| 8 | open_loop | 0.4891 | 0.4865 | 84.98% | 85.02% | 0.7489 | 16 |
| 8 | persistence | 0.5295 | 0.5271 | 80.96% | 81.05% | 0.8835 | 16 |
| 8 | snapshot | 0.4048 | 0.4015 | 90.53% | 90.49% | 0.4993 | 16 |
| 24 | R_only | 0.2880 | 0.2832 | 48.81% | 43.25% | 2.2727 | 528 |
| 24 | enkf | 0.3025 | 0.2980 | 47.66% | 42.72% | 2.5393 | 528 |
| 24 | enkf96 | 0.2619 | 0.2567 | 59.84% | 56.48% | 0.9091 | 528 |
| 24 | hybrid | 0.2051 | 0.1985 | 89.49% | 89.53% | -0.2278 | 528 |
| 24 | inflated | 0.3098 | 0.3054 | 56.80% | 53.44% | 1.3989 | 528 |
| 24 | no_discrepancy | 0.2957 | 0.2911 | 36.40% | 37.29% | 5.2745 | 528 |
| 24 | open_loop | 0.3863 | 0.3830 | 76.51% | 76.02% | 0.6227 | 48 |
| 24 | persistence | 0.4698 | 0.4671 | 65.91% | 65.55% | 1.2289 | 48 |
| 24 | snapshot | 0.2789 | 0.2741 | 89.36% | 89.35% | 0.1131 | 48 |

![Calibration repair](../results/calibration_summary.svg)

## Paired contrasts
Negative differences favor hybrid for RMSE/NLPD; coverage differences are signed, not loss functions. Bootstrap resamples 24 trajectories, pointwise intervals conditional on one training set.
| Sites | Horizon | Reference | Metric | Difference | 95% CI |
|---:|---|---|---|---:|---|
| 8 | final | enkf | full_rmse | -0.10932 | [-0.13154, -0.08626] |
| 8 | final | enkf | full_nlpd | -0.82797 | [-1.09662, -0.61685] |
| 8 | final | enkf | resolved_nlpd | -0.87903 | [-1.16698, -0.65195] |
| 8 | final | enkf | full_coverage90 | 0.24956 | [0.22249, 0.27531] |
| 8 | final | enkf96 | full_rmse | -0.07490 | [-0.09707, -0.05219] |
| 8 | final | enkf96 | full_nlpd | -0.42900 | [-0.56806, -0.30902] |
| 8 | final | enkf96 | resolved_nlpd | -0.45089 | [-0.59853, -0.32411] |
| 8 | final | enkf96 | full_coverage90 | 0.16927 | [0.14444, 0.19634] |
| 8 | final | R_only | full_rmse | -0.10479 | [-0.12522, -0.08321] |
| 8 | final | R_only | full_nlpd | -0.82055 | [-1.08113, -0.60723] |
| 8 | final | R_only | resolved_nlpd | -0.87634 | [-1.15737, -0.64538] |
| 8 | final | R_only | full_coverage90 | 0.25077 | [0.22227, 0.27593] |
| 8 | final | open_loop | full_rmse | -0.13284 | [-0.15454, -0.11210] |
| 8 | final | open_loop | full_nlpd | -0.39724 | [-0.46622, -0.33612] |
| 8 | final | open_loop | resolved_nlpd | -0.40570 | [-0.47560, -0.34346] |
| 8 | final | open_loop | full_coverage90 | 0.05858 | [0.04093, 0.07912] |
| 8 | final | snapshot | full_rmse | -0.04849 | [-0.06158, -0.03564] |
| 8 | final | snapshot | full_nlpd | -0.14773 | [-0.18065, -0.11203] |
| 8 | final | snapshot | resolved_nlpd | -0.15183 | [-0.18582, -0.11484] |
| 8 | final | snapshot | full_coverage90 | 0.00304 | [-0.00847, 0.01357] |
| 8 | time_mean | enkf | full_rmse | -0.08683 | [-0.10648, -0.06923] |
| 8 | time_mean | enkf | full_nlpd | -0.45674 | [-0.58287, -0.34567] |
| 8 | time_mean | enkf | resolved_nlpd | -0.50597 | [-0.64419, -0.38325] |
| 8 | time_mean | enkf | full_coverage90 | 0.15915 | [0.13958, 0.17936] |
| 8 | time_mean | enkf96 | full_rmse | -0.06340 | [-0.07812, -0.05004] |
| 8 | time_mean | enkf96 | full_nlpd | -0.26032 | [-0.32969, -0.19825] |
| 8 | time_mean | enkf96 | resolved_nlpd | -0.28552 | [-0.36279, -0.21724] |
| 8 | time_mean | enkf96 | full_coverage90 | 0.10947 | [0.09550, 0.12465] |
| 8 | time_mean | R_only | full_rmse | -0.08470 | [-0.10291, -0.06757] |
| 8 | time_mean | R_only | full_nlpd | -0.45218 | [-0.57099, -0.34539] |
| 8 | time_mean | R_only | resolved_nlpd | -0.50377 | [-0.63721, -0.38470] |
| 8 | time_mean | R_only | full_coverage90 | 0.16163 | [0.14227, 0.18114] |
| 8 | time_mean | open_loop | full_rmse | -0.08807 | [-0.10594, -0.07009] |
| 8 | time_mean | open_loop | full_nlpd | -0.25434 | [-0.30779, -0.20221] |
| 8 | time_mean | open_loop | resolved_nlpd | -0.27464 | [-0.33097, -0.21967] |
| 8 | time_mean | open_loop | full_coverage90 | 0.05571 | [0.04092, 0.07177] |
| 8 | time_mean | snapshot | full_rmse | -0.02300 | [-0.02967, -0.01586] |
| 8 | time_mean | snapshot | full_nlpd | -0.06838 | [-0.08598, -0.04812] |
| 8 | time_mean | snapshot | resolved_nlpd | -0.07258 | [-0.09167, -0.05075] |
| 8 | time_mean | snapshot | full_coverage90 | -0.00605 | [-0.01193, -0.00073] |
| 24 | final | enkf | full_rmse | -0.09735 | [-0.11941, -0.07773] |
| 24 | final | enkf | full_nlpd | -2.76713 | [-3.51531, -2.16923] |
| 24 | final | enkf | resolved_nlpd | -3.69617 | [-4.62379, -2.94128] |
| 24 | final | enkf | full_coverage90 | 0.41825 | [0.39836, 0.43924] |
| 24 | final | enkf96 | full_rmse | -0.05676 | [-0.07705, -0.03865] |
| 24 | final | enkf96 | full_nlpd | -1.13690 | [-1.49612, -0.82955] |
| 24 | final | enkf96 | resolved_nlpd | -1.42325 | [-1.85069, -1.06779] |
| 24 | final | enkf96 | full_coverage90 | 0.29642 | [0.27906, 0.31582] |
| 24 | final | R_only | full_rmse | -0.08283 | [-0.09961, -0.06687] |
| 24 | final | R_only | full_nlpd | -2.50054 | [-3.09554, -1.99452] |
| 24 | final | R_only | resolved_nlpd | -3.47823 | [-4.26144, -2.82731] |
| 24 | final | R_only | full_coverage90 | 0.40670 | [0.38700, 0.42599] |
| 24 | final | open_loop | full_rmse | -0.18117 | [-0.20611, -0.15810] |
| 24 | final | open_loop | full_nlpd | -0.85051 | [-0.97603, -0.73952] |
| 24 | final | open_loop | resolved_nlpd | -0.89306 | [-1.02230, -0.77848] |
| 24 | final | open_loop | full_coverage90 | 0.12972 | [0.10820, 0.15177] |
| 24 | final | snapshot | full_rmse | -0.07374 | [-0.08629, -0.06242] |
| 24 | final | snapshot | full_nlpd | -0.34092 | [-0.39117, -0.29280] |
| 24 | final | snapshot | resolved_nlpd | -0.36251 | [-0.41588, -0.31146] |
| 24 | final | snapshot | full_coverage90 | 0.00121 | [-0.01419, 0.01766] |
| 24 | time_mean | enkf | full_rmse | -0.08324 | [-0.10120, -0.06720] |
| 24 | time_mean | enkf | full_nlpd | -1.32967 | [-1.65334, -1.06398] |
| 24 | time_mean | enkf | resolved_nlpd | -1.93781 | [-2.38955, -1.57750] |
| 24 | time_mean | enkf | full_coverage90 | 0.26745 | [0.25294, 0.28292] |
| 24 | time_mean | enkf96 | full_rmse | -0.05028 | [-0.06378, -0.03859] |
| 24 | time_mean | enkf96 | full_nlpd | -0.59283 | [-0.75544, -0.45092] |
| 24 | time_mean | enkf96 | resolved_nlpd | -0.81448 | [-1.02072, -0.63417] |
| 24 | time_mean | enkf96 | full_coverage90 | 0.18047 | [0.16950, 0.19183] |
| 24 | time_mean | R_only | full_rmse | -0.07670 | [-0.09312, -0.06207] |
| 24 | time_mean | R_only | full_nlpd | -1.25365 | [-1.53795, -1.01714] |
| 24 | time_mean | R_only | resolved_nlpd | -1.90101 | [-2.30388, -1.56540] |
| 24 | time_mean | R_only | full_coverage90 | 0.26477 | [0.25097, 0.27955] |
| 24 | time_mean | open_loop | full_rmse | -0.12008 | [-0.14001, -0.10221] |
| 24 | time_mean | open_loop | full_nlpd | -0.53113 | [-0.63265, -0.44446] |
| 24 | time_mean | open_loop | resolved_nlpd | -0.62324 | [-0.74016, -0.52238] |
| 24 | time_mean | open_loop | full_coverage90 | 0.10443 | [0.08842, 0.12156] |
| 24 | time_mean | snapshot | full_rmse | -0.03972 | [-0.04691, -0.03232] |
| 24 | time_mean | snapshot | full_nlpd | -0.14908 | [-0.17380, -0.12239] |
| 24 | time_mean | snapshot | resolved_nlpd | -0.16322 | [-0.19152, -0.13255] |
| 24 | time_mean | snapshot | full_coverage90 | -0.01780 | [-0.02603, -0.01029] |

## Decision
Primary scientific gate PASS. At 24 sites, final full/resolved coverage 89.49%/89.53%; hybrid full RMSE 0.20513 vs ETKF64 0.30248, ETKF96 0.26189, snapshot 0.27887 and open loop 0.38630. Final full NLPD −0.22780 vs 2.53933 for ETKF64 and 0.11312 for snapshot. Time-mean full NLPD delta vs ETKF64 −1.32967 [−1.65334,−1.06398]; vs snapshot −0.14908 [−0.17380,−0.12239]. Both secondary goals pass (final open-loop RMSE CI excludes zero; snapshot proper score improved). At 8 sites final hybrid coverage 90.84%/90.73%, RMSE 0.35629. Final 24-site pre-update hybrid coverage 92.23%/92.42% and RMSE 0.21992. The forecast step is about 0.294 s vs 0.060 s for ETKF64 at final 24-site time on this runner (about 4.9x); this is not standardized hardware benchmarking. Hybrid uses exact initial covariance and 225 deterministic quadrature points as well as shrinkage; differences cannot be attributed solely to alpha. Validation no-shrinkage variants undercovered. Training distribution, simple Gaussian closure and sensor-noise model unchanged; marginal coverage does not guarantee simultaneous uncertainty or arbitrary flow generalization. External data qualification is separate (#11). 
