# G3b — verified sequential assimilation results

Source: [sequential CI job](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48826807245/job/150130134945), implementation commit `92799fc881a4449151f138a79165e29847bae72c`. The full sequential study and six plot outputs passed; [artifact 16545246492](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48826807245/artifacts/16545246492) contains the detailed JSON and figures. Both Python versions passed 23 tests. Runtime 64.30 s including training (8.49 s), test simulations and evaluation, excluding plotting. Reproduce using [SEQUENTIAL_STUDY.md](SEQUENTIAL_STUDY.md). Compact JSON here is the logged subset, not the complete time history.

## Final analysis at t=1

Componentwise held-out velocity RMSE, marginal latent 90% coverage, marginal Gaussian-moment NLPD and scalar observations actually used. No data leakage from test truth into filter training. Full-field variance is only an approximate addition of training residual second moments.

| Sensors | Method | Full RMSE | Resolved RMSE | Full coverage | Resolved coverage | Full NLPD | Full width | Measurements |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | R_only | 0.4633 | 0.4603 | 63.44% | 62.56% | 1.1661 | 0.8036 | 176 |
| 8 | enkf | 0.4718 | 0.4689 | 63.13% | 62.38% | 1.2014 | 0.8115 | 176 |
| 8 | no_discrepancy | 0.4896 | 0.4868 | 56.50% | 56.59% | 1.7082 | 0.7299 | 176 |
| 8 | open_loop | 0.4787 | 0.4759 | 85.61% | 85.43% | 0.7208 | 1.4151 | 16 |
| 8 | persistence | 0.5065 | 0.5038 | 82.14% | 82.06% | 0.8319 | 1.4097 | 16 |
| 8 | snapshot | 0.4131 | 0.4098 | 90.13% | 90.21% | 0.5101 | 1.3477 | 16 |
| 24 | R_only | 0.2763 | 0.2715 | 50.68% | 45.36% | 1.8704 | 0.3433 | 528 |
| 24 | enkf | 0.2962 | 0.2918 | 49.13% | 44.04% | 2.1937 | 0.3533 | 528 |
| 24 | enkf24 | 0.4503 | 0.4473 | 21.89% | 15.47% | 19.3356 | 0.2332 | 528 |
| 24 | enkf96 | 0.2479 | 0.2426 | 63.14% | 59.06% | 0.6646 | 0.4018 | 528 |
| 24 | inflated | 0.3086 | 0.3043 | 58.31% | 55.10% | 1.2307 | 0.4461 | 528 |
| 24 | no_discrepancy | 0.2893 | 0.2847 | 38.18% | 39.42% | 4.6711 | 0.2597 | 528 |
| 24 | open_loop | 0.3930 | 0.3896 | 77.50% | 76.98% | 0.6207 | 0.9271 | 48 |
| 24 | persistence | 0.4807 | 0.4779 | 64.55% | 63.91% | 1.2590 | 0.8960 | 48 |
| 24 | snapshot | 0.2811 | 0.2762 | 89.24% | 89.40% | 0.1183 | 0.9000 | 48 |

![Sequential assimilation summary](../results/sequential_summary.svg)

## Paired final-time contrasts

Primary 64-member ETKF minus reference, 2,000 whole-trajectory bootstrap resamples, 12 independent test trajectories. Negative differences favor ETKF for RMSE and NLPD; intervals pointwise and conditional on one training set.

| Sensors | Reference | Metric | Difference | 95% CI |
|---:|---|---|---:|---|
| 8 | open_loop | full_rmse | -0.00691 | [-0.04610, 0.02706] |
| 8 | open_loop | resolved_rmse | -0.00698 | [-0.04640, 0.02721] |
| 8 | open_loop | full_nlpd | 0.48058 | [0.22002, 0.74710] |
| 8 | open_loop | resolved_nlpd | 0.52324 | [0.25137, 0.80682] |
| 8 | snapshot | full_rmse | 0.05871 | [0.02511, 0.09064] |
| 8 | snapshot | resolved_rmse | 0.05907 | [0.02529, 0.09120] |
| 8 | snapshot | full_nlpd | 0.69131 | [0.41796, 0.97048] |
| 8 | snapshot | resolved_nlpd | 0.73796 | [0.44850, 1.03271] |
| 8 | persistence | full_rmse | -0.03467 | [-0.07771, 0.00402] |
| 8 | persistence | resolved_rmse | -0.03494 | [-0.07827, 0.00401] |
| 8 | persistence | full_nlpd | 0.36949 | [0.10064, 0.65243] |
| 8 | persistence | resolved_nlpd | 0.40853 | [0.12793, 0.70334] |
| 8 | no_discrepancy | full_rmse | -0.01777 | [-0.03802, 0.00493] |
| 8 | no_discrepancy | resolved_rmse | -0.01789 | [-0.03823, 0.00494] |
| 8 | no_discrepancy | full_nlpd | -0.50682 | [-0.68171, -0.33402] |
| 8 | no_discrepancy | resolved_nlpd | -0.43178 | [-0.59983, -0.26392] |
| 8 | R_only | full_rmse | 0.00852 | [0.00273, 0.01422] |
| 8 | R_only | resolved_rmse | 0.00856 | [0.00276, 0.01428] |
| 8 | R_only | full_nlpd | 0.03531 | [-0.01609, 0.09523] |
| 8 | R_only | resolved_nlpd | 0.03003 | [-0.02467, 0.09443] |
| 24 | open_loop | full_rmse | -0.09674 | [-0.12727, -0.07066] |
| 24 | open_loop | resolved_rmse | -0.09784 | [-0.12851, -0.07173] |
| 24 | open_loop | full_nlpd | 1.57297 | [1.17178, 1.94730] |
| 24 | open_loop | resolved_nlpd | 2.34407 | [1.80757, 2.83550] |
| 24 | snapshot | full_rmse | 0.01508 | [-0.01034, 0.03819] |
| 24 | snapshot | resolved_rmse | 0.01553 | [-0.01036, 0.03898] |
| 24 | snapshot | full_nlpd | 2.07541 | [1.57166, 2.55315] |
| 24 | snapshot | resolved_nlpd | 2.86739 | [2.23055, 3.48237] |
| 24 | persistence | full_rmse | -0.18445 | [-0.20918, -0.16096] |
| 24 | persistence | resolved_rmse | -0.18617 | [-0.21126, -0.16242] |
| 24 | persistence | full_nlpd | 0.93470 | [0.46100, 1.37821] |
| 24 | persistence | resolved_nlpd | 1.67502 | [1.06459, 2.24095] |
| 24 | no_discrepancy | full_rmse | 0.00694 | [-0.00245, 0.01715] |
| 24 | no_discrepancy | resolved_rmse | 0.00706 | [-0.00249, 0.01750] |
| 24 | no_discrepancy | full_nlpd | -2.47741 | [-3.05258, -1.93510] |
| 24 | no_discrepancy | resolved_nlpd | -1.42232 | [-1.93407, -0.92840] |
| 24 | R_only | full_rmse | 0.01993 | [0.01251, 0.03002] |
| 24 | R_only | resolved_rmse | 0.02023 | [0.01274, 0.03047] |
| 24 | R_only | full_nlpd | 0.32326 | [0.14666, 0.55523] |
| 24 | R_only | resolved_nlpd | 0.30702 | [0.07217, 0.61362] |

## Main findings
- At 24 sensors, primary ETKF improves full RMSE relative to open loop by 24.6%; difference -0.09674 [−0.12727,−0.07066]. At eight sensors the paired difference versus open loop includes zero.
- Static snapshot uses just 48 scalar observations at the final 24-site update, versus the ETKF's 528 accumulated scalar measurements. Snapshot has final RMSE 0.28114 and coverage 89.24%, primary ETKF 0.29622 and 49.13%. Paired RMSE difference includes zero at 24 sensors; NLPD strongly favors snapshot. At eight sensors primary ETKF has worse RMSE and NLPD than snapshot, with both paired intervals excluding zero.
- Coverage of primary ETKF at 24 sensors falls from 77.06% at initialization to 59.78% at t=.5 and 49.13% at t=1. Final pre-update forecast coverage is 50.34%, so analysis alone cannot explain the underdispersion. Resolved-only analysis coverage 44.04% shows it is not merely omitted-mode variance.
- At 24 sensors, moving from 24 to 96 members improves final RMSE from 0.45035 to 0.24793 and coverage from 21.89% to 63.14%. These are sensitivity cases, not a retrospectively selected qualified model. The primary state's 224 dimensions exceed the ensemble anomaly rank (at most 63); at initialization only low modes have substantial variance. Finite-ensemble covariance error and repeated overcontraction are plausible mechanisms, not proven exclusive causes. Multiplicative inflation 1.05 raises coverage to 58.31% but worsens RMSE. The tested inflation does not solve calibration.
- Observation and process discrepancy improve predictive density compared to ignoring both (24-site NLPD 2.194 vs 4.671); adding diagonal Q to R-only actually worsens final RMSE and NLPD at 24 sites (paired intervals exclude zero). Thus this independent zero-mean process-error approximation does not establish a useful dynamical closure. More process noise alone is not necessarily a fix.
- Final normalized innovation squared per dimension is 1.728 for primary at 24 sensors, 1.413 for 96 members and 4.826 for 24 members; these are indicative of covariance mismatch, not direct estimates of closure parameters.
- At 24 sites, primary posterior mean energy 0.45039 and enstrophy 1.72571 versus projected truth 0.46979 and 1.79083. Snapshot mean 0.38144 and 0.85648. The posterior mean is not the expected ensemble energy; these diagnostics show the smooth snapshot mean can have good RMSE yet miss vorticity content. Analytic divergence of retained mean stays at roundoff.
- Final primary forecast RMSE 0.30410 before the last observation, 0.29622 after it. This is a true prior-to-update comparison, not a future-information forecast. Full and resolved errors are componentwise (not the vector RMS used in G3a).

## Decision
Execution and mathematical update verification passed. Scientific calibration qualification **failed** for the sequential filter; static Gaussian snapshot is the calibrated control. Do not select the 96-member sensitivity case as a release-quality calibrated model. The next task is a preregistered calibration repair with larger independent validation/test trajectory splits, hybrid spectral covariance or localization, and controls for observation-history and error correlations. Treat published external data as the next qualification after that. No actual 3D turbulence or experimental validation has been performed.
