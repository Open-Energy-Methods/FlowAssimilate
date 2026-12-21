# G2c — verified hierarchical multiband study

Source: [successful CI run 48817185427](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48817185427), scientific implementation commit `ac0e4402e126d2d56e23909e7c6370647a879029`. All five jobs passed, including original benchmark and discrepancy-study regressions, 14 tests on Python 3.10 and 3.12, full hierarchical study, four plot outputs and artifact upload. The study runtime was 83.90 s (not an isolated inference runtime). Full records, all budgets and plots: [artifact 16539936680](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48817185427/artifacts/16539936680), expires 2027-03-11; regenerate using [fixed protocol](HIERARCHICAL_STUDY.md). The compact checked-in JSON preserves all logged 32-sensor scores, posterior summaries, selected paired intervals and environment information.

## Independent training fits
| Training replicate | Spectral amplitude | White residual std |
|---|---:|---:|
| 0 | 1.000 | 0.375 |
| 1 | 1.050 | 0.405 |

## Results at 32 sensors
| Scenario | Method | RMSE | Coverage90 | Width90 | NLPD |
|---|---|---:|---:|---:|---:|
| nominal | truncated | 0.7059 | 41.77% | 0.7541 | 4.2469 |
| nominal | frozen | 0.5170 | 90.38% | 1.6541 | 0.6704 |
| nominal | white | 0.5938 | 89.90% | 1.9130 | 0.8741 |
| nominal | oracle | 0.5172 | 89.87% | 1.6318 | 0.6706 |
| nominal | weak | 0.5285 | 91.04% | 1.7513 | 0.7083 |
| nominal | informed | 0.5210 | 90.67% | 1.7051 | 0.6878 |
| nominal | unknown_noise | 0.5244 | 90.47% | 1.7067 | 0.7002 |
| low_noise | truncated | 0.9182 | 15.43% | 0.3324 | 38.7757 |
| low_noise | frozen | 0.4877 | 90.46% | 1.5422 | 0.5718 |
| low_noise | white | 0.5835 | 89.91% | 1.8794 | 0.8561 |
| low_noise | oracle | 0.4879 | 89.91% | 1.5185 | 0.5719 |
| low_noise | weak | 0.4963 | 91.33% | 1.6261 | 0.6043 |
| low_noise | informed | 0.4904 | 90.82% | 1.5828 | 0.5860 |
| low_noise | unknown_noise | 0.4937 | 90.97% | 1.5940 | 0.6014 |
| high_noise | truncated | 0.6558 | 63.49% | 1.1632 | 1.5768 |
| high_noise | frozen | 0.5696 | 90.19% | 1.8456 | 0.8028 |
| high_noise | white | 0.6215 | 89.88% | 2.0095 | 0.9221 |
| high_noise | oracle | 0.5699 | 89.78% | 1.8251 | 0.8031 |
| high_noise | weak | 0.5840 | 90.06% | 1.9266 | 0.8494 |
| high_noise | informed | 0.5750 | 90.17% | 1.8865 | 0.8238 |
| high_noise | unknown_noise | 0.5787 | 90.46% | 1.9244 | 0.8318 |
| absent | truncated | 0.2438 | 89.90% | 0.7541 | -0.1181 |
| absent | frozen | 0.3510 | 98.61% | 1.6541 | 0.4019 |
| absent | white | 0.3151 | 99.59% | 1.9130 | 0.5038 |
| absent | oracle | 0.2438 | 89.90% | 0.7541 | -0.1181 |
| absent | weak | 0.2443 | 90.87% | 0.7845 | -0.1096 |
| absent | informed | 0.2449 | 91.69% | 0.8126 | -0.1022 |
| absent | unknown_noise | 0.2474 | 92.58% | 0.8501 | -0.0859 |
| strong | truncated | 1.3487 | 23.09% | 0.7541 | 17.3375 |
| strong | frozen | 0.8386 | 69.14% | 1.6541 | 1.4914 |
| strong | white | 1.0523 | 65.17% | 1.9130 | 1.9832 |
| strong | oracle | 0.7639 | 89.97% | 2.4292 | 1.0682 |
| strong | weak | 0.7779 | 90.25% | 2.5177 | 1.0938 |
| strong | informed | 0.7740 | 89.01% | 2.4235 | 1.0895 |
| strong | unknown_noise | 0.7764 | 89.01% | 2.4211 | 1.0965 |
| shifted | truncated | 0.6756 | 42.14% | 0.7541 | 4.3311 |
| shifted | frozen | 0.6810 | 76.57% | 1.6541 | 1.2126 |
| shifted | white | 0.5835 | 90.08% | 1.9130 | 0.8675 |
| shifted | oracle | 0.5332 | 89.96% | 1.7215 | 0.7506 |
| shifted | weak | 0.5464 | 89.08% | 1.7819 | 0.8048 |
| shifted | informed | 0.5554 | 88.43% | 1.7848 | 0.8254 |
| shifted | unknown_noise | 0.5583 | 86.98% | 1.7284 | 0.8414 |
| mixed_off_grid | truncated | 0.9639 | 30.22% | 0.7541 | 9.2023 |
| mixed_off_grid | frozen | 0.8438 | 66.91% | 1.6541 | 1.7509 |
| mixed_off_grid | white | 0.7838 | 78.50% | 1.9130 | 1.2733 |
| mixed_off_grid | oracle | 0.7152 | 89.60% | 2.2968 | 1.0491 |
| mixed_off_grid | weak | 0.7272 | 88.98% | 2.3367 | 1.0826 |
| mixed_off_grid | informed | 0.7337 | 88.32% | 2.3217 | 1.0970 |
| mixed_off_grid | unknown_noise | 0.7351 | 87.31% | 2.2638 | 1.1045 |

![Hierarchical summary](../results/hierarchical_32.svg)

## Mean posterior probabilities and noise inference
These are average posterior mass across 80 independent target fields per scenario, not classification accuracy.
| Scenario | Method | Absent | A | B | Mixed | P(total amplitude >= 2) | Mean amplitude | Mean noise |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nominal | weak | 0.000 | 0.711 | 0.054 | 0.235 | 0.006 | 1.050 | 0.150 |
| nominal | informed | 0.000 | 0.908 | 0.026 | 0.066 | 0.002 | 1.046 | 0.150 |
| nominal | unknown_noise | 0.022 | 0.901 | 0.020 | 0.056 | 0.002 | 0.999 | 0.163 |
| low_noise | weak | 0.000 | 0.814 | 0.021 | 0.165 | 0.003 | 1.049 | 0.050 |
| low_noise | informed | 0.000 | 0.949 | 0.008 | 0.043 | 0.001 | 1.045 | 0.050 |
| low_noise | unknown_noise | 0.012 | 0.948 | 0.009 | 0.032 | 0.001 | 0.973 | 0.107 |
| high_noise | weak | 0.040 | 0.561 | 0.118 | 0.281 | 0.019 | 1.016 | 0.300 |
| high_noise | informed | 0.016 | 0.853 | 0.051 | 0.080 | 0.007 | 1.022 | 0.300 |
| high_noise | unknown_noise | 0.012 | 0.813 | 0.057 | 0.118 | 0.019 | 1.110 | 0.243 |
| absent | weak | 0.940 | 0.021 | 0.020 | 0.019 | 0.000 | 0.030 | 0.150 |
| absent | informed | 0.883 | 0.087 | 0.017 | 0.014 | 0.000 | 0.059 | 0.150 |
| absent | unknown_noise | 0.769 | 0.148 | 0.044 | 0.039 | 0.000 | 0.116 | 0.137 |
| strong | weak | 0.000 | 0.852 | 0.003 | 0.145 | 0.764 | 1.991 | 0.150 |
| strong | informed | 0.000 | 0.910 | 0.002 | 0.088 | 0.676 | 1.905 | 0.150 |
| strong | unknown_noise | 0.000 | 0.937 | 0.002 | 0.061 | 0.618 | 1.853 | 0.180 |
| shifted | weak | 0.001 | 0.053 | 0.657 | 0.289 | 0.005 | 1.012 | 0.150 |
| shifted | informed | 0.001 | 0.167 | 0.606 | 0.226 | 0.005 | 1.019 | 0.150 |
| shifted | unknown_noise | 0.096 | 0.239 | 0.475 | 0.190 | 0.004 | 0.863 | 0.189 |
| mixed_off_grid | weak | 0.000 | 0.065 | 0.371 | 0.564 | 0.192 | 1.495 | 0.150 |
| mixed_off_grid | informed | 0.000 | 0.166 | 0.355 | 0.479 | 0.187 | 1.495 | 0.150 |
| mixed_off_grid | unknown_noise | 0.005 | 0.290 | 0.324 | 0.380 | 0.152 | 1.387 | 0.199 |

## Paired differences (informed minus reference)
Negative RMSE and NLPD favor informed. Bootstrap intervals conditional on the two training datasets.
| Scenario | Reference | Metric | Difference | 95% CI |
|---|---|---|---:|---|
| nominal | frozen | rmse | 0.00408 | [0.00222, 0.00611] |
| nominal | frozen | nlpd | 0.01743 | [0.01082, 0.02460] |
| nominal | white | rmse | -0.07272 | [-0.08073, -0.06437] |
| nominal | white | nlpd | -0.18621 | [-0.20208, -0.16921] |
| low_noise | frozen | rmse | 0.00276 | [0.00074, 0.00534] |
| low_noise | frozen | nlpd | 0.01421 | [0.00749, 0.02264] |
| low_noise | white | rmse | -0.09305 | [-0.10116, -0.08469] |
| low_noise | white | nlpd | -0.27008 | [-0.28684, -0.25079] |
| high_noise | frozen | rmse | 0.00540 | [0.00309, 0.00803] |
| high_noise | frozen | nlpd | 0.02101 | [0.01390, 0.02943] |
| high_noise | white | rmse | -0.04648 | [-0.05345, -0.03940] |
| high_noise | white | nlpd | -0.09827 | [-0.11217, -0.08352] |
| absent | frozen | rmse | -0.10612 | [-0.11613, -0.09549] |
| absent | frozen | nlpd | -0.50413 | [-0.53005, -0.47744] |
| absent | white | rmse | -0.07015 | [-0.07923, -0.06078] |
| absent | white | nlpd | -0.60596 | [-0.63234, -0.57917] |
| strong | frozen | rmse | -0.06460 | [-0.07586, -0.05418] |
| strong | frozen | nlpd | -0.40197 | [-0.44635, -0.35929] |
| strong | white | rmse | -0.27832 | [-0.29880, -0.25799] |
| strong | white | nlpd | -0.89376 | [-0.96388, -0.82469] |
| shifted | frozen | rmse | -0.12560 | [-0.13942, -0.11171] |
| shifted | frozen | nlpd | -0.38724 | [-0.43094, -0.33975] |
| shifted | white | rmse | -0.02813 | [-0.03626, -0.01937] |
| shifted | white | nlpd | -0.04208 | [-0.06490, -0.01618] |
| mixed_off_grid | frozen | rmse | -0.11010 | [-0.12483, -0.09552] |
| mixed_off_grid | frozen | nlpd | -0.65382 | [-0.71201, -0.59672] |
| mixed_off_grid | white | rmse | -0.05005 | [-0.06066, -0.03987] |
| mixed_off_grid | white | nlpd | -0.17621 | [-0.20474, -0.14986] |

## Interpretation
- With correct prior and known noise, frozen is slightly better than adaptive: nominal informed-minus-frozen RMSE +0.00408 [0.00222, 0.00611]. This is the cost of allowing additional covariance hypotheses.
- Without missing scales, the weak mixture approaches the oracle (0.2443 vs 0.2438 RMSE), mean absent probability 0.940. The informed prior assigns 0.883 to absence and overcovers mildly (91.69%).
- Strong discrepancy: weak mixture coverage 90.25%, up from 69.14% frozen. Mean total amplitude 1.991 versus true 2; informed estimates 1.905 and has coverage 89.01%. The training-informed prior shrinks toward the nominal model.
- Shifted band: weak RMSE 0.5464, better than white (0.5835) and frozen (0.6810). Mean probability of B is 0.657, not near certainty. Informed-minus-white RMSE -0.02813 [-0.03626, -0.01937]; informed also improves marginal NLPD. Weak is numerically more robust under this shift, but the logged selected paired intervals do not establish weak-vs-informed significance.
- Off-grid unequal band amplitudes: weak coverage 88.98%, RMSE 0.7272 versus frozen 0.8438. The result remains conditional on the candidate band support; the true band ratio is not in the model. Mean probability of the mixed state is only 0.564.
- Unknown noise: the inferred mean standard deviation is 0.107 at true 0.05, 0.163 at true 0.15, 0.243 at true 0.30. At shifted support, mean noise rises to 0.189 and B mass falls to 0.475; coverage 86.98%. This indicates incomplete identification of sensor noise versus unresolved energy even on the favorable discrete noise grid. Known-noise and unknown-noise scores are not equally informed.
- The 32-sensor shared bank (48 candidates) takes about 0.033 s per field/scenario; mixture scoring approximately 0.008–0.032 s depending on variant, on this CI runner. This is not a hardware-independent performance guarantee.
- All field models are synthetic and stationary. Incompressibility is analytically enforced in the structured mixture; no momentum equation or actual turbulence has been validated. Marginal coverage is not simultaneous field coverage. Two training replicates do not establish population-level hyperparameter robustness. Noise and candidate support are simplified. Do not equate this evidence with full Bayesian model adequacy.

## Decision
G2c synthetic qualification passes execution and numerical verification. Adaptive inference reduces the identified calibration failure in the specified candidate space; unknown noise and prior sensitivity remain genuine limitations. Move to [G3a dynamical verification](https://github.com/Open-Energy-Methods/FlowAssimilate/issues/6) instead of indefinitely tuning the stationary synthetic benchmark.
