# G2b results: learned discrepancy and distribution shift

Verified run [48815035308](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48815035308), commit `3ef0c7e8aa7c6faffbac3f2d1f0f51e12a4a119c`. 10 tests passed on Python 3.12; Python 3.10, original full benchmark and independent audit also passed. Full 9,000 evaluations and six PNG figures uploaded to [artifact 16536979909](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48815035308/artifacts/16536979909) (expires 2027-03-11; regenerate via the documented commands). Numerical values in this document and the committed summary come from the run's actual logged output. 

Training: 64 independent fields, 32 sensors each. Spectral amplitude = 1, white latent residual standard deviation = 0.375. The spectral fit equals the manufactured true amplitude at the selected grid resolution; this is not evidence that the spectrum can be discovered from real data. Inference uses the correct low band and the hypothesized high band; only amplitude is estimated. Hyperparameter uncertainty is not propagated.

## 32-sensor results
| Scenario | Model | RMSE | 90% coverage | Width | NLPD | Divergence RMS |
|---|---|---:|---:|---:|---:|---:|
| in_distribution | truncated | 0.698 | 43.64% | 0.769 | 4.037 | 0.00e+0 |
| in_distribution | independent | 0.749 | 60.91% | 1.271 | 1.990 | 7.19e+0 |
| in_distribution | white_residual | 0.592 | 89.23% | 1.868 | 0.868 | N/A |
| in_distribution | spectral_learned | 0.516 | 90.06% | 1.637 | 0.664 | 1.97e-16 |
| in_distribution | oracle | 0.516 | 90.06% | 1.637 | 0.664 | 1.97e-16 |
| low_noise | truncated | 0.940 | 16.20% | 0.349 | 36.682 | 0.00e+0 |
| low_noise | independent | 0.909 | 43.57% | 1.031 | 5.700 | 1.05e+1 |
| low_noise | white_residual | 0.583 | 89.11% | 1.832 | 0.851 | N/A |
| low_noise | spectral_learned | 0.485 | 90.31% | 1.522 | 0.558 | 2.24e-16 |
| low_noise | oracle | 0.485 | 90.31% | 1.522 | 0.558 | 2.24e-16 |
| high_noise | truncated | 0.652 | 64.31% | 1.174 | 1.540 | 0.00e+0 |
| high_noise | independent | 0.717 | 72.82% | 1.558 | 1.296 | 5.79e+0 |
| high_noise | white_residual | 0.619 | 89.38% | 1.969 | 0.917 | N/A |
| high_noise | spectral_learned | 0.571 | 89.89% | 1.831 | 0.804 | 1.64e-16 |
| high_noise | oracle | 0.571 | 89.89% | 1.831 | 0.804 | 1.64e-16 |
| no_discrepancy | truncated | 0.246 | 90.17% | 0.769 | -0.110 | 0.00e+0 |
| no_discrepancy | independent | 0.407 | 90.20% | 1.271 | 0.370 | 4.28e+0 |
| no_discrepancy | white_residual | 0.311 | 99.54% | 1.868 | 0.482 | N/A |
| no_discrepancy | spectral_learned | 0.343 | 98.60% | 1.637 | 0.384 | 1.23e-16 |
| no_discrepancy | oracle | 0.246 | 90.17% | 0.769 | -0.110 | 0.00e+0 |
| strong_discrepancy | truncated | 1.327 | 24.21% | 0.769 | 16.436 | 0.00e+0 |
| strong_discrepancy | independent | 1.322 | 38.47% | 1.271 | 6.863 | 1.23e+1 |
| strong_discrepancy | white_residual | 1.048 | 64.81% | 1.868 | 2.021 | N/A |
| strong_discrepancy | spectral_learned | 0.839 | 68.68% | 1.637 | 1.500 | 3.35e-16 |
| strong_discrepancy | oracle | 0.757 | 90.52% | 2.432 | 1.055 | 5.05e-16 |
| shifted_band | truncated | 0.683 | 42.31% | 0.769 | 4.199 | 0.00e+0 |
| shifted_band | independent | 0.744 | 59.43% | 1.271 | 2.225 | 7.34e+0 |
| shifted_band | white_residual | 0.582 | 89.49% | 1.868 | 0.860 | N/A |
| shifted_band | spectral_learned | 0.674 | 76.48% | 1.637 | 1.200 | 2.56e-16 |
| shifted_band | oracle | 0.531 | 90.26% | 1.729 | 0.745 | 1.54e-16 |

![Coverage and RMSE at 32 sensors](../results/discrepancy_32.svg)

## Paired comparisons
Learned spectral minus truncated, 2,000 trial-level bootstrap draws. Negative RMSE and NLPD differences favor learned.
| Scenario | Metric | Difference | 95% CI |
|---|---|---:|---|
| in_distribution | rmse | -0.1816 | [-0.1994, -0.1636] |
| in_distribution | nlpd | -3.3721 | [-3.6041, -3.1478] |
| low_noise | rmse | -0.4553 | [-0.5085, -0.4028] |
| low_noise | nlpd | -36.1248 | [-38.9335, -33.4004] |
| high_noise | rmse | -0.0807 | [-0.0908, -0.0710] |
| high_noise | nlpd | -0.7366 | [-0.7980, -0.6772] |
| no_discrepancy | rmse | 0.0974 | [0.0885, 0.1065] |
| no_discrepancy | nlpd | 0.4947 | [0.4705, 0.5192] |
| strong_discrepancy | rmse | -0.4881 | [-0.5233, -0.4538] |
| strong_discrepancy | nlpd | -14.9362 | [-15.8083, -14.1018] |
| shifted_band | rmse | -0.0097 | [-0.0207, 0.0018] |
| shifted_band | nlpd | -2.9989 | [-3.1550, -2.8413] |

## Conclusions and negative results
- Nominal: RMSE drops 26.0% relative to truncated and 12.8% relative to white residual; coverage reaches 90.06% and intervals are 12.3% narrower than white. Learned equals the oracle only because fitted amplitude and support match truth. The intervals are marginal, not simultaneous.
- Lower noise worsens truncated reconstruction (RMSE 0.940 versus 0.698 nominal), with 16.2% coverage. Inference overfits observations whose physical content the prior cannot represent.
- Absent discrepancy: the learned model overcovers (98.60%) and increases RMSE relative to the correct truncated prior (0.343 vs 0.246). This is a genuine cost of a frozen residual.
- Double amplitude: coverage remains deficient (68.68%); the oracle reaches 90.52%. 
- Shifted band: white residual outperforms spectral (RMSE 0.582 vs 0.674, coverage 89.49% vs 76.48%). The paired RMSE difference versus truncated includes zero. A fixed physics-compatible spectral prior is not universally robust.
- All structured incompressible posterior means satisfy analytic divergence to roundoff. White residual is a spatially independent grid process and has no well-defined continuous divergence.
- These intervals are conditional on one fitted training dataset. Independent training replications, adaptive multiband covariance and posterior hyperparameter uncertainty are future work. The true sensor noise is supplied in all tests. These are stationary manufactured fields, not momentum-equation solutions or turbulence validation.

## Reproduction
See [protocol](DISCREPANCY_STUDY.md). Raw metrics and all 4/12/32-sensor results are generated by the deterministic experiment; the artifact contains the full JSON and six plots. The compact checked-in JSON preserves the 32-sensor output and paired results after artifact expiration.
