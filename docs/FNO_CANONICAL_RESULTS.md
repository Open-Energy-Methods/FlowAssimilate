# G4b — canonical FNO external assimilation results

Source: [workflow 48852159601](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48852159601), [raw JSON and figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48852159601/artifacts/16559850193), implementation commit `9cc5190a49cf749b65abafab429ebf20b58cfb04`. All eight regression jobs in run 48852159201 passed. Both Python versions passed 33 tests. Canonical run took 246.95 seconds (qualification and assimilation, excludes plotting). Protocol: [FNO_EXTERNAL_STUDY.md](FNO_EXTERNAL_STUDY.md). Compact JSON preserves the measured CI log subset.

## Data provenance and physics
Archive revision `4ca64e37d8534c9ba51948d0728ad43786335dc1`, SHA256 `b4995d0180ec15f06878e17527fd3e08a8f504bbc059ee025caffad11a9a82c0`, 412877192 bytes, float32 shape [1200,64,64,20]. Time vector 1..20, interval 1. MIT per mirror dataset card; independent original-author authentication not established. The first six frames of four compared training rows match the repack exactly (relative L2 and maximum absolute difference zero); this does not prove entire-file equivalence. The canonical viscosity 1e-5 differs from the repack's 1e-3 label. Fixed positive sign and sinusoidal forcing, no test fitting. Eight previously unused training trajectories, three one-step intervals each, 24 confirmation records.

| Gate | Measured | Limit |
|---|---:|---:|
| Maximum raw forward relative error | 0.008412517709548126 | .05 |
| Maximum projection fraction | 0.007469863636092938 | .05 |
| Maximum mean fraction | 0.000021432711669147628 | .01 |
| Maximum temporal refinement disagreement | 5.2961417746597984e-11 | .005 |
| Maximum spatial refinement disagreement | 0.011696364970986004 | .02 |
| Every interval beats persistence | true | true |
| Distinct fixed step sizes | true | true |

Physical gate PASS. This is a limited same-code refinement comparison, not independent DNS convergence. The archived repack failures remain valid. Physics lock `08e83df0b70f1424ac58561ef17a4ae417ce249c8616b141a1c077f51cc7f8d6`; assimilation lock `903eed7c42e654520a1c69f69f98903af45f518195d31eb890984b89fa1b5bd7`. Training velocity component RMS 0.23211297779157425; instrument noise std 0.03481694666873614, both in solver units. Training/validation/test row IDs fixed before scoring; all rows decoded from MAT in memory, but held-out values not used until after the gate and lock.

## Final held-out analysis
| Sites | Model | Full RMSE | Resolved RMSE | Normalized RMSE | Full coverage | Resolved coverage | Full NLPD | Scalar observations |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | enkf | 0.03592 | 0.03567 | 0.15477 | 78.91% | 78.94% | -1.84332 | 96 |
| 8 | hybrid | 0.03116 | 0.03086 | 0.13424 | 93.74% | 93.95% | -2.06941 | 96 |
| 8 | open_loop | 0.06935 | 0.06922 | 0.29876 | 76.82% | 76.71% | -1.13147 | 16 |
| 8 | persistence | 0.26871 | 0.26870 | 1.15769 | 15.53% | 15.43% | 16.19271 | 16 |
| 8 | snapshot | 0.05643 | 0.05627 | 0.24311 | 88.15% | 88.21% | -1.47831 | 16 |
| 24 | enkf | 0.01995 | 0.01947 | 0.08597 | 77.15% | 76.62% | -2.37906 | 288 |
| 24 | hybrid | 0.01846 | 0.01793 | 0.07955 | 93.89% | 94.11% | -2.56032 | 288 |
| 24 | open_loop | 0.03689 | 0.03664 | 0.15894 | 81.16% | 81.11% | -1.82151 | 48 |
| 24 | persistence | 0.26269 | 0.26267 | 1.13172 | 9.06% | 8.93% | 46.39430 | 48 |
| 24 | snapshot | 0.03538 | 0.03511 | 0.15243 | 86.04% | 86.08% | -1.92655 | 48 |

![External assimilation results](../results/fno_canonical_summary.svg)

## Paired final contrasts
Hybrid minus reference; negative differences favor hybrid. 2,000 resamples of 24 independent held-out row IDs, pointwise intervals conditional on one training set.
| Sites | Reference | Metric | Difference | 95% CI |
|---:|---|---|---:|---|
| 8 | enkf | full_rmse | -0.004764 | [-0.007770, -0.001921] |
| 8 | enkf | full_nlpd | -0.226085 | [-0.350566, -0.107622] |
| 8 | snapshot | full_rmse | -0.025268 | [-0.030784, -0.020473] |
| 8 | snapshot | full_nlpd | -0.591096 | [-0.708982, -0.485922] |
| 8 | open_loop | full_rmse | -0.038187 | [-0.045994, -0.030088] |
| 8 | open_loop | full_nlpd | -0.937939 | [-1.130774, -0.743426] |
| 8 | persistence | full_rmse | -0.237555 | [-0.245255, -0.230282] |
| 8 | persistence | full_nlpd | -18.262120 | [-19.190595, -17.377817] |
| 24 | enkf | full_rmse | -0.001491 | [-0.003057, -0.000095] |
| 24 | enkf | full_nlpd | -0.181267 | [-0.296411, -0.080307] |
| 24 | snapshot | full_rmse | -0.016918 | [-0.018887, -0.015067] |
| 24 | snapshot | full_nlpd | -0.633779 | [-0.699721, -0.574282] |
| 24 | open_loop | full_rmse | -0.018428 | [-0.022464, -0.014856] |
| 24 | open_loop | full_nlpd | -0.738812 | [-0.906973, -0.591069] |
| 24 | persistence | full_rmse | -0.244224 | [-0.248312, -0.240053] |
| 24 | persistence | full_nlpd | -48.954621 | [-50.572813, -47.222139] |

## Scientific decision
PASS of predeclared final-analysis gate at 24 sites: full/resolved coverage 93.89%/94.11%; final RMSE .01846 versus .03538 snapshot, .03689 open loop and .01995 ETKF64. Final full NLPD -2.5603, paired improvement vs snapshot -0.63378 [-0.69972,-0.57428]. Hybrid settings alpha=.025 and gamma=1 transferred unchanged; all priors, noise scales and bias/Q/R estimated anew from external training. The snapshot sees 48 scalar measurements, versus 288 accumulated for sequential filtering. At eight sites, final full/resolved coverage 93.74%/93.95%. However final pre-update 24-site full/resolved coverage 99.08%/99.18%, indicating overdispersion before the last update; at eight sites forecast full/resolved coverage 95.42%/95.50%. The acceptance gate was final analysis, not forecast. Do not claim universally calibrated forecasting. Reference velocity is reconstructed from scalar vorticity, assumes zero mean, and is not measured velocity. The sample is 24 of the last 200 archive rows, not the entire benchmark test set; no independent experimental data or 3D turbulence. Numerical prediction is in mapped 2pi-domain units. Future work: fresh-row robustness with observation outages, longer forecast horizons and independent noise shifts; no retuning on these inspected test rows.

## Independent archived-record audit

[Workflow 48952300425](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48952300425) passed using a standalone script that does not import FlowAssimilate. It downloaded the original run artifact and recomputed the two manifest hashes, all 24 physical qualification records' gate summaries, all 3,600 validation/test records' information-budget and consistency checks, all 200 summary rows (including trajectory-bootstrap intervals), 32 paired contrasts, and the final acceptance gate. The audit also independently confirmed final forecast overdispersion: test 99.08%, validation 99.48%. [Audit JSON](../results/fno_arithmetic_audit.json). Arithmetic/protocol verification is not independent physical simulation or proof of external data custody. Next milestone: [G4c forecast calibration and outages, #15](https://github.com/Open-Energy-Methods/FlowAssimilate/issues/15).
