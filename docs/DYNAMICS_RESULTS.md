# G3a — verified time-dependent Navier–Stokes benchmark

Source: [CI run 48821311919](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48821311919), scientific implementation commit `d3947cc4c829f50a985d730f18f50649457d3c9d`. The dynamics job passed, produced the full study JSON and five scientific plots in [artifact 16542456743](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48821311919/artifacts/16542456743). Python 3.10 and 3.12 both passed all 19 tests. The compact checked-in JSON preserves the measured CI log output; the full artifact includes the convergence traces, all forecast times, individual trajectories and example fields. Reproduce using [DYNAMICS_STUDY.md](DYNAMICS_STUDY.md). Runtime 26.78 s on this CI runner (solver verification, convergence and forecast experiment; excludes figure generation).

## Taylor–Green exact solution

| Grid | dt | Velocity RMS error | Vorticity RMS error | Relative energy error | Relative enstrophy error |
|---:|---:|---:|---:|---:|---:|
| 24 | 0.08 | 4.159e-7 | 1.765e-6 | 3.723e-6 | 3.723e-6 |
| 24 | 0.04 | 2.477e-8 | 1.051e-7 | 2.217e-7 | 2.217e-7 |
| 24 | 0.02 | 1.512e-9 | 6.413e-9 | 1.353e-8 | 1.353e-8 |
| 24 | 0.01 | 9.335e-11 | 3.960e-10 | 8.355e-10 | 8.355e-10 |
| 48 | 0.08 | 4.159e-7 | 1.765e-6 | 3.723e-6 | 3.723e-6 |
| 48 | 0.04 | 2.477e-8 | 1.051e-7 | 2.217e-7 | 2.217e-7 |
| 48 | 0.02 | 1.512e-9 | 6.413e-9 | 1.353e-8 | 1.353e-8 |
| 48 | 0.01 | 9.335e-11 | 3.960e-10 | 8.355e-10 | 8.355e-10 |

Observed time convergence orders: N=24: 4.0694, 4.0347, 4.0173; N=48: 4.0694, 4.0347, 4.0173. The analytic vortex has zero nonlinear advection. The independent small-grid direct nonwrapped Fourier convolution unit test, and the random multimode instantaneous conservation checks below, exercise nonlinear dynamics separately.

| Instantaneous check | Measured |
|---|---:|
| curl_relative | 7.832e-17 |
| divergence_rms | 7.011e-17 |
| zero_mode | 0.000e+0 |
| nonlinear_outside_mask | 0.000e+0 |
| nonlinear_energy_rate | -2.776e-17 |
| nonlinear_enstrophy_rate | -1.332e-15 |
| energy_budget_residual | -8.327e-17 |
| enstrophy_budget_residual | -1.776e-15 |
| initial_energy | 5.450e-1 |
| initial_enstrophy | 6.580e+0 |

## Grid and time convergence gate
Two separate convergence trajectories, final t=1:
- Maximum sampled velocity RMS disagreement N=96 vs N=144: 3.818e-4 (required <0.015).
- Maximum N=96 time-step refinement disagreement: 1.696e-7 (required <0.001).
- Gate: PASS.

These are finite-time, two-realization grid/time checks for this specific unforced 2D test problem. The truth is independently discretized, not an independent code or experimental dataset. Numerical agreement does not establish a general DNS qualification.

## Eight paired forecast trajectories
All velocity errors use vector RMS, not the componentwise RMSE from G2. Common evaluation sites are the 24² physical grid. Omitted-mode velocity RMS uses full-spectrum energy and is not necessarily orthogonal to the retained error on the sampled grid.

| Grid | Time | Sampled RMS | Resolved RMS | Omitted RMS | Persistence RMS |
|---:|---:|---:|---:|---:|---:|
| 24 | 0 | 0.300000 | 0.000000 | 0.300000 | 0.300000 |
| 24 | 0.5 | 0.188486 | 0.132317 | 0.133436 | 0.431794 |
| 24 | 1 | 0.154410 | 0.136891 | 0.070886 | 0.603471 |
| 48 | 0 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 48 | 0.5 | 0.027773 | 0.020161 | 0.019277 | 0.520706 |
| 48 | 1 | 0.021405 | 0.019481 | 0.009293 | 0.674662 |

![Forecast comparison](../results/dynamics_summary.svg)

Final paired coarse-minus-intermediate sampled RMS difference 0.133005, 95% trajectory bootstrap CI [0.126228, 0.139217]. The sample is small and the interval is conditional on the specified initial-state distribution.

| Grid | Time | Energy | Truth energy | Enstrophy | Truth enstrophy |
|---:|---:|---:|---:|---:|---:|
| 24 | 0 | 0.500000 | 0.545000 | 1.910752 | 6.845074 |
| 24 | 0.5 | 0.481788 | 0.498189 | 1.733089 | 3.190259 |
| 24 | 1 | 0.465342 | 0.473038 | 1.555994 | 2.052545 |
| 48 | 0 | 0.545000 | 0.545000 | 6.845074 | 6.845074 |
| 48 | 0.5 | 0.498115 | 0.498189 | 3.209596 | 3.190259 |
| 48 | 1 | 0.472775 | 0.473038 | 2.065355 | 2.052545 |

## Interpretation
- N=24 omits the entire initial high shell: velocity RMS error 0.30 at t=0 despite exact retained initial coefficients. Its final retained error is 0.13689; final omitted-mode RMS is 0.07089. Small scales dissipate but their prior nonlinear interactions affect larger scales. The coarse error is therefore not simply an instantaneous missing high-frequency field.
- N=48 retains the initial high shell. It still develops errors as nonlinear dynamics populate modes outside its cutoff. Its final RMS 0.021405 is substantially smaller than N=24's 0.154410; this compares different initial resolution as well as dynamical discretization.
- Both grids are much better than their projected-initial persistence controls by t=1. The perfect retained initial state is diagnostic privilege, not a sensor-derived initial estimate.
- At t=1, coarse energy is about 1.63% below full truth, while coarse enstrophy is about 24.2% below full truth. Near-agreement of energy is not a guarantee of correct vorticity or dynamics.
- The model is unforced, viscous, periodic 2D flow with fixed viscosity and zero mean. No actual 3D electrically charged turbulence, experimental flow, wall physics, or assimilation performance is validated.

## Decision
G3a verification passed for this numerical experiment. Next: [G3b sequential assimilation](https://github.com/Open-Energy-Methods/FlowAssimilate/issues/8). Use training-only initial and discrepancy priors, sparse observation operators and a coarse-grid ensemble filter. Do not initialize deployable filters from the exact true field.
