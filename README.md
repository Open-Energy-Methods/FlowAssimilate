# FlowAssimilate

Physics-constrained probabilistic reconstruction of velocity fields from sparse, noisy observations.

**Status:** development prototype, not a validated turbulence model. Initial benchmark is synthetic, steady, two-dimensional and periodic. No DNS, PIV, charge transport or experimental data are used yet. No affiliation with KTH or any other institution is implied.

## Question
Does enforcing incompressibility improve reconstruction and calibrated uncertainty compared with an otherwise matched unconstrained Gaussian prior? What happens when unresolved spatial scales violate the assumed prior?

## First benchmark
A finite Fourier streamfunction expansion induces a divergence-free Gaussian velocity field. Conditioning on noisy pointwise velocity measurements yields an exact linear Gaussian posterior. An independent-component baseline has identical component-wise prior covariance but removes cross-component coupling. A zero-observation prior mean is also reported. Both fitted models see identical sensor positions and observations. A second truth adds unresolved high-frequency modes. These are manufactured random fields, not Navier–Stokes solutions.

Run from the repository root:
```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m flowassimilate.benchmark --trials 100 --output results/baseline.json
```

Metrics: held-out velocity RMSE, marginal latent 90% interval coverage and width, Gaussian negative log predictive density, analytic divergence RMS of the posterior mean. Each trial draws an independent truth; nested sensor budgets and shared observations allow paired comparisons. No performance claim until results are generated and reviewed.

See [research plan](docs/RESEARCH_PLAN.md) and [consolidation](docs/CONSOLIDATION.md).

Related project: [ChargeFlowBayes](https://github.com/Open-Energy-Methods/ChargeFlowBayes), focused on inverse charge-transport parameters and experimental design, rather than velocity field reconstruction.

## G2b discrepancy study

[Protocol and reproduction](docs/DISCREPANCY_STUDY.md). Fit spectral and white residual amplitudes on independent sparse training realizations, freeze estimates, then compare five methods across six test scenarios and three sensor budgets. Full trial records and six figures are produced by CI. The oracle is a diagnostic only; the study includes spectral and amplitude shifts and reports failure cases.

### Verified G2b result

At 32 sensors, nominal 90% coverage improves from 43.64% (truncated) to 90.06% (learned spectral); RMSE drops from 0.698 to 0.516. Under shifted spectral support, the white residual outperforms the frozen spectral prior. See [verified results and limitations](docs/DISCREPANCY_RESULTS.md).

![Discrepancy results](results/discrepancy_32.svg)

[Full numerical outputs and six figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48815035308/artifacts/16536979909) (regenerable; temporary CI artifact).

## G2c adaptive multiband inference

[Fixed protocol and reproduction](docs/HIERARCHICAL_STUDY.md). Finite Gaussian mixture inference over missing-scale bands, amplitudes and sensor noise, using target-sensor evidence and independent training replicates. Exact marginal mixture scores, paired field-level comparisons and calibration plots. Synthetic only.

### Verified G2c results

At 32 sensors, the adaptive weak prior restores 90% coverage from 69.14% to 90.25% under doubled discrepancy, and reduces shifted-band RMSE from 0.681 to 0.546 (white residual: 0.584). In the nominal case, adaptation has a small accuracy cost. Unknown sensor noise is incompletely identified. See [verified numerical results and limitations](docs/HIERARCHICAL_RESULTS.md).

![Hierarchical results](results/hierarchical_32.svg)

[Full JSON and four scientific figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48817185427/artifacts/16539936680) (temporary, reproducible artifact).

## G3a time-dependent Navier–Stokes benchmark

[Solver formulation, verification gates and forecast protocol](docs/DYNAMICS_STUDY.md). Dealiased periodic 2D vorticity solver, Taylor–Green convergence, direct nonlinear convolution and budget checks, independent fine/coarse integrations. Synthetic unforced viscous flow; not experimental or three-dimensional turbulence validation. Sequential filtering is a separate G3b milestone.

### Verified G3a results

Taylor–Green observed RK4 order 4.017–4.069; 96-to-144-grid final RMS disagreement 0.000382. Across eight trajectories, final sampled velocity RMS is 0.1544 (N=24) and 0.0214 (N=48). The coarse model develops retained-mode errors from nonlinear interactions, not only omitted instantaneous scales. [Results and limitations](docs/DYNAMICS_RESULTS.md).

![Dynamics summary](results/dynamics_summary.svg)

[Full JSON and five scientific figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48821311919/artifacts/16542456743) (temporary, reproducible artifact).

## G3b sequential assimilation

[Fixed protocol](docs/SEQUENTIAL_STUDY.md). Deterministic ETKF on real, dealiased Fourier coordinates, training-only observation representativeness and process-error covariance, sparse-sensor initialization, open-loop/persistence/snapshot controls and ablations. Forecast and analysis scored separately at unobserved sites; synthetic numerical truth only.

### Verified G3b results — calibration failure

At 24 sensors, primary ETKF final RMSE 0.2962 vs open-loop 0.3930, but nominal 90% coverage drops to 49.13%. Static snapshot RMSE 0.2811 and coverage 89.24%; 96-member sensitivity RMSE 0.2479 and coverage 63.14%. Mathematical verification passed; sequential scientific calibration did not. [Numerical results and limitations](docs/SEQUENTIAL_RESULTS.md).

![Sequential results](results/sequential_summary.svg)

[Full JSON and six scientific figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48826807245/artifacts/16545246492) (temporary, reproducible artifact).

## G4a external flow qualification

[Qualification protocol](docs/EXTERNAL_DATA_QUALIFICATION.md). Pinned PDEInvBench training file, checksum verification, raw spectral/finite-difference diagnostics and schema audit; no external forecast or assimilation claim yet. This branch is based on G3b, independent of the G3c calibration experiment.

Actual upstream scalar vorticity layout confirmed by HDF5 inventory; see corrected qualification protocol and Poisson velocity reconstruction / training-only forward diagnostic.

### Measured G4a external qualification

Checksum verified, 192 × 64 × 64 × 64 × 1 scalar vorticity. Stored coordinates are nonuniform. At four stored intervals, nominal positive-sign interpretation gives relative raw vorticity error 0.001146 vs literal stored coordinates 0.009684 and persistence 0.142937. Four training trajectories only; metadata/license readiness remains open. [Results](docs/EXTERNAL_DATA_RESULTS.md).

![External coordinate diagnostic](results/external_coordinate_summary.svg)
