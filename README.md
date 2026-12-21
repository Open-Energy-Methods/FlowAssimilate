# FlowAssimilate

Physics-constrained probabilistic reconstruction of velocity fields from sparse, noisy observations.

**Status:** independent development prototype; synthetic periodic fields, verified two-dimensional Navier–Stokes dynamics and external simulated forced-flow benchmarks. No experimental velocity, transformer-oil or charge-transport validation; no institutional affiliation is implied. This consolidation candidate preserves the verified research lineage and limitations.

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

Metrics: held-out velocity RMSE, marginal latent 90% interval coverage and width, Gaussian negative log predictive density, analytic divergence RMS of the posterior mean. Each trial draws an independent truth; nested sensor budgets and shared observations allow paired comparisons. The first study and later stages are documented below.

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

## G3c calibration repair

[Predeclared protocol](docs/CALIBRATION_STUDY.md). Full-rank deterministic simplex Gaussian moment filter, hybrid dynamic/spectral covariance, eight validation candidates and a locked fresh test across 8/24 sensor budgets. Separate training, validation and test trajectories; explicit coverage and predictive-density gates. No performance claim until measured.

### Verified G3c results — scientific gate passed

Locked alpha=0.025, Q multiplier=1. On 24 fresh trajectories at 24 sensors, hybrid RMSE 0.2051, full/resolved coverage 89.49%/89.53%, final NLPD −0.228; ETKF64 RMSE 0.3025 / coverage 47.66%, snapshot 0.2789 / 89.36%. All predeclared gates pass. [Measured results](docs/CALIBRATION_RESULTS.md).

![Calibration repair](results/calibration_summary.svg)

[Full JSON, lock and six figures](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48837676306/artifacts/16553287462).

## G4b external forced-flow benchmark

[Fixed physical qualification and held-out protocol](docs/FNO_EXTERNAL_STUDY.md). MIT-licensed FNO-format third-party repack; checksum-pinned Parquet, forced solver and training-only forward gate before locked external assimilation. No external performance claim until measured.

Fixed-hypothesis qualification failed (run 48850952073, max forecast error 16.22%); a separate training-only convention screen and locked eight-row confirmation are implemented, preserving the original negative result. No external test scoring unless confirmation passes.

The repack convention confirmation also failed (max error 11.08%, genuine temporal refinement 1.48e-12). A separate canonical FNO 1e-5 MATLAB mirror with stored time coordinates is pinned for a fixed source-grounded check; no test tuning.

### Canonical FNO external result: final-analysis gate passed

Canonical 1e-5 mirror physical max forward error 0.841%; 24 external held-out rows, 24 sites: hybrid RMSE 0.01846, full/resolved coverage 93.89%/94.11%, paired improvements over ETKF, snapshot and open loop. Final pre-update coverage 99.08% (overdispersed); no claim of general forecast calibration. [Measured results](docs/FNO_CANONICAL_RESULTS.md).

![Canonical FNO results](results/fno_canonical_summary.svg)

## G4c forecast and sensor robustness

[Predeclared study](docs/ROBUSTNESS_STUDY.md). Twenty external frames, fresh validation and held-out trajectories, nominal/outage/known and unknown noise shifts, separate forecast and actual analysis scores, validation-locked covariance repair. No performance claim until measured.

### Completed G4c result

The recovered scientific run and arithmetic audit passed all declared gates (24 held-out numerical trajectories). At 24 sites, nominal forecast RMSE is 0.04590 versus 0.04858 frozen, while outage forecast RMSE is 0.05371 versus 0.05200 frozen. The calibration benefit is not a universal point-estimate improvement. [Results and compact archive](docs/G4C_RESULTS.md) · [Road to v0.5.0](docs/V05_ROADMAP.md). Full raw artifact archiving and consolidation review remain outstanding.
