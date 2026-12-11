# G2b: unresolved-scale uncertainty

## Frozen protocol
Training: 64 independent synthetic fields, 32 randomly selected two-component sensors per field, known observation noise 0.15. Only sparse training observations enter the pooled Gaussian marginal likelihood. Fit high-band amplitude on a 101-point grid from 0 to 2.5, or scalar white latent-residual standard deviation on a separate 101-point grid from 0 to 1.5. Freeze both before test evaluation. No test truth or test likelihood used in fitting. Empirical Bayes point estimates; hyperparameter uncertainty is not propagated.

Test: 100 independent draws per scenario with shared low-mode coefficients, sensor locations and noise across models and nested sensor budgets 4/12/32. Train/test/bootstrap streams independent. Six scenarios: same distribution, observation noise 0.05 and 0.30 (known to inference), absent discrepancy, doubled discrepancy, and frequency band 6–7 replacing 4–5 with equal prior expected energy. Oracle gets true spectral support and amplitude, for diagnosis only. All other models use fixed priors. No hyperparameter selection on test metrics.

## Baselines
Truncated divergence-free prior; independent-component low-band comparator; learned white *latent* residual (adds to observation and test covariance, not just sensor noise); learned divergence-free spectral residual; oracle. White residual has no continuous divergence; its divergence metric is null, not zero. White residual test predictions include unresolved residual variance. All predictors use the same observations and score only unobserved scalar velocity components. The smooth component of the white model is shown in field mean images.

## Metrics
Trial-level RMSE, marginal latent Gaussian negative log predictive density, interval width, coverage at 50/80/90/95%, analytic divergence RMS of posterior mean where defined. 2,000 paired bootstrap resamples of independent test fields (not grid cells); intervals pointwise, not simultaneous. The bootstrap is conditional on the single fitted training set. Report shifts and negative results, not just nominal coverage. Calibration is marginal, not simultaneous field coverage. Spatially white baseline is grid-dependent. Sensor noise known in all scenarios; uncertainty in it remains open.

## Reproduction
```sh
python -m pip install -e ".[test]"
python -m pip install matplotlib
python -m pytest -q
python -m flowassimilate.discrepancy --train 64 --trials 100 --output results/discrepancy.json
python scripts/plot_discrepancy.py results/discrepancy.json results/figures
```

All raw per-trial metrics, paired intervals, training likelihood curves and fixed example fields are written to JSON. CI publishes the figures and JSON as artifacts. The original manufactured-field benchmark is separately preserved. No turbulence or experimental validation is claimed. Next gates: replicate across training sets; infer discrepancy from target sensors with explicit hyperparameter uncertainty; then time-dependent Navier–Stokes verification.
