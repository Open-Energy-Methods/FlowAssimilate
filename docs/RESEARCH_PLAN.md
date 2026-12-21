# Research plan

## Scope and gates
- G0: define assumptions, data provenance, research questions and baselines.
- G1: verify periodic basis, analytic incompressibility, posterior against independent observation-space formula; execute tests.
- G2: run a paired 100-trial matched and unresolved-scale benchmark; inspect RMSE, latent marginal coverage, interval width, negative log predictive density and divergence. Report paired trial bootstrap intervals. No claim of superiority until reviewed.
- G3: add a genuine time-dependent simulation (Taylor–Green vortex verification, then forced 2D Navier–Stokes), compare open-loop forecast with sequential filtering; separate integration, observation and model errors.
- G4: qualify a published DNS or experimental dataset. Document licence, units, grid, boundary conditions and split by realization/time block before fitting. Candidate: open turbulent channel data, subject to access and provenance.
- G5: compare POD/GP and learned priors with physically consistent baselines; assess calibration, spatially held-out predictions and out-of-distribution degradation.
- G6: add discrepancy-aware inference and equal-budget sensor design, then investigate coupling with charge transport. Generative methods are optional and must outperform meaningful baselines on proper scores.

## Initial mathematical model
On the unit periodic square, velocity is a transverse Fourier expansion with independent standard normal latent weights. Each mode has amplitude proportional to |k|^-1.5 (a declared synthetic prior, not a fitted turbulence spectrum). For observations y = H a + e, e ~ N(0, sigma^2 I), posterior precision is I + H^T H/sigma^2 and posterior mean solves the corresponding linear system. The constrained basis enforces divergence-free velocity for every posterior draw, not only the mean. The independent-component comparator preserves each component's marginal prior covariance but removes cross-component coupling. Neither imposes momentum dynamics.

## Protocol
24 x 24 dimensionless grid; cutoff 3; 4, 12, 32 two-component point sensors; noise standard deviation 0.15; 100 trials with seed 20261211. Matched and unresolved-mode truth share low modes and observation noise; high modes extend cutoff to 5. All non-sensor grid sites are held out. Report marginal (not simultaneous) latent intervals. Aggregate within trial before comparing independent trials. No hyperparameter fitting or experimental validation in this milestone.

## Release gate
A reviewed test run, committed benchmark outputs with environment information, a clear account of failure cases and limitations, and reproducible plots are required before tagging v0.1.0. No claim of turbulent-flow validation at G2.
