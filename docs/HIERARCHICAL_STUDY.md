# G2c — adaptive multiband hierarchical discrepancy

## Research question and fixed protocol
Can target-sensor evidence distinguish missing-scale amplitude and spectral support, and improve marginal predictive calibration without target truth? Use the same periodic synthetic low-band geometry as G2b, two disjoint high bands (4–5 and 6–7, equal prior expected energy), and an equal-energy mixed band. One absent-discrepancy state plus 15 positive states (three band classes times five amplitudes 0.5, 1, 1.5, 2, 3). The weak prior puts one quarter on each class and uniform amplitude within nonzero classes. The informed prior is a predeclared 50:50 mixture of weak prior and A-band amplitude weights from a Gaussian centered on the independently fitted training amplitude, width 0.5. This is a heuristic training-informed prior, not a population hierarchical fit. No held-out truth used for model selection.

Two independent training replicates (48 sparse fields each), 40 independent test draws per replicate, same observations across models, nested budgets 4/12/32 two-component sensors. Seven scenarios: nominal, low/high known sensor noise, absent discrepancy, doubled amplitude, shifted band, and off-grid unequal mixed-band amplitudes (0.8, 1.2). For unknown noise, at largest budget only, use uniform prior over noise standard deviations 0.05, 0.15, 0.30; exact true noise is in the candidate grid, so this is not general noise identification. Compare against original truncated, frozen fitted spectral, fitted white latent residual, and oracle supplied with true spectral covariance and noise. Known-noise and unknown-noise scores are not equally informed; report separately. All models see the same test sensors.

## Mathematics
Each candidate defines a covariance K = K_L + a^2 K_A + b^2 K_B. Sensor covariance is K_oo + sigma^2 I. Posterior class weights use Gaussian marginal likelihood, normalized with log-sum-exp. The posterior is a finite mixture of Gaussian fields; all structured components and their mixture draws obey incompressibility analytically. Mixture marginal density uses log-sum-exp, and interval coverage uses the exact mixture CDF at the truth (equivalent to equal-tailed intervals). Width uses numerical CDF inversion by 24 bisection steps with a bracket of component means plus/minus ten standard deviations. No Gaussian moment approximation for scores. White residual is not a continuous differentiable field. No numerical divergence score is claimed for the mixture; analytical constraint follows from the basis.

Report trial-level RMSE, marginal latent NLPD, coverage 50/80/90/95%, 90% interval width, posterior mass by class, mean total amplitude, probability of amplitude >=2, noise mean and entropy. Paired bootstrap resamples whole test fields within training replicate (2,000 resamples); conditional on two training fits, not a population estimate of training variability. Runtime includes shared bank cost (known-noise slices at largest budget reuse unknown-noise bank) and per-method scoring; not an isolated performance comparison.

## Reproduce
```sh
python -m pip install -e ".[test]"
python -m pip install matplotlib
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python -m flowassimilate.hierarchical --train 48 --trials 40 --repeats 2 --output results/hierarchical.json
python scripts/plot_hierarchical.py results/hierarchical.json results/hierarchical_figures
```
The fixed candidate family is deliberately small; exact inference is only conditional on this discrete model space. Off-grid mixed case tests an imperfect covariance. No real turbulence, momentum dynamics, experimental validation, or generalization to arbitrary spectra. Next milestone: dynamical Navier–Stokes verification with independent truth integration and sequential assimilation.
