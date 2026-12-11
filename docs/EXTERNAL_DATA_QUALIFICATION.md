# G4a — external numerical flow qualification

## Provenance and scope
PDEInvBench, unforced 2D NS, published training split. Dataset revision 3cb36def0719747e97b915718b3b924347dc0a41, file navier-stokes-unforced-2d-64/train/107.hdf5, expected SHA256 54c9ad350cbef87ceb5635ed2c5e20fb5bb87da65ddaa1ea13c5d4547e128d57, copied from upstream file metadata. See https://huggingface.co/datasets/DabbyOWL/PDE_Inverse_Problem_Benchmarking/blob/main/navier-stokes-unforced-2d-64/train/107.hdf5 and https://github.com/ASK-Berkeley/PDEInvBench/blob/main/DATA_GUIDE.md. The guide describes a unit square, velocity components, Reynolds-number filenames, and 256-grid simulation followed by a 64-grid release. Temporal prose is ambiguous; use stored coordinates. Dataset-specific license not confirmed; no raw data, individual field arrays, or derived field images redistributed. Audit only public training file, aggregate diagnostics. Do not equate public access with permission for redistribution or publication of trained models.

## Qualification
Download the revision-pinned file to a temporary directory, verify full SHA256, inspect every trajectory shape/dtype and grid/time coordinates. Deterministic evenly spaced sample of up to eight trajectory IDs, five stored times each. Compute raw kinetic energy, vorticity enstrophy, mean velocity, spectral and second-order centered finite-difference divergence, normalized divergence relative to gradient RMS, longitudinal energy fraction, Nyquist energy and energy outside strict two-thirds rectangular cutoff. Fourier Nyquist derivative is zero for real fields; separately report Nyquist energy. Only compute periodic diagnostics when uniform endpoint-exclusive unit-period coordinates are consistent with the guide. Compare two axis hypotheses, not silently choose, and preserve raw input. Component swap is equivalent to spatial transpose for the square grid for divergence magnitudes, but does not establish physical handedness. No projection, normalization or viscosity inferred from filename. Gate external forecasting closed until independently confirmed axes, physical units/time and Re-to-viscosity relation, mean flow handling, resolution qualification and licensing. A low-resolution release is not necessarily DNS. Report all diagnostics even when gates fail.

## Reproduction
```sh
python -m pip install -e ".[external,test]"
python -m pytest -q
curl --fail --location --retry 2 -o /tmp/pdeinv107.hdf5 https://huggingface.co/datasets/DabbyOWL/PDE_Inverse_Problem_Benchmarking/resolve/3cb36def0719747e97b915718b3b924347dc0a41/navier-stokes-unforced-2d-64/train/107.hdf5
python -m flowassimilate.external_audit /tmp/pdeinv107.hdf5 --output results/external_audit.json
python scripts/plot_external_audit.py results/external_audit.json results/external_figures
rm /tmp/pdeinv107.hdf5
```
Only metadata and scalar diagnostics uploaded, no underlying dataset or reconstructed fields. Dedicated workflow executes one pinned file audit; earlier G3c calibration remains independent. This is data qualification, not external assimilation validation.
