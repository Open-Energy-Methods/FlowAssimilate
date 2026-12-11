# G4a — measured external data qualification

Source: [successful coordinate-diagnostic workflow 48840374162](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48840374162), [JSON and figure artifact 16552987029](https://github.com/Open-Energy-Methods/FlowAssimilate/actions/runs/48840374162/artifacts/16552987029), implementation commit `fd9eb314809815e93972199ccf89feb59794ca9a`. Seven external audit tests passed. No raw fields or field images uploaded. Dataset license remains unconfirmed. This is training-file diagnosis, not independent test assimilation.

## Provenance and actual schema
- Source: PDEInvBench `navier-stokes-unforced-2d-64/train/107.hdf5`, revision `3cb36def0719747e97b915718b3b924347dc0a41`; downloaded 201,330,960 bytes, SHA256 `54c9ad350cbef87ceb5635ed2c5e20fb5bb87da65ddaa1ea13c5d4547e128d57` matched upstream.
- Root keys: solutions, t-coordinate, x-coordinate, y-coordinate. Shape [192,64,64,64,1], dtype float32. The published guide's group layout and velocity description did not match the actual file; upstream loader and vorticity residual confirm the scalar interpretation. First two downloads rejected the mismatched schema; the later uniform FFT audit also correctly blocked the nonuniform coordinates.
- Source code reference: https://github.com/ASK-Berkeley/PDEInvBench/blob/f7600b8575517996d47fa45226f868a03167027d/pdeinvbench/data/dataset.py and https://github.com/ASK-Berkeley/PDEInvBench/blob/f7600b8575517996d47fa45226f868a03167027d/pdeinvbench/losses/fluids.py (residual uses 0.8/Re; generation code not independently confirmed).

| Axis | First | Last | Min spacing | Max spacing | Uniform |
|---|---:|---:|---:|---:|---|
| x | 0.00007246 | 0.97296418 | 0.01506045 | 0.01590075 | no |
| y | 0.00007246 | 0.97296418 | 0.01506045 | 0.01590075 | no |
| t | 0.00000000 | 3.00000000 | 0.04761905 | 0.04761905 | yes |
Stored periodic wrap gap 0.02710829, while interior mean step 0.01544273. The uniform-grid pilot was blocked and its ordinary raw velocity diagnostics are empty. No actual measured velocity is stored.

## Competing coordinate/sign hypotheses
Four deterministic training trajectories, both signs, exact projected t=0 initialization and no fitting of viscosity to target frames. Nominal uniform coordinates and actual nonuniform coordinates both assume the guide's unit-period square. Separable Fourier fits retained modes including a constant, then the forecast removes the constant and applies strict de-aliasing. Unit-domain candidate nu=0.007476636; 2π-domain solver nu=0.295165739. Condition numbers: stored 1.5020, nominal 1.0000; neither fit is ill-conditioned by the predeclared threshold. Scores average relative raw-sample vorticity RMS errors over four trajectories (not independent held-out performance).

| Coordinates | Sign | Stored step | Elapsed | Fit residual | Projected residual | Forecast rel. RMSE | Persistence rel. RMSE | Resolved rel. error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stored_coordinates | 1 | 0 | 0.000000 | 0.002623 | 0.004845 | 0.004845 | 0.000000 | 0.000000 |
| stored_coordinates | 1 | 1 | 0.047619 | 0.001376 | 0.004042 | 0.006563 | 0.037123 | 0.005000 |
| stored_coordinates | 1 | 4 | 0.190476 | 0.001269 | 0.004285 | 0.009684 | 0.142937 | 0.008626 |
| stored_coordinates | -1 | 0 | 0.000000 | 0.002623 | 0.004845 | 0.004845 | 0.000000 | 0.000000 |
| stored_coordinates | -1 | 1 | 0.047619 | 0.001376 | 0.004042 | 0.028362 | 0.037123 | 0.028135 |
| stored_coordinates | -1 | 4 | 0.190476 | 0.001269 | 0.004285 | 0.092142 | 0.142937 | 0.092444 |
| nominal_uniform | 1 | 0 | 0.000000 | 0.002156 | 0.002158 | 0.002158 | 0.000000 | 0.000000 |
| nominal_uniform | 1 | 1 | 0.047619 | 0.000386 | 0.000399 | 0.000532 | 0.037123 | 0.000349 |
| nominal_uniform | 1 | 4 | 0.190476 | 0.000365 | 0.000375 | 0.001146 | 0.142937 | 0.001080 |
| nominal_uniform | -1 | 0 | 0.000000 | 0.002156 | 0.002158 | 0.002158 | 0.000000 | 0.000000 |
| nominal_uniform | -1 | 1 | 0.047619 | 0.000386 | 0.000399 | 0.027533 | 0.037123 | 0.027530 |
| nominal_uniform | -1 | 4 | 0.190476 | 0.000365 | 0.000375 | 0.091523 | 0.142937 | 0.091523 |

![Coordinate hypothesis diagnostic](../results/external_coordinate_summary.svg)

At elapsed 0.190476, positive-sign nominal error 0.001146 (0.115%), positive-sign stored-coordinates error 0.009684 (0.968%), negative-sign nominal error 0.091523 (9.15%) and persistence 0.142937 (14.29%). Nominal positive-sign error is ~8.45 times lower than literal stored-coordinate positive-sign error. Nominal t=0 projected residual 0.002158 vs stored 0.004845; neither fit simply reproduces raw data exactly. The coordinate metadata may be inconsistent with the sampled solution, but this training-only diagnostic cannot prove the true physical coordinates. The fitted constant differs across hypotheses; observed raw sample mean is not necessarily a spatial mean for a nonuniform grid. Zero mean velocity is an explicit assumption, not observable from scalar vorticity. Inferred energy/enstrophy are for projected vorticity, not independent reference velocity. No external test or OOD files accessed. No claims of physical units verification, DNS convergence or real flow validation.

## Gate
Schema and provenance: PASS. Coordinate-aware diagnostic execution: PASS. External forecast/assimilation readiness: **OPEN/BLOCKED** pending independent confirmation of physical sampling convention, source generation and viscosity, dataset license, and resolution qualification. The next step is to resolve metadata with upstream or use an alternative licensed dataset, verify a separate training/validation parameter and high-resolution counterpart, then lock a convention and use official held-out split. Do not select conventions or parameters on official test truth.
