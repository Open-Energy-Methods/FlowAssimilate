# Prospective geometry qualification
Source run 50885599120, artifact 17474678590, SHA256 9437648ecaa35f11f3fd9a0e67de38026fcd38696af26823a4778376bc44e57e.
12 trajectories (1048–1059), four layouts, three noise families, two budgets, three methods. 864 trajectory-method evaluations, 33696 raw records, 2808 time summaries. Independently checked unique keys, dimensions, scalar measurement accounting, 64584 aggregate means (relative tolerance 1e-12, absolute 1e-14). Individual file SHA256:
- protocol.json b138b399f04486f94a3358e7ac9d994ea3758bbd8d790e70e81f3a954b9f9727
- records.json 4e435aa1f622acce8b825e91a50f1b9073a5177b35a8949c461a10b02c745d40
- summary.json 58e5896de6dc55b6371ca3dbadba5b83bea1f9bcede2f354b0abb1fd0af8605d

## Late forecasts (frames 6–19), selected model, 24 sites
| Geometry | Noise | Full RMSE | Full NLPD | Full marginal 90% coverage |
|---|---|---:|---:|---:|
| uniform | gaussian | .043695 | -1.862401 | .883236 |
| random | gaussian | .045385 | -1.822860 | .877566 |
| clustered | gaussian | .059576 | -1.494621 | .878207 |
| blind_region | gaussian | .060764 | -1.487255 | .869586 |
| uniform | correlated | .042759 | -1.896172 | .892601 |
| random | correlated | .045572 | -1.817223 | .875770 |
| clustered | correlated | .064821 | -1.337516 | .832346 |
| blind_region | correlated | .067370 | -1.253144 | .815476 |
| uniform | student_t | .043515 | -1.865722 | .884621 |
| random | student_t | .045969 | -1.804596 | .876026 |
| clustered | student_t | .059571 | -1.486372 | .877925 |
| blind_region | student_t | .061735 | -1.466910 | .864429 |

Paired percentile bootstrap, 10000 samples, RNG seed 42, common resampling indices across conditions, average frames within trajectory first. Across 24 conditions, selected beats EnKF in all 24 for both RMSE and NLPD in analysis and forecast (upper CI below zero); versus frozen model, RMSE 20/24 in each phase, NLPD 9/24 analysis and 15/24 forecast. Remaining comparisons inconclusive; none significantly worse by these unadjusted intervals. Selected full marginal 90% coverage ranges 0.809524–0.899146 analysis and 0.815476–0.905818 forecast; 21/24 and 22/24 respectively within descriptive 0.85–0.95 band.

## Limits
Only 12 trajectories from one numerical dataset; multiple comparisons unadjusted, marginal not simultaneous coverage. Model selection frozen, but all historical split independence still requires audit. Geometry-specific unobserved masks differ; between-geometry error differences are partly conditional on evaluation region and should be confirmed on a common mask. Noise generators and evaluation masks are not experimental sensor systems. No independent physical validation. Archive custody and independent recalculation of original bootstrap summaries remain separate gates. No universal superiority claim.
