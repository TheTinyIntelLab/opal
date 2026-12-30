# Opal scale cycle 1

The replay tests the frozen `last-none_all/fifth` development candidate on six pinned public cancer-cell-line growth studies. Each outer fold holds out one whole study, and the standard and pair-purged panels use the same target rosters and draw indices. The studies also informed candidate selection, so the paired whole-study intervals describe this retrospective replay.

## Verdict

The candidate passed every frozen and inherited gate. It won all six clean study comparisons in each panel, with pooled relative improvements of 0.78% standard and 0.76% purged. The replay matched the handoff's pooled, study and budget estimates and interval bounds within 2.23e-16 across all six panel-condition combinations.

| Clean panel | Scale MSE/MID | Matched six-curve | Ratio | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.459977 | 0.463571 | 0.992246 | [0.987832, 0.996580] |
| Pair-purged | 0.530231 | 0.534317 | 0.992353 | [0.988685, 0.995966] |

The standard clean budget ratios were 0.986750, 0.990414, 0.994841 and 0.997011 at 5, 10, 20 and 50 labels. Purged ratios were 0.987260, 0.991131, 0.994736 and 0.996308. The largest clean study loss dropped from 0.765779 to 0.760166 standard and from 0.915887 to 0.902245 purged, both on DEDE20. Original clean novel, recurring and low-overlap ratios were 0.990900, 0.947043 and 0.993737 relative to six-curve.

The purged clean ratio to matched two-curve was 0.970455 with interval [0.928081, 1.003138] and worst-study ratio 1.018165 on HARLE25. The ratio to matched kernel was 0.898682 with interval [0.830083, 0.979092] and worst-study ratio 1.048243 on DEDE20.

## Where the errors remain

After purge, DEDE20 still had the largest MSE/MID. Its `-low/F` band [0, .15) accounted for 59.1% of candidate squared error and had a mean normalized truth-minus-prediction residual of −0.230. The next band [.15, .35) contributed another 22.1% with residual −0.871. WONG16 had positive means of +0.063 and +0.311 in the same bands, up from +0.011 and +0.262 for six-curve. The adjustment reduced DEDE20's overprediction and increased WONG16's underprediction. For cycle 2, these opposite residual signs make study and feature dependence of the location error worth testing before increasing the global adjustment.

The 3+ support stratum contained 12 distinct roster pairs. Its clean pooled ratio was 1.013418, and WONG16's two pairs reached 1.256664 clean, 1.677449 under random shift and 1.494210 under shared-gene shift. WONG16's four two-support pairs reached 1.034025 clean. The recurring aggregate improved even though HARLE25's clean recurring ratio was 1.006515. Clean novel ratios exceeded one for DEDE20 (1.000776) and at 50 labels (1.000170).

Both pooled stresses improved in both panels. Standard random shift still regressed for IN4MER24 (1.012852), WONG16 (1.012057) and at 50 labels (1.000986 pooled). Under purge, random shift regressed for IN4MER24 (1.001325) and WONG16 (1.010340). WONG16's shared-gene shift ratios were 1.005023 standard and 1.003600 purged. The JSON includes eligibility counts and the study and budget breakdowns for every support stratum and condition.

## Recipe

The model uses the full unlabeled target roster to estimate `F = -min(low)` and `s = std(MID)`. It sends the two sorted single-growth inputs to the existing trained tree in units where `F = 1.5`, and applies the same canonical factor to the centered, standardized product slope for both tree projection and calibration. The other tree inputs, source fits, and normalized half-strength pair lookup use the inherited definitions. The model keeps the six templates and seven scales, doubles the four ridge penalties and subtracts `0.2*s*E[g²]` from the joint posterior prediction. Zero calibration returns MID.

An empty roster, a nonpositive floor, or constant MID raises a value error during preparation. The runner exercises each case. It rebuilds all target features for half and double growth units from rescaled singles, rescales observed calibration labels and score truth, and runs inference under each condition. It records the maximum absolute deviations for prediction, normalized calibration residual, design, projected tree, templates and loss. The unchanged source fit and dimensionless pair lookup are shared by the unit controls. The clean-only floor controls alter template floors, while the two roster controls recompute the roster moments, floor and projection using the specified subset and preserve all scoring and calibration rows.

The full-roster floors ranged from 1.319757 to 2.597481 and the scales from 0.164262 to 0.693024. Replacing the template floor by the .001-quantile floor, halving it, or doubling it changed standard clean loss to 0.468211, 0.558470 and 0.501142. Estimating roster quantities after dropping minimum-low rows or using a deterministic half roster yielded 0.461733 and 0.460750. These controls expose sensitivity to the available unlabeled roster and template floor.

## Replay checks and resources

Both panels reproduced the pinned draw digest with 768 draw-budget cells per condition. Atlas and selected kernel draw log losses matched within 4.45e-16, the six- and two-curve archived aggregates matched exactly, and the pinned shortlist losses matched within 1.62e-13. Purge removed all target pair support and produced bitwise equality of the Atlas blends. The maximum prediction error after converting either growth-unit transform back was **0.0**, including stresses and zero calibration, against the 1e-10 threshold. Design, projected tree, normalized templates, calibration residuals and log losses also matched exactly. A separate synthetic check at a floor of 0.08 and MID standard deviation of 0.033066 agreed within 1e-10 under factors .125, .37 and 3.7.

The one-thread run took 175.5 s wall and 175.1 s CPU, peaking at 1.72 GB RSS. Across both panels, the scale candidate took 0.27–1.08 ms median per draw and 0.42–1.31 ms at p95 by fold, with 0.0024–0.389 s roster preparation after the shared lookup. Estimated compact tree and response parameters occupied 36.2–36.6 KB, or 1.51–5.13 MB with the atlas. The aggregate report is 439,550 bytes.

## Reproduce

Run from the repository root with the local Python environment and the six pinned `by_source` tables. The runner defaults to the sibling `opal-bench/opal-bench/data/redistributable` checkout. Use `--bench` to point at a different root for those tables. Provision the pinned DepMap feature cache and reference files listed in `results.json`. The optional local shortlist array is checked by SHA-256 against the six-curve pin, and the full replay reported here used it.

~~~powershell
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$shortlist = Join-Path $env:TEMP 'astra3-f8352c0f-20c0-4844-8ee6-a67c3527947b/short.npy'
& .venv/Scripts/python.exe -m experiments.opal17_scale.run --exploratory-shortlist $shortlist
~~~

The default output is [results.json](results.json). It contains the gate verdict, paired comparisons, eligibility counts, residual-bin aggregates, sensitivity results, input and source hashes, environment versions, compact model-size estimates, time and peak memory. Score- and calibration-level data and prediction arrays stay in memory. Use `--out` to write another file. Omitting the array still runs all other audits and records that the shortlist check was skipped.

## Release checks

The release suite passed 16 tests. The six-curve, two-curve, Atlas, kernel and robustness test files passed 19 tests in a separate process. The release check passed for both the source tree and built wheel and sdist. An isolated installation of the wheel loaded its packaged priors and default weights outside the checkout. The release build ran on a temporary export of the tracked tree.
