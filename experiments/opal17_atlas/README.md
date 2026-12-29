# Opal round 1 pair atlas

The frozen atlas passed every development gate. Its clean pooled MSE/MID was **0.527549** versus **0.568358** for the selected kernel, a **7.18%** reduction. It won in four of six studies, with a paired whole-study bootstrap ratio of **0.84455–0.99669**. The six studies informed exploratory selection, so this replay supports taking a frozen candidate into independent testing. [Configuration lock](LOCK.md) · [Full results](results.json)

## Locked gates

| Gate | Observed | Required | Result |
| --- | ---: | ---: | --- |
| Clean pooled MSE/MID | 0.527549 | ≤ 0.53993982 | Pass |
| Clean pooled MSE ratio to kernel | 0.928199 | ≤ 0.95 | Pass |
| Upper 95% whole-study bootstrap ratio | 0.996694 | < 1.00 | Pass |
| Clean study wins | 4 of 6 | ≥ 4 | Pass |
| Largest clean study ratio to kernel | 1.013173 (WONG16) | ≤ 1.05 | Pass |
| Largest clean budget ratio to kernel | 0.940559 (5 labels) | ≤ 1.01 | Pass |
| Random-shift MSE ratio to matched BMA | 0.911165 | ≤ 1.01 | Pass |

The clean primary-to-kernel study ratios were 0.88343 (DEDE20), 0.74639 (HARLE25), 0.97953 (HORLBECK18), 0.97494 (IN4MER24), 1.00236 (SLC25) and 1.01317 (WONG16). The ratios at 5, 10, 20 and 50 labels were 0.94056, 0.93087, 0.92311 and 0.91840. Each draw has a disjoint calibration set and at most 8,000 scored rows. The pooled scores exponentiate mean log MSE/MID with equal study, budget and draw weights.

## Matched controls

Random corruption shifted ceil(10% of the budget) labels by independently signed three-scale-unit increments. The shared-gene stress selected rows around the most frequent calibration gene, filled any shortfall at random and shifted the selected labels in the same direction by 1.5 scale units. Every method used the same corrupted observations per draw. The atlas improved on the matched BMA in all six studies under both stresses. The paired atlas-to-BMA ratios were 0.91116 (95% interval 0.85066–0.96884) and 0.91513 (0.85064–0.97651), respectively.

| Method | Clean | Random shift | Shared-gene shift |
| --- | ---: | ---: | ---: |
| MID | 1.000000 | 1.000000 | 1.000000 |
| Residual17 | 0.591158 | 0.622414 | 0.624775 |
| BMA | 0.576355 | 0.669318 | 0.643127 |
| Selected kernel | 0.568358 | 0.638448 | 0.621995 |
| Atlas-free equal blend | 0.569013 | 0.650091 | 0.628769 |
| Primary atlas equal blend | **0.527549** | 0.609859 | 0.588543 |
| Pair offset added after kernel calibration | 0.534217 | 0.604366 | 0.587145 |
| Atlas-adjusted kernel only | 0.528056 | **0.599532** | **0.583041** |
| Atlas-adjusted BMA only | 0.533443 | 0.627505 | 0.601365 |
| Projected offset added after kernel calibration | 0.535967 | 0.605538 | 0.589336 |
| Projected atlas-adjusted kernel only | 0.531766 | 0.601246 | 0.586141 |
| Projected atlas-adjusted BMA only | 0.538574 | 0.630176 | 0.605216 |
| Projected atlas-adjusted equal blend | 0.531766 | 0.611823 | 0.591874 |
| Raw pair offset, recalibrated | 0.560516 | 0.643665 | 0.622208 |
| Shuffled pair offset, recalibrated | 0.607511 | 0.687250 | 0.667580 |
| Gene-only offset, recalibrated | 0.545134 | 0.624302 | 0.603690 |

The additional post-kernel controls at amplitudes 0.25, 0.5 and 1 are in `summary` and `paired` in the results. The exact probe diagnostics are in `fold_checks_and_diagnostics`, including all seven clean score-side fits at each budget. For example, adding the training pair offset to the five-column design raised the score-side descriptive R² from 0.270 to 0.433 on DEDE20 and from 0.282 to 0.481 on HARLE25. The corresponding change on HORLBECK18 was 0.21601 to 0.21605, in a fold with 18 recurring pairs among 103,953 target rows. These diagnostic regressions use scoring residuals after prediction.

## Overlap and sensitivity

| Prior studies supporting the scored pair | Target rows across folds | Clean kernel | Clean atlas-free blend | Clean atlas |
| --- | ---: | ---: | ---: | ---: |
| 0 | 142,522 | 0.670626 | 0.674158 | 0.663058 |
| 1 | 980 | 0.540066 | 0.561069 | 0.549130 |
| 2 | 222 | 0.785668 | 0.777052 | 0.693336 |
| 3 or more | 12 | 0.495841 | 0.530952 | 0.719171 |

The last stratum is sparse and regressed under both corruptions as well. With zero prior studies supporting the query pair, the direct offset is zero, and recurrent calibration pairs can still change the fit. Pair overlap counts by study and full clean and corrupted recurrence results, including the number of eligible draw-budget cells, are in the results. The input is at study level and averages cell lines, so these strata do not establish that cell lines are distinct across studies.

Removing the DEDE20 and HARLE25 outer folds from the pooled summary left 0.512214 versus 0.516149 for the clean kernel, a ratio of 0.99238 with interval 0.97723–1.00775 and two wins in four studies. The atlas scored 0.587921 under random shifts versus 0.609387 for BMA and 0.580564 for kernel. Under shared-gene shifts it scored 0.571612 versus 0.588230 for BMA and 0.569556 for kernel. These four folds retain their original training studies.

The pair-purged control removed every target key before estimating the training nuisance fit and noise or fitting the tree, neural normalization and network, bandwidth and atlas. All queried offsets were zero. The atlas-enabled and atlas-disabled predictions were bitwise identical on every draw and condition, with pooled scores 0.589649 clean, 0.669873 random shift and 0.649565 shared-gene shift. The kernel refit on those same purged tables scored 0.590010, 0.660127 and 0.643362. This control holds the historical kernel and blend selections fixed, so it does not test how selection itself would change under pair purging.

## Reproduction and footprint

Run from the Opal checkout using the local public benchmark checkout. The runner checks the allowlisted source and feature hashes before loading the six tables. Maximum clean kernel log-loss replay error across 768 paired draws was 4.44e-16. Residual17 and BMA clean draw losses also matched the saved mixture record, and both clean and randomly corrupted pooled BMA matched the robust reference. The prediction draw carries only calibration residuals. Independently permuting scoring outcomes left predictions bitwise identical on 72 study-budget-condition checks. Reversing pair order passed lookup checks across every row, rebuilt feature checks on 32 rows per study and prediction checks on the same 72 combinations. Direct add-back reconstruction agreed within 4.44e-16 across all 2,304 draw-condition evaluations. The zero-calibration fallback returned MID in every fold and sits outside the scored budgets.

The one-thread evaluation took 74.71 seconds, including input loading, all controls, prediction audits and purged refits. Peak process RSS was 1,624,346,624 bytes on Windows. These figures cover the replay process. The shared feature cache was 78,067,508 bytes. The kernel and BMA parameters would occupy 77,586–77,791 bytes in compact JSON across folds. A full lookup of 39,154–143,038 entries would add 1,470,221–5,098,161 bytes in that format, giving 1,547,885–5,175,920 bytes combined. Table size was calculated in memory. Atlas and control-channel lookup preparation took 0.064–0.126 seconds per fold, excluding per-study nuisance fits. The results artifact is 1,630,740 bytes and contains aggregate losses, hashes and audit metadata.

```powershell
& .venv/Scripts/python.exe experiments/opal17_atlas/run.py
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe -m pytest -q experiments/opal17_atlas/test_atlas.py experiments/opal17_research/test_robustness.py experiments/opal17_kernel/test_kernel.py
& .venv/Scripts/python.exe tools/check_release.py

$releaseCheckRoot = Join-Path ([IO.Path]::GetTempPath()) ('opal17-release-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $releaseCheckRoot | Out-Null
git archive --format=zip --output="$releaseCheckRoot/source.zip" HEAD
Expand-Archive -LiteralPath "$releaseCheckRoot/source.zip" -DestinationPath "$releaseCheckRoot/source"
& .venv/Scripts/python.exe -m build --no-isolation --outdir "$releaseCheckRoot/dist" "$releaseCheckRoot/source"
& .venv/Scripts/python.exe tools/check_release.py --artifacts "$releaseCheckRoot/dist"
```

Python 3.14.0, NumPy 2.3.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1, PyTorch 2.9.1+cpu, threadpoolctl 3.6.0 and psutil 7.2.2 were used. The release suite passed 16 tests and the experiment suites passed 11. Run them in separate processes because experiment imports load scikit-learn and a release test checks that inference can run without importing it. Release checks passed against the working checkout and the wheel and sdist built in a temporary directory from HEAD. All seven release weight files passed the release check. The frozen default SHA-256 remains `3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7`.

## Data terms and independent experiment

The local provenance records CC BY 4.0 for HARLE25, IN4MER24 and SLC25, CC BY 4.0 for the DEDE20 article and CC BY plus CC0 for its deposit, and GPL-3.0-or-later with attribution for the SLKB tables used by HORLBECK18 and WONG16. The feature assets draw on DepMap Public 24Q4 and STRING v12 with CC BY attribution, Ensembl Compara with unrestricted use and NCBI Gene synonyms in the public domain. A deployable keyed atlas would retain close links to its source rows. Review the precise item licences and data rights before distribution, retain source attribution and change notices, and satisfy applicable GPL redistribution and source obligations for the SLKB-derived portions. This experiment exports aggregate metrics only. [Benchmark data licences](https://github.com/TheTinyIntelLab/opal-bench/blob/main/DATA_LICENSES.md) · [Opal third-party notices](../../THIRD_PARTY_NOTICES.md)

Historical normalization could let double-perturbation counts influence the supplied singles. The replay supports research on these retrospective, study-level cancer-cell-line growth summaries at 5–50 calibration labels. It leaves independent singles, new cell lines or assay families, novel-pair deployment, zero-shot accuracy, other endpoints and clinical use unvalidated. For the next experiment, freeze the primary alongside the kernel and atlas-free blend, use a licence-cleared, previously unused screen with singles measured and normalized independently of doubles, and give an outcome custodian the locked hashes and draw rules. Prespecify recurrence strata with minimum sample sizes, a pair-purged refit and an assay- or cell-line-level holdout where available. Test the kernel-only offset as a prespecified secondary candidate, given its lower error under both synthetic shifts. [Development protocol](../opal17_research/PROTOCOL.md) · [Dataset limitations](https://github.com/TheTinyIntelLab/opal-bench/blob/main/DATASET_CARD.md)
