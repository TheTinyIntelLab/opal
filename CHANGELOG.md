# Changelog

## Opal v2 (2.0.0)

Opal 2.0.0 covers few-shot growth, Norman expression, EmeraldBay chemical expression, yeast SGA fitness and chemical combinations. The first v2.0.0 tag contained the few-shot growth model. This checkout prepares the remaining tracks under the same version.

- `opal.norman` uses a direct SVD to stabilize rank selection when gene columns are reordered. EmeraldBay checks expression vector shape and finiteness before applying adaptation.

## Research tracks

Code carries no version suffix. Modules, classes and functions are named for their track, and only the repository is versioned. The earlier released Norman expression model moved from `opal.norman` to `opal.norman_expression` (`OpalNormanExpression`, `make_opal_norman_expression`); `opal.norman_v3` became `opal.norman` (`OpalNorman`, `make_opal_norman_small`, `make_opal_norman_balanced`, `make_opal_norman_rankcal`); `opal.growth_v3` became `opal.growth` (`OpalGrowthCoComplex`, `OpalGrowthColdStartPPI`, `fit_predict_growth_transfer`); `OpalV2EmeraldBay` became `OpalEmeraldBay`. The locked preregistrations moved from `tools/<track>/v3/` to `tools/<track>/`, byte for byte, and `tests/test_v3.py` became `tests/test_tracks.py`. Published entrant names, release-asset filenames and frozen receipts keep their version strings, because those are published facts, and so does the SHA-256-locked frozen reference implementation in `tests/fixtures/reference_robust_calibration.py`, whose bytes may not change.

- `opal.norman` adds the Balanced full-126 inference checkpoint for [`Opal-Norman`](docs/norman/MODEL_CARD.md). Its loader verifies the original ordered assay context and reconstructs the expression bases.
- `opal.growth` adds full-data checkpoints for [`Opal-Growth`, Compact-r64 and Tiny-r32](docs/growth/MODEL_CARD.md). The builder replays the sealed fold RMSE values from pinned public inputs. ColdStart-PPI builds its observation-level residuals locally.
- `opal.chem` exposes `OpalChemSpline`, the promoted `Opal-Chem` entrant on the external NCI-ALMANAC / comboFM benchmark: 8.912 / 8.531 / 9.612 RMSE on the three pre-registered splits, at 12,527 parameters and 25.4 KB gzipped on Scenario B Primary, 12,527 and 25.3 KB on Scenario B Balanced, and 10,559 and 21.8 KB on Scenario C, where fewer training pairs mean fewer per-pair splines; predicting 72,500 rows 10.2x-20.3x faster than its reference path and faster than both RandomForest and HistGradientBoosting. Its two larger variants, `Opal-Chem-Surface-Lite` and `Opal-Chem-Surface`, are rejects under the pre-registered all-three-splits gate and are published as honest negatives on the [chemical model card](docs/chem/MODEL_CARD.md) and [research record](docs/chem/RESEARCH_RECORD.md), together with the starved-cell diagnosis, the development-only remedy that was deliberately not sealed, and the interrupted-replication caveat.
- Models carry plain names: `Opal-Growth`, `Opal-Norman`, `Opal-EmeraldBay` and `Opal-Chem`, with variants as suffixes (`Opal-Growth-Compact-r64`, `Opal-Norman-Small`, `Opal-Chem-Surface`). The sealed preregistrations, frozen receipts and Opal-Bench leaderboard rows keep the identifiers they recorded, because those bytes are hash-locked and the tooling matches them by string equality; each model card opens with a table mapping the plain name to the recorded one. Earlier entrants (`OPAL_V2_NORMAN`, `OPAL_V1_EMERALDBAY`, `OPAL_V2_EMERALDBAY`, `OPAL_V1_KERNEL`, `OPAL_V2_PLUS_NORMAN_SMALL`) keep their identifiers in full: they name published rows and, for EmeraldBay, the receipt filenames.
- `OpalGrowthCoComplex.fit` averages repeated `(query, array)` cells instead of keeping whichever training row came last. The previous fancy-index assignment made the fit depend on the order rows were supplied in, by about 6% on a screen with repeated cells; the shift is now `5.6e-16`, the same floating-point noise as duplicate-free input, which is itself unchanged. Accumulation runs in a canonical order so the sums do not vary in their last bits either. A screen with one measurement per cell, the documented input contract, is unaffected.
- Every model in the package now raises a lowercase `ValueError` when it is used before being fitted. EmeraldBay previously raised a capitalized `RuntimeError` for the same condition.
- The research preprint is a LaTeX manuscript in [`paper/`](paper/main.tex), built to [`paper/main.pdf`](paper/main.pdf) with `latexmk -pdf main.tex`. The twenty references live in `paper/references.bib` and are cited through natbib; the style file is the same `arxiv.sty` the lab uses for [alexandrite](https://github.com/TheTinyIntelLab/alexandrite/tree/main/paper). It carries 43 tables, the five-track schematic, and a run-by-run appendix covering every assay, in 38 pages. Development sweeps whose rows never reached a sealed receipt are summarised by stage rather than listed per configuration, and the recorded recipes for every shipped and rejected candidate are kept. The Markdown manuscript and its separate display plan are gone. [`docs/preprint.md`](docs/preprint.md) keeps every anchor the earlier Markdown version published, so older links still resolve. `tools/check_release.py` now fails if the manuscript cites a key the bibliography does not define, if an entry goes uncited, or if a table reference has no label.
- Each track has a model card, a research record, and a `receipts/` directory. The Norman deep report moved into its research record, and the Growth frontier report became its research record. The EmeraldBay model card links to the original provenance and licence notice for replay input hashes. The build-history stub moved into the few-shot growth model card. Sealed receipts, frozen splits and licence notices retain their original bytes.

## Opal v2 (2026-12-27)

Opal v2 makes this repository a few-shot model of double-knockout growth. It predicts a new cell line from single-gene scores and about 20 measured pairs. Known losses, four errata and the spent-holdout status are in the [model card](docs/model_card.md). Code and weights are under the repository's GPL-3.0-only [LICENSE](LICENSE). Data-source terms are in the [third-party notices](THIRD_PARTY_NOTICES.md).

### Default weights

- `src/weights/default.json` is a 7-member NumPy tree ensemble with 84 inputs and a 9-block Bayesian calibrator. `Opal.from_json` loads it. The 17 built-in inputs use the bundled pair priors and DepMap cache. Missing external inputs are zero-filled.
- `tools/build_open_priors.py` computes 12 optional inputs, and `tools/build_c8_features.py` writes the 67-column external table with 62 implemented features. The other five columns stay at zero, so the builder alone cannot reproduce the full tier. The [three-tier ablation](docs/preprint.md#feature-availability-ablation) reports the research box's scores, and the [feature attribution](src/data/ATTRIBUTION.md) records sources and licences for all 84 inputs.
- `tools/train_c8.py` adds the research box's trainer for the default weights. Tests cover the feature builder's missing-input fallback and cache reader, the trainer's cohort checks and the CLI's cache guidance.
- Zero-shot predictions use MID with a bounded correction on left-skewed depletion screens. CRISPRi uses its own prior centre. The 9-feature baseline remains available in `src/weights/baseline.json` and is the recipe implemented by `opal train`.
- The [model card](docs/model_card.md) describes the evidence and limitations. The [preprint](docs/preprint.md) contains the research history and Opal-Bench results.

### Integration into the repository (no numerical change)

- Import `Opal`, `DepMapFeatures` and `PairPriors` from `opal.fewshot`. `OpalEnsemble` loads the optional baseline seed models.
- Weights are in `src/weights/` and data files are in `src/data/`.
- `python main.py quickstart | check | train` (or the installed `opal` command) runs the quickstart, the development-only check and training; `quickstart` and `check` need a checkout.
- The DepMap cache is a release asset. It is not stored in git or included in the package. `OPAL_DEPMAP_CACHE` can point to it.
- The training and bench code loads on Windows: it imports the Unix-only `resource` module only where that exists. Peak memory is then reported as `n/a` or `null`.
- Files keep their exact bytes on every OS (`.gitattributes`), without Git LFS.
- The checkout contains the Opal v2 package and the inference and verification artifacts for this release.
- The model's tests are in `tests/test_fewshot.py`, with fixtures in `tests/fixtures/`. Documentation is consolidated in `docs/` (usage, model card, preprint, replication), with one folder per research track.

### Historical baseline integration

- The baseline supports classic calibration, Tukey on and off, the optional CRISPRi centre, and the seed ensemble. The development-only end-to-end command and its fixtures check the baseline recipe.
- The trainer uses a 4-coefficient within-lab fallback with fewer than 4 training labs. The first bundle introduced JSON inference, the prior-only preset, the DepMap cache, pair priors and the quickstart.
- The [preprint](docs/preprint.md) records the earlier calibration experiments and benchmark evidence.
