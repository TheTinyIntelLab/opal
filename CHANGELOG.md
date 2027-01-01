# Changelog

## Development package 2.1.0.dev0

- The development package includes the expression APIs and builds under a separate version from the published 2.0.0 growth wheel.
- Norman v3 uses a direct SVD to stabilize rank selection when gene columns are reordered. EmeraldBay checks expression vector shape and finiteness before applying adaptation.

## V3 research models

- `opal.norman_v3` exposes the canonical, exact-symmetry [Norman BALANCED model](docs/norman/MODEL_CARD.md) with its confirmation and audit records.
- `opal.growth_v3` exposes [Growth CoComplex-Full, Compact-r64, Tiny-r32, Cold-Start PPI and G1 transfer](docs/growth/MODEL_CARD.md) with the locked growth confirmation records.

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
- The model's tests are in `tests/test_fewshot.py`, with fixtures in `tests/fixtures/`. Documentation is consolidated in `docs/` (usage, model card, build history, replication).

### Historical baseline integration

- The baseline supports classic calibration, Tukey on and off, the optional CRISPRi centre, and the seed ensemble. The development-only end-to-end command and its fixtures check the baseline recipe.
- The trainer uses a 4-coefficient within-lab fallback with fewer than 4 training labs. The first bundle introduced JSON inference, the prior-only preset, the DepMap cache, pair priors and the quickstart.
- The [preprint](docs/preprint.md) records the earlier calibration experiments and benchmark evidence.
