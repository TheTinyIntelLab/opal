# Usage

Opal v2 predicts the growth effect of gene pairs in one cell line. You supply single-gene scores for every pair and about 20 measured pairs.

- [Install](#install)
- [Get the DepMap cache](#get-the-depmap-cache)
- [Run the example](#run-the-example)
- [Predict your own screen](#predict-your-own-screen)
- [Optional external features](#optional-external-features)
- [Options](#options)
- [When not to rely on it](#when-not-to-rely-on-it)
- [Check the installation](#check-the-installation)
- [Retrain the weights](#retrain-the-weights)
- [Prepare a release](#prepare-a-release)

## Install

Opal v2 needs Python 3.11 or later, numpy 2.0 or later and pandas 2.2 or later (numpy 1.x breaks the pair-prior lookup; CI tests Python 3.11 and 3.12). The distribution is named `opal-research`; the Python import and the command are both `opal`. It is not on PyPI.

**From a checkout** (needed for the example and the checks):

```bash
git clone https://github.com/TheTinyIntelLab/opal.git
cd opal
python -m pip install -e .
```

You can also skip the last command and use `python main.py` with only numpy and pandas installed.

**From the release wheel,** once the Opal v2 [release](https://github.com/TheTinyIntelLab/opal/releases) is published:

```bash
python -m pip install opal_research-2.0.0-py3-none-any.whl
```

The wheel holds the code, the weights and the gene-pair priors. It has no example or checks, so use the [Python API](#predict-your-own-screen).

## Get the DepMap cache

The default model needs `depmap_24q4_features.npz` (78 MB). It is not in git, the wheel or the source distribution.

1. **Get the file.** Download it from the Opal v2 [release](https://github.com/TheTinyIntelLab/opal/releases) once it is published. Or rebuild it: download `CRISPRGeneEffect.csv` and `CRISPRInferredCommonEssentials.csv` from DepMap 24Q4 (figshare+ 27993248, CC BY 4.0), then run this from a checkout:

   ```bash
   python tools/build_depmap_cache.py DEPMAP_DIR src/data/depmap_24q4_features.npz
   ```

2. **Put it where Opal looks.** In a checkout, that is `src/data/`. For a wheel install, or to keep the file elsewhere, set `OPAL_DEPMAP_CACHE` to its full path. The variable takes precedence over the default folder.

   ```bash
   export OPAL_DEPMAP_CACHE=/data/depmap_24q4_features.npz
   ```

   In PowerShell:

   ```powershell
   $env:OPAL_DEPMAP_CACHE = "D:\data\depmap_24q4_features.npz"
   ```

3. **Check a download.** The release asset has this sha256:

   ```text
   c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463
   ```

   A file you rebuilt can have a different hash and still hold the same arrays, because the hash also depends on the numpy and zlib versions. The [end-to-end check](#check-the-installation) tests its contents.

## Run the example

```bash
python main.py quickstart
```

This calibrates on 20 measured HCT116 pairs and predicts the other 745 with the 17 built-in features. It illustrates one calibration draw. The first featurize call computes the extended DepMap features.

## Predict your own screen

Prepare a CSV with one row per gene pair in one cell line:

| Column | Content |
| --- | --- |
| `a`, `b` | Gene symbols |
| `sa`, `sb` | Single-gene scores of `a` and `b` |
| `y` | Measured pair score; leave it empty for pairs you did not measure |

Scores are log2 fold changes divided by the screen's scale, c = −(5th percentile of the single-gene log2 fold changes). Put `y` on the same scale. Choose the pairs to measure at random.

```python
import os
import numpy as np, pandas as pd
from opal.fewshot import Opal, DepMapFeatures, PairPriors, WEIGHTS_DIR

screen = pd.read_csv("my_screen.csv")
screen["lab"] = "MY_SCREEN"
screen["key"] = np.where(screen.a < screen.b, screen.a + "|" + screen.b, screen.b + "|" + screen.a)

model = Opal.from_json(os.path.join(WEIGHTS_DIR, "default.json"))
depmap = DepMapFeatures.from_cache()     # OPAL_DEPMAP_CACHE, else src/data/
priors = PairPriors.load()

# Pass the WHOLE screen to featurize: the epistasis score is centred over all the pairs you give it.
X = model.featurize(screen, priors.for_pairs(screen.a, screen.b), depmap=depmap)   # add external=... for the 67 optional features
model.calibrate(X[X.y.notna()])          # your measured pairs
rest = X[X.y.isna()].copy()
rest["pred"] = model.predict(rest)
rest["lo90"], rest["hi90"] = model.interval(rest, alpha=0.1)
rest["strong_negative"] = model.strong_negative_score(rest)
```

- **`pred`** is on the same scale as `y`.
- **`lo90` and `hi90`** give nominal 90% intervals. The 9-feature baseline covered about 0.33 of strong negative interactions in the earlier evaluation. The current weights have no documented strong-negative coverage result.
- **`strong_negative`** ranks likely strong negative pairs on a scale from above 0 to 1. The 9-feature baseline’s ranking failed to beat MID on the locked test.

Calibrate separately for each cell line. The shared weights do not change.

## Optional external features

The default weights use 84 features. The 17 built-in features come from single-gene scores, the bundled pair priors and the DepMap cache. The 67 optional external features default to 0.0 when absent. `tools/build_open_priors.py` builds 12 of the 67. The research-box evaluations used all 84 features. The out-of-the-box setting with only the built-in features was unscored. The [feature attribution](../src/data/ATTRIBUTION.md) lists documented sources and unresolved provenance.

Supply any separately prepared features through the same table. The builder accepts the public inputs listed in its header.

```bash
python tools/build_open_priors.py pairs.csv RAW_DIR external.csv.gz     # pairs.csv has columns a, b
```
```python
external = pd.read_csv("external.csv.gz", index_col="key")             # key = 'a|b', sorted
X = model.featurize(screen, priors.for_pairs(screen.a, screen.b), depmap=depmap, external=external)
```

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `model.calibrate(measured, technology="CRISPRi")` | KO prior | Uses the CRISPRi prior centre |
| `model.featurize(..., external=table)` | none | Supplies external feature tables; missing features are 0.0 |

`model.calibrate(None)` selects zero-shot prediction. With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

Featurize the entire screen first. The epistasis score is centred over those pairs and the fraction marked `par20` controls the mixture of paralogue and general priors for the KO path. Matching that fraction to the research pipeline still needs confirmation.

The 9-feature single-tree baseline is still available as `src/weights/baseline.json`. Loaded with `Opal.from_json`, it gives the older class, which also offers `calibration="classic"` (the original calibration), `tukey=None` (disable Tukey reweighting), and `crispri_centre=True` (a separate CRISPRi prior centre, a dev candidate, unconfirmed, n = 3 labs). `OpalEnsemble` averages the baseline with the optional seed models in `src/weights/ensemble/`; it is not the default, because its advantage on development data held on only 1 of 10 seed sets.

## When not to rely on it

- **Near-additive screens.** Frozen ADD beat the 9-feature baseline on a spent holdout, and ADD + k-shot beat the baseline on NAJM18 with 10 or fewer pairs. Compare those rules on your measured pairs.
- **Very few pairs.** With 5 measured pairs, simple rules matched or beat it on some held-out screens.
- **Clinical use.** Opal v2 is a research tool, and predicted hits need experimental validation.

The [model card](model_card.md) lists every known loss, the errata and the evidence behind each option.

## Check the installation

**Tests.** They use synthetic data and the shipped weights, not the DepMap cache:

```bash
python -m pip install pytest
python -m pytest tests -q
```

**End-to-end check.** It retrains the baseline recipe (the one `opal train` implements, not the default ensemble) without the development lab PARRISH21, then scores that lab with 20 measured pairs. It needs the DepMap cache, scikit-learn (`pip install -e ".[train]"`) and a checkout of Opal-Bench, which is maintained separately, with its data prepared.

```bash
python main.py check --bench PATH_TO_OPAL_BENCH
```

| Options | Expected MSE ratio against MID |
| --- | ---: |
| default | 0.78410978845 |
| `--tukey off` (no-Tukey calibration) | 0.78369963562 |
| `--calibration classic` (classic calibration) | 0.80704448456 |

It prints `E2E PASS` when every value agrees within a relative tolerance of 1e-6. The command never scores a holdout. If you call `tools/fewshot_e2e_check.py` directly, always add `--dev-only`: its other mode scores SHEN26, a holdout that is already spent.

**Other checks.** `tools/taskb_check.py` tests held-out genes and `tools/footprint.py` measures memory and time. Both take the Opal-Bench path. [`docs/replication/`](replication/) records what has and hasn't been reproduced outside the build machine, and `MANIFEST.sha256` in that folder lists the hashes of the model's files.

## Retrain the weights

This retrains the 9-feature baseline recipe. The training code for the default ensemble is outside this repository. Retraining needs scikit-learn, the DepMap cache and a prepared Opal-Bench checkout.

```bash
mkdir weights_local
python main.py train --preset default --out artifacts/opal_clean.pkl --json weights_local/default.json --exclude ABBVIE25,KLINGBEIL24,SCHEMATIC25,DU17,HAN17 --depmap src/data/depmap_24q4_features.npz
```

**Always pass `--exclude` explicitly.** The list above gives the 17 labs of the baseline weights. The command's own default is a different list, the four locked-test labs, which was used for development builds. With `--exclude ""` it trains on every lab you have, including labs whose data cannot be redistributed, so keep that output local.

From the public pre-fix table (`bench_pairs.csv.gz`, sha256 `2328c2ef…017d0c`) the retrain matches the baseline weights (`src/weights/baseline.json`) up to floating-point noise: the trees, `labs`, `meta` and parameter count are identical, and `mu`, `S` and `s2med` differ only in the last bits (about 1e-14 at most). Expect two differences from the shipped file:

- The file hash differs: the last bits of those values differ, and the training command does not write the opt-in `crispri_mu`, `crispri_labs` and `crispri_note` fields (`baseline.json` is 18,635 B, a retrain about 18,327 B).
- A retrain on a corrected BURGOLD25 table is a different model. The baseline weights used the uncorrected table; the retrain on the corrected one failed its pre-registered non-inferiority test and was not adopted.

Code and weights are GPL-3.0-only; see the [third-party notices](../THIRD_PARTY_NOTICES.md#licence-status).

## Prepare a release

Run this from a clean checkout, with a new output directory:

```bash
python -m pip install build
python -m build --outdir release-dist
python tools/check_release.py --artifacts release-dist
```

The check confirms that every file states the same version, that relative links in the documentation resolve, and that the wheel and source distribution contain the source files, weights and priors unchanged. It rejects array files, checkpoints, private notes and any table that is not on its list of public tables. Copy the DepMap cache into `release-dist` to check its hash too.
