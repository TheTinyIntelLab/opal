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

**From the published [v2.0.0 growth release](https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0)**

```bash
python -m pip install opal_research-2.0.0-py3-none-any.whl
```

The wheel holds the code, the weights and the gene-pair priors. It has no example or checks, so use the [Python API](#predict-your-own-screen).

## Verify the checkout

Release `2.0.0` carries the `fewshot` human benchmark, Norman expression, EmeraldBay, yeast SGA fitness and chemical combinations. Use the exact commit you intend to verify. From that checkout, install the test and build dependencies and run the same checks used in CI.

```bash
python -m pip install -r requirements.txt pytest build psutil 'setuptools>=77.0.3'
python -m pytest tests -q
python tools/check_release.py
python -m build --outdir release-dist
python tools/check_release.py --artifacts release-dist
```

Extract the built source archive into a separate directory and run `python -m pytest tests -q -rs` in its root to verify the packaged source. It skips only the release-asset tests whose separate files are absent, along with tests whose explicit environment requirements are unmet. These checks verify the package, frozen file hashes, and synthetic behavior. Benchmark replay has separate input requirements.

Six scripts rebuild, recover or replay from public sources. Each reads its inputs from outside the checkout and exits non-zero on a mismatch.

```bash
# Norman arrays from the four public GSE133344 GEO supplements, downloaded into /path/to/geo
python tools/norman/prepare_data.py --help
# compare a rebuilt Norman archive with the published references
python tools/norman/verify_rebuild.py --help
# EmeraldBay aggregates from the pinned upstream shards, one shard on disk at a time
python tools/emeraldbay/prepare_data.py --help
# chemical cache from the public NCI-ALMANAC archive
python tools/chem/prepare_data.py --help
# replay the sealed chemical three-split evaluation from a prepared cache
python tools/chem/reproduce.py --help
# Bench B splits and the quoted comparator values from the study's published source data
python tools/norman/recover_external_comparison.py --source-data /path/to/perturbation_prediction.xlsx
```

`--help` lists each script's arguments.

The chemical rebuild reproduces its recorded cache byte for byte, and the sealed chemical evaluation then replays in full: `tools/chem/reproduce.py` rebuilds the three pre-registered five-fold splits from the cache and scores the shipped model against the sealed receipt, matching every fold with its cache-digest gate on.

The Norman rebuild has been run on the research box from the four public GEO supplements (about 1.1 GB) and reproduced the preregistered archive byte for byte. The EmeraldBay rebuild has not been shown to reproduce its recorded aggregates, because its input is not present in this checkout: a rebuild transfers about 57.71 GB. Both builders implement every recorded step and are covered by tests that need no download, and both check their output against the recorded digest and exit non-zero on a mismatch, so running one tells you the answer. The [replication record](replication/REPLICATION.md#can-an-outside-researcher-re-derive-each-model) states what is and is not established for each. With `--data` pointing at the preregistered `norman_log2.npz`, the recovery script also reports the 302-of-310 match and each comparator's mean L2 over those 302 matched pair-evaluations.

Every released checkpoint has its digest published next to it, so a download can be checked without this checkout. Each directory under [`release-assets/`](../release-assets/) carries a `SHA256SUMS.txt`, and the Balanced Norman checkpoint adds `SHA256SUMS_balanced.txt`.

```bash
cd release-assets/growth && sha256sum --check SHA256SUMS.txt
```

On Windows, `certutil -hashfile <file> SHA256` prints the same digest for one file. `python tools/check_release.py` verifies every one of these lines from a checkout, and fails if a checkpoint has no published checksum.

| Track | What is needed to reproduce the result |
| --- | --- |
| `fewshot` | The tagged release verifies frozen predictions and the public baseline. The original Opal-FewShot training run needs the research cohort and cache; the `epi_std` target itself is defined in [retrain the weights](#retrain-the-weights). The [replication record](replication/REPLICATION.md#local-rebuild-of-the-features-and-the-trainer) gives the public rebuild and its differences. |
| v2 Norman | The [replay instructions](norman/MODEL_CARD.md) require the historical prepared expression NPZ with the recorded SHA-256. Promotion remains withheld pending a comparable v1 speed measurement. |
| v2 EmeraldBay | The [replay instructions](emeraldbay/RESEARCH_RECORD.md#replay-the-historical-benchmark) list the four hash-checked inputs. The historical FP16 export supports inspection and omits fitted state needed for inference. |
| Norman, Growth and Chemical research models | The [Norman](norman/RESEARCH_RECORD.md#v3-confirmation-record), [Growth](growth/RESEARCH_RECORD.md) and [Chemical](chem/RESEARCH_RECORD.md) records identify the locked preregistrations and the sealed confirmations. The package tests fit and predict on synthetic data and verify each preregistration SHA-256 lock; the recorded external benchmarks need their original inputs and numerical environment. The chemical benchmark additionally needs the NCI-ALMANAC cache, which this repository does not redistribute. |

## Get the DepMap cache

Opal-FewShot needs the `depmap_24q4_features.npz` release asset. It is 78,067,508 bytes and is distributed with the release.

1. **Get the file.** Download it from the [v2.0.0 release](https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0). To rebuild it, download `CRISPRGeneEffect.csv` and `CRISPRInferredCommonEssentials.csv` from DepMap 24Q4 (figshare+ 27993248, CC BY 4.0), then run this from a checkout.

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

   If the cache is missing, `quickstart` and `check` stop with a message that includes the rebuild command above.

   The `quickstart` and `check` commands verify the release hash. A locally rebuilt archive can hold the same arrays but have a different hash because compression depends on the NumPy and zlib versions. The [Python API](#predict-your-own-screen) can load the rebuilt file directly.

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
from opal.fewshot import Opal, DepMapFeatures, PairPriors

screen = pd.read_csv("my_screen.csv")
screen["lab"] = "MY_SCREEN"
screen["key"] = np.where(screen.a < screen.b, screen.a + "|" + screen.b, screen.b + "|" + screen.a)

model = Opal.from_json("release-assets/fewshot/opal-fewshot.json")   # Opal-FewShot, a release asset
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

Opal-FewShot uses 84 features. Opal builds 17 from single-gene scores, the bundled pair priors and the DepMap cache, and zero-fills missing optional inputs. [The open-priors builder](../tools/build_open_priors.py) computes 12 optional inputs. [The full feature builder](../tools/build_c8_features.py) writes all 67 optional columns and implements 62 from user-downloaded sources. The yeast interaction and four UniProt annotation columns stay at zero. The research box recorded this leave-one-lab-out ablation on clean16. It was not re-run in this repository.

Errors are MSE relative to MID. Baseline ratios, lab wins and worst-lab ratios use the 9-feature baseline. GM denotes geometric mean. The full-feature row uses the research box's inputs. The checkout's builder leaves five optional columns at zero, so it cannot reproduce that tier on its own.

| Setting | Populated / zero-filled | Clean k = 5–50 | Clean vs baseline | 10% corruption | Corrupted vs baseline | Lab wins | Worst lab vs baseline | k = 0 original GM / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Built-in only | 17 / 67 | 0.4986 | 0.9493× | 0.5432 | 0.8388× | 10/16 | HARLE25 1.1507× | 0.9973 / 1.0050 |
| With open priors | 29 / 55 | 0.4953 | 0.9430× | 0.5392 | 0.8327× | 11/16 | HARLE25 1.1238× | 0.9955 / 1.0022 |
| Full features | 84 / 0 | 0.4297 | 0.8181× | 0.4712 | 0.7276× | 13/16 | SLC25 1.0121× | 0.9855 / 1.0000 |

At k = 0, sign flips and a +1.5 shift gave GM and maximum MSE ratios of 1.0000 at the displayed precision for all tiers. With 3× scaling, GM / max was 0.9991 / 1.0016, 0.9985 / 1.0006 and 0.9877 / 1.0000, respectively.

1. **Use the 17 built-in features.** Follow the prediction example with the DepMap cache and bundled priors. The remaining inputs stay at zero.
2. **Add 12 open priors for 29 inputs.** Download the BioGRID, gnomAD, CORUM and Reactome files listed in the [builder header](../tools/build_open_priors.py) to `RAW_DIR`. Run the builder with a CSV containing gene-symbol columns `a` and `b`.

   ```bash
   python tools/build_open_priors.py pairs.csv RAW_DIR external.csv.gz
   ```

3. **Build the external table and supply the remaining features.** Use the raw files and embedding checkpoints listed in the [full builder header](../tools/build_c8_features.py). The sparse graph features also require SciPy. Put the checkpoint files and their accompanying mappings under `EMB_DIR`. The `--emb-dir` argument is optional, and leaving it out zero-fills the embedding columns. See the [feature attribution](../src/data/ATTRIBUTION.md) for the research box's source and licence inventory.

   ```bash
   python tools/build_c8_features.py --pairs pairs.csv --raw-dir RAW_DIR --emb-dir EMB_DIR --out external.csv.gz
   ```

   The 84-feature tier also needs separately prepared values for `yeast_neg_gi`, `ipr_jacc`, `ipr_ic`, `pfam_ic` and `subcell_jacc`. Add them to the external table by pair key. The research-box score used its full feature table.

Load either builder's output, or a separately prepared feature table, by its sorted pair key.

```python
external = pd.read_csv("external.csv.gz", index_col="key")  # key = 'a|b', sorted
X = model.featurize(screen, priors.for_pairs(screen.a, screen.b), depmap=depmap, external=external)
```

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `model.calibrate(measured, technology="CRISPRi")` | KO prior | Uses the CRISPRi prior centre |
| `model.featurize(..., external=table)` | none | Supplies external feature tables; missing features are 0.0 |

`model.calibrate(None)` selects zero-shot prediction. With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

Pass the whole screen to `featurize` so it can centre epistasis scores across all pairs. The research box established that `para_frac`, which controls the KO prior mixture, is the mean of the paralogue flag `par20` over that screen.

The 9-feature single-tree baseline is still available as `release-assets/fewshot/nine-feature-baseline.json`. Loaded with `Opal.from_json`, it gives the older class, which also offers `calibration="classic"` (the original calibration), `tukey=None` (disable Tukey reweighting), and `crispri_centre=True` (a separate CRISPRi prior centre, a dev candidate, unconfirmed, n = 3 labs). `OpalEnsemble` averages the baseline with the optional seed models in `release-assets/fewshot/ensemble/`; it is not the default, because its advantage on development data held on only 1 of 10 seed sets.

## When not to rely on it

- **Near-additive screens.** Frozen ADD beat the 9-feature baseline on a spent holdout, and ADD + k-shot beat the baseline on NAJM18 with 10 or fewer pairs. Compare those rules on your measured pairs.
- **Very few pairs.** With 5 measured pairs, simple rules matched or beat it on some held-out screens.
- **Clinical use.** Opal v2 is a research tool, and predicted hits need experimental validation.

The [model card](fewshot/MODEL_CARD.md) lists every known loss, the errata and the evidence behind each option.

## Check the installation

**Tests.** They use synthetic data and the shipped weights, not the DepMap cache:

```bash
python -m pip install pytest
python -m pytest tests -q
```

**End-to-end check.** It retrains the same baseline recipe as `opal train`, holding out the development lab PARRISH21, then scores that lab with 20 measured pairs. It needs the DepMap cache, scikit-learn (`pip install -e ".[train]"`) and a prepared checkout of the separate Opal-Bench repository.

```bash
python main.py check --bench PATH_TO_BENCH_CHECKOUT
```

| Options | Expected MSE ratio against MID |
| --- | ---: |
| default | 0.78410978845 |
| `--tukey off` (no-Tukey calibration) | 0.78369963562 |
| `--calibration classic` (classic calibration) | 0.80704448456 |

It prints `E2E PASS` when every value agrees within a relative tolerance of 1e-6. The command never scores a holdout. If you call `tools/fewshot_e2e_check.py` directly, always add `--dev-only`: its other mode scores SHEN26, a holdout that is already spent.

**Other checks.** `tools/taskb_check.py` tests held-out genes and `tools/footprint.py` measures memory and time. Both take the same checkout path. [`docs/replication/`](replication/) records what has and hasn't been reproduced outside the build machine, and `MANIFEST.sha256` in that folder lists the hashes of the model's files.

## Retrain the weights

### Opal-FewShot

The research box reports that the following command reproduces `release-assets/fewshot/opal-fewshot.json` bit-for-bit using the 16 clean16 labs. The training cache is not included. A rebuild here ran the trainer end to end but did not reproduce the shipped file. The `epi_std` target is now defined below, so that is no longer the gap; what remains is the cache itself and the research box's cohort table, which differs from the public one (see the [replication report](replication/REPLICATION.md#local-rebuild-of-the-features-and-the-trainer)).

```bash
python -m pip install numpy pandas scikit-learn lightgbm
python tools/train_c8.py --cache clean16_cache_84.pkl --out release-assets/fewshot/opal-fewshot.json
```

The [trainer](../tools/train_c8.py) reads a trusted pickle containing `labs` (the exact clean16 lab IDs), `features_84` (feature names in model order), and `data` (a mapping with `data[lab]["D"]` as the pandas DataFrame for each lab). Each frame contains `a`, `b`, `sa`, `sb`, `y`, `lo`, `hi`, `MID`, `ADD`, `par20`, `epi_std` and all model features. Use the default seed offset and set `--out` to a separate path if you want to compare the generated file with the shipped one.

`epi_std` is the training target. It is computed per lab, over all rows of that lab:

```python
resid   = D["y"].to_numpy(dtype=np.float64) - D["MID"].to_numpy(dtype=np.float64)
sd      = float(np.std(resid))
epi_std = (resid / (sd if sd > 1e-8 else 1.0)).astype(np.float32)
```

`MID` is `lo + 0.5 * hi`, that is `min(sa, sb) + 0.5 * max(sa, sb)`, as `add_basic` builds it in [`src/fewshot.py`](../src/fewshot.py). The divisor is the population standard deviation (`np.std`, `ddof=0`), guarded against a degenerate lab, and the result is cast to `float32`. Standardising per lab is what makes the target comparable across cohorts with different epistasis scales.

### 9-feature baseline

Retraining the baseline needs scikit-learn, the DepMap cache and a prepared Opal-Bench checkout installed in the Python environment.

```bash
mkdir weights_local
python main.py train --preset default --out artifacts/opal_clean.pkl --json weights_local/default.json --exclude ABBVIE25,KLINGBEIL24,SCHEMATIC25,DU17,HAN17 --depmap src/data/depmap_24q4_features.npz
```

**Always pass `--exclude` explicitly.** The list above gives the 17 labs of the baseline weights. The command's own default is a different list, the four locked-test labs, which was used for development builds. With `--exclude ""` it trains on every lab you have, including labs whose data cannot be redistributed, so keep that output local.

From the public pre-fix table (`bench_pairs.csv.gz`, sha256 `2328c2ef…017d0c`) the retrain matches the baseline weights (`release-assets/fewshot/nine-feature-baseline.json`) up to floating-point noise: the trees, `labs`, `meta` and parameter count are identical, and `mu`, `S` and `s2med` differ only in the last bits (about 1e-14 at most). Expect two differences from the shipped file:

- The file hash differs: the last bits of those values differ, and the training command does not write the opt-in `crispri_mu`, `crispri_labs` and `crispri_note` fields (`nine-feature-baseline.json` is 18,635 B, a retrain about 18,327 B).
- A retrain on a corrected BURGOLD25 table is a different model. The baseline weights used the uncorrected table; the retrain on the corrected one failed its pre-registered non-inferiority test and was not adopted.

Code and weights are GPL-3.0-only; see the [third-party notices](../THIRD_PARTY_NOTICES.md#licence-status).

## Use the research track models

No model ships inside the Python package. All five, Opal-FewShot included, are distributed as release assets in [`release-assets/`](../release-assets/), each with a `SHA256SUMS.txt` beside it. Use the checkpoint files from the same checkout as the code, and run `python tools/check_release.py` to verify their digests.

### Chemical combinations

```python
from opal.chem import OpalChemSpline, load_weights_export

# 50 drugs and 60 cell lines, the vocabulary the checkpoint was fitted for.
model = OpalChemSpline(50, 60)
model.load_state_dict(load_weights_export("release-assets/chem/opal_v2_chem_weights.npz"))

# pairs: (n, 2) drug indices · cells: (n,) · singles, doses: (n, 2) · expected: (n,)
percent_growth = model.predict(pairs, cells, singles, doses, expected)
```

The [chemical manifest](../release-assets/chem/manifest.json) records the 111,956-byte float64 checkpoint, which preserves the fitted predictions exactly. The roughly 25.4 KB figure measures the float16 benchmark representation and varies with zlib. The checkpoint uses all 362,754 rows. The [model card](chem/MODEL_CARD.md) reports separately fitted cross-validation scores. To rebuild from your local NCI-ALMANAC cache:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/chem/build_release.py \
  --cache /path/to/nci_almanac_top50_617.npz --out-dir /path/to/new-output
```

Pin the BLAS configuration for numerical replay. Archive bytes may vary with the numerical library or compressor build.

### Expression

Load the full-data Norman Balanced checkpoint through `OpalNorman.from_checkpoint` with the original ordered log2 assay context. The [Norman model card](norman/MODEL_CARD.md#load-or-replay-the-release) covers the Balanced and historical loaders. Follow the [EmeraldBay model card](emeraldbay/MODEL_CARD.md) to load its checkpoint and prepare the compound features.

### Assay-scale yeast growth

Each checkpoint uses 361 query strains and 1,181 array strains. `pairs` has zero-based query and array indices in that fixed order, and `singles` contains the two single-mutant fitness scores. Derive the axes by sorting the original query and array strain IDs separately after the filters in the builder. The [Growth manifest](../release-assets/growth/manifest.json) records their order hashes.

```python
import numpy as np
from opal.growth import OpalGrowthCoComplex

model = OpalGrowthCoComplex(361, 1181, variant="full")
with np.load("release-assets/growth/opal-growth-full.npz", allow_pickle=False) as state:
    model.load_state_dict(state)
predicted_fitness = model.predict(pairs, singles)
```

The Compact-r64 and Tiny-r32 archives use the same axes. Pass `variant="compact-r64"` or `variant="tiny-r32"` to match the file. To replay G2-A and rebuild the three checkpoints, download `AdditionalDataS1.tsv` from [the pinned DANGO data directory](https://github.com/ma-compbio/DANGO/tree/8104e37f8d5566b830f463b667271612ad39743a/data) and run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/growth/build_release.py \
  --screen /path/to/AdditionalDataS1.tsv --out-dir /path/to/new-output
```

Add `--ppi-dir /path/to/yeast_network` with the STRING files from the same DANGO revision to replay G2-B. The builder verifies those hashes and leaves the ColdStart residual bank local. For your own query split, use `growth_ppi_features` and fit `OpalGrowthColdStartPPI` on the observed queries. Its prediction API accepts queries held out of that fit.

## Prepare a release

Run this from a clean checkout, with a new output directory:

```bash
python -m pip install build
python -m build --outdir release-dist
python tools/check_release.py --artifacts release-dist
```

The check confirms that every file states the same version, that relative links in the documentation resolve, and that the wheel and source distribution contain the source files, weights and priors unchanged. It rejects array files, checkpoints, private notes and any table that is not on its list of public tables. Copy the DepMap cache into `release-dist` to check its hash too.
