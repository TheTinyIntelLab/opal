<div align="center">
  <img src="images/logo.png" width="160" alt="Opal logo" />
  <h1>Opal v2</h1>
  <p>Few-shot prediction of double-knockout growth in a new cell line</p>
</div>

<div align="center">
  <a href="https://thetinyintelligencelab.vercel.app/"><img src="images/lab_badge.svg" alt="The Tiny Intelligence Lab" /></a>
  <img src="images/status_badge.svg" alt="Opal v2" />
  <a href="LICENSE"><img src="images/license_badge.svg" alt="Code license: GPLv3" /></a>
</div>

<p align="center">
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="#known-losses">Known losses</a> &middot;
  <a href="docs/model_card.md">Model card</a> &middot;
  <a href="#license">License</a> &middot;
  <a href="#citation">Citation</a>
</p>

Opal v2 predicts how a cell line grows when two genes are perturbed together. You give it single-gene growth scores for every gene pair, plus about 20 measured pairs from that cell line. It predicts the other pairs, with nominal 90% intervals and a rank score for strong negative (synthetic-lethal-like) pairs.

The default weights are a 7-member tree ensemble over 84 pair features, in a 568.4 KiB JSON file. Inference uses NumPy and pandas. The 9-feature baseline is available in `src/weights/baseline.json`.

The default weights use 84 features. The 17 built-in features come from single-gene scores, the bundled pair priors and the DepMap cache. The 67 optional external features default to 0.0 when absent. `tools/build_open_priors.py` builds 12 of the 67. The research-box evaluations used all 84 features. The out-of-the-box setting with only the built-in features was unscored. See the [feature attribution](src/data/ATTRIBUTION.md) for source and licence status.

Opal v2 is a research tool. It is not for clinical use, and predicted hits need experimental validation. **It has not been published yet.** Code and weights are under the [GPL-3.0-only licence](LICENSE) (see [License](#license)).

## How it works

The default weights are a 7-member tree ensemble (3 LightGBM L2, 2 histogram gradient boosting, 2 LightGBM Extra Trees) with pure NumPy tree evaluation. The per-line calibrator averages 9 Bayesian model blocks with different degrees of freedom over a bounded 5 × 8 prior-scale and noise grid. It uses 2 Huber steps, 1 Tukey step and a gene-propensity term with κ = 3.

Featurize the whole screen together so the epistasis score is centred over every pair and the non-CRISPRi prior uses the screen-wide paralogue fraction.

With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

## Install

Opal v2 needs Python 3.11 or later, numpy 2.0 or later and pandas 2.2 or later (CI tests Python 3.11 and 3.12). The distribution is named `opal-research`; the import and the command are both `opal`. No PyPI publication is implied.

```bash
git clone https://github.com/TheTinyIntelLab/opal.git
cd opal
python -m pip install -e .          # or install only numpy and pandas and use python main.py
```

Retraining the baseline recipe and the end-to-end check also need scikit-learn (`pip install -e ".[train]"`). [Usage](docs/usage.md#install) covers the release wheel.

### Getting the DepMap cache

The default model needs `depmap_24q4_features.npz` (78 MB). It is not stored in git, the wheel or the sdist. Get it in one of two ways:

- **Download** it from the Opal v2 [release](https://github.com/TheTinyIntelLab/opal/releases) once that is published. The asset is 78,067,508 bytes, with sha256 `c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463`.
- **Rebuild** it: download `CRISPRGeneEffect.csv` and `CRISPRInferredCommonEssentials.csv` from DepMap 24Q4 (figshare+ 27993248, CC BY 4.0), then run

  ```bash
  python tools/build_depmap_cache.py DEPMAP_DIR src/data/depmap_24q4_features.npz
  ```

Put the file in `src/data/`, or set `OPAL_DEPMAP_CACHE` to its full path (needed for a non-editable install).

The original build of the cache has sha256 `d0dc217b4a6996c216f0ef1244a8a248ab819dbaeb5eb4a8c95d5ee2d3c80071`. Its four arrays (`Zs`, `mu`, `genes` and `ce`) are byte-for-byte identical to the release asset's; only the zlib container differs. A rebuild of your own may also hash differently, depending on the numpy and zlib versions. The end-to-end check (`python main.py check --bench PATH`, [Usage](docs/usage.md#check-the-installation)) tests its contents.

## Quickstart

```bash
python main.py quickstart
```

This runs [the quickstart](examples/quickstart.py) on 765 paralogue pairs in HCT116 cells from SHEN26. It calibrates on 20 measured pairs and predicts the other 745 using the 17 built-in features. The result illustrates one draw. The `quickstart` and `check` commands need a checkout.

To predict your own screen:

```python
import os
import numpy as np, pandas as pd
from opal.fewshot import Opal, DepMapFeatures, PairPriors, WEIGHTS_DIR

# One row per gene pair: a, b, sa, sb, and y (empty where you did not measure the pair)
screen = pd.read_csv("my_screen.csv")
screen["lab"] = "MY_SCREEN"
screen["key"] = np.where(screen.a < screen.b, screen.a + "|" + screen.b, screen.b + "|" + screen.a)

model = Opal.from_json(os.path.join(WEIGHTS_DIR, "default.json"))   # src/weights/default.json
depmap = DepMapFeatures.from_cache()                 # OPAL_DEPMAP_CACHE, else src/data/
priors = PairPriors.load()

# Pass the WHOLE screen: the epistasis score is centred over every pair you give it.
# Optional: external=pd.read_csv("external.csv.gz", index_col="key") from tools/build_open_priors.py; missing features are 0.0.
X = model.featurize(screen, priors.for_pairs(screen.a, screen.b), depmap=depmap)
model.calibrate(X[X.y.notna()])                      # your ~20 measured pairs
rest = X[X.y.isna()].copy()
rest["pred"] = model.predict(rest)
rest["lo90"], rest["hi90"] = model.interval(rest, alpha=0.1)
rest["strong_negative"] = model.strong_negative_score(rest)
```

`sa`, `sb` and `y` are log2 fold changes divided by the screen's scale, c = −(5th percentile of single-gene log2 fold changes). [Usage](docs/usage.md) and the [model card](docs/model_card.md) describe the inputs, outputs and switches.

## Results

The following results were recorded by the research box, not re-run here. All used 84 features.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

Opal v2 ranked first in both Opal-Bench scopes, with Overall scores of 157.446 in the standard scope and 233.010 in the public-only scope. See the [benchmark tables and research history](docs/preprint.md#opal-bench-evaluation).

The historical look counts, before the December descriptive re-looks, were 4 pre-lock and 24 post-lock locked-test sessions, about 17 SHEN26 looks, and 5 and 4 looks on two other spent holdouts, with additional exploratory training use on the former. A further descriptive look at the public test and SHEN26 tables took place on 26 Dec 2026.

## Known losses

- The default weights lost to the 9-feature baseline on clean GSE343308 (1.0397×) in a retrospective diagnostic. On the public-only Opal-Bench test track, the k = 5 score was 0.3681× MID versus 0.2623× for the baseline.
- With no external feature tables, the model runs on 17 of its 84 inputs. That configuration was unscored.
- The 9-feature baseline lost to frozen ADD on near-additive screens, to ADD + k-shot on a locked-test screen and on NAJM18 at k ≤ 10 (0.047 vs 0.027× MID), and to frozen MIN on a CRISPRi holdout at k = 5. It narrowly lost to MID + k-shot on SHEN26 at k = 5 in an earlier comparison (1.003×), and tied MID + k-shot within noise on HORLBECK18 and IN4MER24.
- The Opal v1 architecture refit on the same measured pairs beat the earlier build at k = 10 on the locked test (0.493 vs 0.529× MID). The earlier zero-shot candidate failed (1.247× MID).
- Baseline evidence puts strong-negative interval coverage at about 0.33 for nominal 90% intervals. The baseline's strong-negative ranking failed to beat MID on the locked test. The baseline held-out-gene task uses a 4-parameter within-lab regression.

The [model card](docs/model_card.md) records four errata and the model’s evaluation limits.

## Repository layout

| Path | Content |
| --- | --- |
| `src/` | The `opal` package. `fewshot.py` is the model; `depmap.py` and `priors.py` build its features; `train_fewshot.py` trains it; `cli.py` is the command line; `zeroshot_atlas.py` and `bench_adapter.py` hold the rejected zero-shot candidate and the Opal-Bench adapter |
| `src/weights/` | `default.json` (the Opal v2 model), `baseline.json` (the 9-feature single-tree baseline), the 15-parameter `prior_only.json`, and the baseline's seed-ensemble members in `ensemble/` |
| `src/data/` | Gene-pair priors, gene synonyms and their [attribution](src/data/ATTRIBUTION.md); the DepMap cache goes here |
| `examples/` | The quickstart and its example screen |
| `tests/` | `test_fewshot.py` and its fixtures |
| `tools/` | The release check, the end-to-end check, cache and prior builders, and the footprint and task b checks |
| `docs/` | [Usage](docs/usage.md), [model card](docs/model_card.md), [preprint](docs/preprint.md) and [replication](docs/replication/REPLICATION.md) |

The [model card](docs/model_card.md) records known losses, errata and footprint. The [replication record](docs/replication/REPLICATION.md) covers local checks. See the [release notes](RELEASE_NOTES.md) and [changelog](CHANGELOG.md).

Earlier Opal releases (v0.1.x and v1.0.x), a different research programme on observed-single combinatorial responses, are kept in the git history and tags, for example [v1.0.3](https://github.com/TheTinyIntelLab/opal/tree/v1.0.3).

## License

Copyright (c) 2026 The Tiny Intelligence Project. Opal v2, both the code and the model weights in `src/weights/`, is released under the GNU General Public License, version 3 only (`GPL-3.0-only`); see [LICENSE](LICENSE).

Ten of the 16 training labs for the default weights come from the SLKB deposit (GPL-3.0+). The [third-party notices](THIRD_PARTY_NOTICES.md) record the feature sources whose terms are documented and those that still need confirmation.

## Citation

Use [CITATION.cff](CITATION.cff) to cite Opal v2, and cite the source studies for the data you use, including DepMap, STRING, Ensembl, Reactome, CORUM, GOA, BioGRID, gnomAD and UniProt. Arjun Vijay Prakash is responsible for the research and final text. No public DOI or arXiv identifier is claimed.
