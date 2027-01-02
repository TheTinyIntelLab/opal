<div align="center">
  <img src="images/logo.png" width="160" alt="Opal logo" />
  <h1>Opal v2</h1>
  <p>Few-shot prediction for perturbation pairs in growth and expression assays</p>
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
  <a href="docs/fewshot/MODEL_CARD.md">Model card</a> &middot;
  <a href="docs/preprint.md">Preprint</a> &middot;
  <a href="https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0">Growth release</a> &middot;
  <a href="#license">License</a> &middot;
  <a href="#citation">Citation</a>
</p>

Opal `2.0.0` is released. It covers five research tracks and one model each: `Opal-FewShot`, `Opal-Norman`, `Opal-EmeraldBay`, `Opal-Growth` and `Opal-Chem`, each with its own assay inputs and metrics. No model is a default. All five are release assets under [`release-assets/`](release-assets/), and the Python package ships no weights at all. The [reproduction guide](docs/usage.md#verify-the-checkout) explains how to verify the results and load the checkpoints.

Every research track carries its own locked preregistration, sealed confirmation receipts and published negatives. Only the repository carries a version: no module, directory, class or function name does.

| Model | What it predicts | Fitted weights, as a release asset |
| --- | --- | --- |
| `Opal-FewShot` (`opal.fewshot`) | double-knockout growth in a new cell line from single-gene scores and about 20 measured pairs | [`release-assets/fewshot/`](release-assets/fewshot/) |
| `Opal-Norman` (`opal.norman`) | population-mean log2 expression change for a CRISPRa gene pair | Balanced full-126, [`release-assets/norman/`](release-assets/norman/) |
| `Opal-EmeraldBay` (`opal.emeraldbay`) | population-mean expression change for a two-compound combination | yes, [`release-assets/emeraldbay/`](release-assets/emeraldbay/) |
| `Opal-Chem` (`opal.chem`) | percent growth for a two-drug dose-matrix row | yes, [`release-assets/chem/`](release-assets/chem/) |
| `Opal-Growth` (`opal.growth`) | pair fitness on the original assay scale for a digenic yeast SGA pair | Full, Compact-r64 and Tiny-r32, [`release-assets/growth/`](release-assets/growth/) |

ColdStart-PPI fits on a local copy of the yeast screen and STRING networks. Its prediction state includes a residual for each observed strain pair, so it is built locally.


| Research track | Promoted | Honest negatives, published in full |
| --- | --- | --- |
| **Norman expression** (`opal.norman`) | `Opal-Norman`, sealed **149.392** against the incumbent's 147.649, at 20,072 parameters / 37.8 KB gzip; Ahlmann-Eltze mean L2 **2.2399** (paired Wilcoxon `p = 2.46e-4`). [Model card](docs/norman/MODEL_CARD.md) | **PerturBench rejected `Opal-Norman`** on the cosine gate (0.8608 against 0.8611) with a CosRank regression (0.0136 against 0.0117, additive 0.0058). `Opal-Norman-RankCal` rejected. `Opal-Norman-Small` failed Bench A on a 2.95e-10 symmetry residual and missed Bench B significance (`p = 0.191`). Seven further hypotheses (H4, H5, H6, H9, H11, H12 and the H7d graph-diffusion variant) are recorded as negatives. [Research record](docs/norman/RESEARCH_RECORD.md) |
| **Yeast SGA fitness** (`opal.growth`) | `Opal-Growth` at **0.05005 ± 0.00051** RMSE on sealed five-fold Kuzmin SGA, plus the distilled `Compact-r64` and `Tiny-r32` variants and the `ColdStart-PPI` head (**0.05949**). [Model card](docs/growth/MODEL_CARD.md) | **H-G1 transfer rejected** on the unrounded `k = 0` gate (`0.06292385749939415` against a `0.06292` limit). `Opal-Growth` overfits under extreme synthetic label noise and 10% training data. Heteroscedastic `sd`-EM weighting, full variance normalization, PSD PPR-KRR and sick-mutant scaling all failed. [Research record](docs/growth/RESEARCH_RECORD.md) |
| **Chemical combinations** (`opal.chem`) | `Opal-Chem` on the external NCI-ALMANAC / comboFM benchmark: **8.912 / 8.531 / 9.612** RMSE on the three pre-registered splits at 12,527 parameters / 25.3 KB gzip, predicting 72,500 rows 10.2x-20.3x faster than its reference path and faster than RandomForest and HistGradientBoosting. [Model card](docs/chem/MODEL_CARD.md) | **`Opal-Chem-Surface-Lite` and `Opal-Chem-Surface` are rejects** under the all-three-splits gate: both won Scenario B Balanced (8.214, 8.132) and Scenario C (9.296, 9.235) but failed Scenario B Primary (8.923, 8.920 against 8.912). No threshold moved after scoring. The starved-cell diagnosis, the dev-only lean-cell-block remedy that was deliberately not sealed, and the interrupted-replication caveat are published with them. [Research record](docs/chem/RESEARCH_RECORD.md) |

These historical v2 evaluations report a separate result for each track.

| Track | Recorded score and footprint | Inputs and endpoint |
| --- | --- | --- |
| `fewshot` | **157.446** reported by the historical research run, 193.9 KiB gzip | Single-gene growth scores and about 20 measured pairs, used to predict growth, nominal 90% intervals and a rank score for strong negative pairs. [Opal-FewShot model card](docs/fewshot/MODEL_CARD.md) |
| `norman-expression` | **138.564**. Promotion not met: Gate 6 fails on speed, about 1.75x slower than the v1 kernel, while 157x smaller gzipped. 23,560 parameters and 44.0 KB gzip | Measured singles and optional measured pairs in K562 CRISPRa, used to predict population-mean log2 expression changes. [Norman model card](docs/norman/MODEL_CARD.md) |
| `emeraldbay-chem` | **458.637**, with ZERO **208.31** and CPA_STYLE **361.88** against the weak ADD anchor. All four gates passed, **PROMOTE**. The historical export contains 70,140 parameters and the complete fitted footprint counts 82,105. | Assay-matched single-compound expression and compound features, used to predict population-mean expression changes for chemical pairs. [EmeraldBay model card](docs/emeraldbay/MODEL_CARD.md) |

The published v1 expression checkpoints lacked honest held-out pair scores. For Norman, 27 of the 40 sealed pairs overlapped the original checkpoint’s training set, and the original expression hypothesis was recorded as failed. The blind refit of the v1 kernel scored 116.434. The EmeraldBay v1 record specifies `combination_outcomes_included:false`, `formal_guarantee:false`, and `diagnostic_only_no_coverage_guarantee`.

Opal-FewShot is a 7-member tree ensemble over 84 pair features, in a 568.4 KiB JSON file. Inference uses NumPy and pandas. The 9-feature baseline is available in `release-assets/fewshot/nine-feature-baseline.json`.

Opal-FewShot uses 84 features. Opal builds 17 from single-gene scores, the bundled pair priors and the DepMap cache, and zero-fills missing optional inputs. [The open-priors builder](tools/build_open_priors.py) computes 12 optional inputs. [The full feature builder](tools/build_c8_features.py) writes all 67 optional columns and implements 62 from user-downloaded sources. The yeast interaction and four UniProt annotation columns stay at zero. The research box recorded this leave-one-lab-out ablation on clean16. It was not re-run in this repository.

Errors are MSE relative to MID. Baseline ratios, lab wins and worst-lab ratios use the 9-feature baseline. GM denotes geometric mean. The full-feature row uses the research box's inputs. The checkout's builder leaves five optional columns at zero, so it cannot reproduce that tier on its own.

| Setting | Populated / zero-filled | Clean k = 5–50 | Clean vs baseline | 10% corruption | Corrupted vs baseline | Lab wins | Worst lab vs baseline | k = 0 original GM / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Built-in only | 17 / 67 | 0.4986 | 0.9493× | 0.5432 | 0.8388× | 10/16 | HARLE25 1.1507× | 0.9973 / 1.0050 |
| With open priors | 29 / 55 | 0.4953 | 0.9430× | 0.5392 | 0.8327× | 11/16 | HARLE25 1.1238× | 0.9955 / 1.0022 |
| Full features | 84 / 0 | 0.4297 | 0.8181× | 0.4712 | 0.7276× | 13/16 | SLC25 1.0121× | 0.9855 / 1.0000 |

At k = 0, sign flips and a +1.5 shift gave GM and maximum MSE ratios of 1.0000 at the displayed precision for all tiers. With 3× scaling, GM / max was 0.9991 / 1.0016, 0.9985 / 1.0006 and 0.9877 / 1.0000, respectively.

The research box reports that its trainer, [`tools/train_c8.py`](tools/train_c8.py), reproduces `release-assets/fewshot/opal-fewshot.json` bit-for-bit on the 16 clean16 labs with `python tools/train_c8.py --cache clean16_cache_84.pkl --out release-assets/fewshot/opal-fewshot.json`. Training requires NumPy, pandas, scikit-learn and LightGBM. The training cache is not included. A rebuild here ran the trainer end to end on the public pair table and the rebuilt features, but did not reproduce the shipped file. The `epi_std` training target is now defined in the trainer's docstring and the usage guide, so that is no longer the gap; what remains is the cache, which is not redistributed, and the research box's cohort table, which differs from the public one (see the [replication report](docs/replication/REPLICATION.md#local-rebuild-of-the-features-and-the-trainer)). See the [usage guide](docs/usage.md#retrain-the-weights) for the cache layout.

Opal v2 is a research tool. It is not for clinical use, and predicted hits need experimental validation. Code and weights are under the [GPL-3.0-only licence](LICENSE) (see [License](#license)).

## How it works

Opal-FewShot is a 7-member tree ensemble (3 LightGBM L2, 2 histogram gradient boosting, 2 LightGBM Extra Trees) with pure NumPy tree evaluation. The per-line calibrator averages 9 Bayesian model blocks with different degrees of freedom over a bounded 5 × 8 prior-scale and noise grid. It uses 2 Huber steps, 1 Tukey step and a gene-propensity term with κ = 3.

Featurize the whole screen together so the epistasis score is centred over every pair. The KO prior uses `para_frac`, the mean of the paralogue flag `par20` over the screen, as established by the research box.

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

Opal-FewShot needs `depmap_24q4_features.npz` (78 MB). It is not stored in git, the wheel or the sdist. Get it in one of two ways:

- **Download** the cache from the [Opal v2.0.0 GitHub release](https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0). The cache is 78,067,508 bytes and its SHA-256 is `c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463`. The [CPU example](examples/quickstart.py) runs from a checkout.
- **Rebuild** it: download `CRISPRGeneEffect.csv` and `CRISPRInferredCommonEssentials.csv` from DepMap 24Q4 (figshare+ 27993248, CC BY 4.0), then run

  ```bash
  python tools/build_depmap_cache.py DEPMAP_DIR src/data/depmap_24q4_features.npz
  ```

Put the release asset in `src/data/`. Set `OPAL_DEPMAP_CACHE` to its full path to override that default. If the cache is missing, `quickstart` and `check` stop with a message that includes the rebuild command above. Both commands check the release hash. The [Python API](docs/usage.md#predict-your-own-screen) can load a locally rebuilt cache whose archive hash differs.

The original build of the cache has sha256 `d0dc217b4a6996c216f0ef1244a8a248ab819dbaeb5eb4a8c95d5ee2d3c80071`. Its four arrays (`Zs`, `mu`, `genes` and `ce`) are byte-for-byte identical to the release asset's; only the zlib container differs. A rebuild of your own may also hash differently, depending on the numpy and zlib versions.

## Quickstart

```bash
python main.py quickstart
```

This runs [the quickstart](examples/quickstart.py) on 765 paralogue pairs in HCT116 cells from SHEN26. It calibrates on 20 measured pairs and predicts the other 745 using the 17 built-in features. The result illustrates one draw. The `quickstart` and `check` commands need a checkout.

To predict your own screen:

```python
import os
import numpy as np, pandas as pd
from opal.fewshot import Opal, DepMapFeatures, PairPriors

# One row per gene pair: a, b, sa, sb, and y (empty where you did not measure the pair)
screen = pd.read_csv("my_screen.csv")
screen["lab"] = "MY_SCREEN"
screen["key"] = np.where(screen.a < screen.b, screen.a + "|" + screen.b, screen.b + "|" + screen.a)

model = Opal.from_json("release-assets/fewshot/opal-fewshot.json")   # Opal-FewShot, a release asset
depmap = DepMapFeatures.from_cache()                 # OPAL_DEPMAP_CACHE, else src/data/
priors = PairPriors.load()

# Pass the WHOLE screen: the epistasis score is centred over every pair you give it.
# Optional: load external.csv.gz with index_col="key" and pass external= to featurize.
X = model.featurize(screen, priors.for_pairs(screen.a, screen.b), depmap=depmap)
model.calibrate(X[X.y.notna()])                      # your ~20 measured pairs
rest = X[X.y.isna()].copy()
rest["pred"] = model.predict(rest)
rest["lo90"], rest["hi90"] = model.interval(rest, alpha=0.1)
rest["strong_negative"] = model.strong_negative_score(rest)
```

`sa`, `sb` and `y` are log2 fold changes divided by the screen's scale, c = −(5th percentile of single-gene log2 fold changes). [Usage](docs/usage.md) and the [model card](docs/fewshot/MODEL_CARD.md) describe the inputs, outputs and switches.

## Results

The following results were recorded by the research box, not re-run here. All used 84 features.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

For the `fewshot` track, the recorded overall scores were 157.446 on the standard evaluation and 233.010 on the public-only evaluation.

The historical look counts, before the December descriptive re-looks, were 4 pre-lock and 24 post-lock locked-test sessions, about 17 SHEN26 looks, and 5 and 4 looks on two other spent holdouts, with additional exploratory training use on the former. A further descriptive look at the public test and SHEN26 tables took place on 26 Dec 2026.

## Known losses

- Opal-FewShot lost to the 9-feature baseline on clean GSE343308 (1.0397×) in a retrospective diagnostic. On the public-only growth test split, the k = 5 score was 0.3681× MID versus 0.2623× for the baseline.
- With no external feature tables, Opal uses 17 of its 84 inputs. The research box recorded a smaller gain over the 9-feature baseline than with full inputs, and the built-in-only error on HARLE25 was 1.1507× the baseline.
- The 9-feature baseline lost to frozen ADD on near-additive screens, to ADD + k-shot on a locked-test screen and on NAJM18 at k ≤ 10 (0.047 vs 0.027× MID), and to frozen MIN on a CRISPRi holdout at k = 5. It narrowly lost to MID + k-shot on SHEN26 at k = 5 in an earlier comparison (1.003×), and tied MID + k-shot within noise on HORLBECK18 and IN4MER24.
- The Opal v1 architecture refit on the same measured pairs beat the earlier build at k = 10 on the locked test (0.493 vs 0.529× MID). The earlier zero-shot candidate failed (1.247× MID).
- Baseline evidence puts strong-negative interval coverage at about 0.33 for nominal 90% intervals. The baseline's strong-negative ranking failed to beat MID on the locked test. The baseline held-out-gene task uses a 4-parameter within-lab regression.

The [model card](docs/fewshot/MODEL_CARD.md) records four errata and the model’s evaluation limits.

## Repository layout

| Path | Content |
| --- | --- |
| `src/` | The `opal` package. Inference lives in `fewshot.py` (human gene-pair depletion), `norman.py` and `norman_expression.py` (Norman expression), `growth.py` (assay-scale growth), `emeraldbay.py` (chemical expression) and `chem.py` (chemical combination growth). |
| `release-assets/fewshot/` | `default.json` (the Opal v2 model), `nine-feature-baseline.json` (the 9-feature single-tree baseline), the 15-parameter `prior_only.json`, and the baseline's seed-ensemble members in `ensemble/` |
| `src/data/` | Gene-pair priors, gene synonyms and their [attribution](src/data/ATTRIBUTION.md); the DepMap cache goes here |
| `examples/` | The quickstart and its example screen |
| `tests/` | Inference, integrity, symmetry and preregistration-lock tests for every track |
| `tools/` | The default trainer, cache and feature builders, release and end-to-end checks, footprint and task b checks, the public data-preparation scripts `tools/norman/prepare_data.py`, `tools/emeraldbay/prepare_data.py` and `tools/chem/prepare_data.py`, the rebuild check `tools/norman/verify_rebuild.py` and the external-comparison recovery `tools/norman/recover_external_comparison.py`, and one folder per track holding its locked preregistration |
| `release-assets/` | Separately distributed Norman, EmeraldBay, Growth and Chem checkpoints |
| `paper/` | The LaTeX manuscript: [`main.tex`](paper/main.tex), [`references.bib`](paper/references.bib), the `arxiv.sty` style file, and the built [`main.pdf`](paper/main.pdf). Rebuild with `cd paper && latexmk -pdf main.tex` |
| `docs/` | [Usage](docs/usage.md), [model card](docs/fewshot/MODEL_CARD.md), [preprint](docs/preprint.md) and [replication](docs/replication/REPLICATION.md); one folder per research track in [`docs/norman/`](docs/norman/MODEL_CARD.md), [`docs/growth/`](docs/growth/MODEL_CARD.md), [`docs/emeraldbay/`](docs/emeraldbay/MODEL_CARD.md) and [`docs/chem/`](docs/chem/MODEL_CARD.md), each holding a model card, a research record and its sealed receipts |

The [model card](docs/fewshot/MODEL_CARD.md) records known losses, errata and footprint. The [replication record](docs/replication/REPLICATION.md) covers local checks. See the [release notes](RELEASE_NOTES.md) and [changelog](CHANGELOG.md).

Earlier Opal releases (v0.1.x and v1.0.x), a different research programme on observed-single combinatorial responses, are kept in the git history and tags, for example [v1.0.3](https://github.com/TheTinyIntelLab/opal/tree/v1.0.3).

## License

Copyright (c) 2026 The Tiny Intelligence Project. Opal v2, both the code and the model weights in `release-assets/fewshot/`, is released under the GNU General Public License, version 3 only (`GPL-3.0-only`); see [LICENSE](LICENSE).

Ten of the 16 training labs for Opal-FewShot come from the SLKB deposit (GPL-3.0+). The research box recorded sources and licences for all 84 features in the [third-party notices](THIRD_PARTY_NOTICES.md).

## Citation

Use [CITATION.cff](CITATION.cff) to cite Opal v2, and cite the source studies for the data you use, including DepMap, STRING, Ensembl, Reactome, CORUM, GOA, BioGRID, gnomAD and UniProt. Arjun Vijay Prakash is responsible for the research and final text. No public DOI or arXiv identifier is claimed.
