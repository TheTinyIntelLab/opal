---
license: gpl-3.0-only
library_name: opal-research
pipeline_tag: tabular-regression
tags:
- biology
- genomics
- crispr
- genetic-interactions
- synthetic-lethality
- few-shot
- empirical-bayes
- tabular-regression
datasets:
- opal-bench
metrics:
- mse
model-index:
- name: Opal v2
  results:
  - task:
      type: tabular-regression
      name: Gene-pair growth prediction, leave-one-lab-out, k = 5–50
    dataset:
      type: opal-bench
      name: 16 licence-clean development labs, with all 84 features
    metrics:
    - type: mse
      name: Geometric mean MSE relative to MID, as recorded by the research box
      value: 0.42968
---
# Model card: Opal-FewShot
*Tiny Intelligence Lab · stone series Opal · released · 2027-01-02 · code and weights under the repository's [GPL-3.0-only licence](../../LICENSE) · data per-source ([ATTRIBUTION.md](../../src/data/ATTRIBUTION.md), [licence status](../../THIRD_PARTY_NOTICES.md#licence-status))*

Use `Opal.from_json` from `opal.fewshot` to load either weights file. Neither ships inside the package: both are release assets in [`release-assets/fewshot/`](../../release-assets/fewshot/), with a `SHA256SUMS.txt` beside them. The [usage guide](../usage.md) has runnable examples.

This card covers `Opal-FewShot`, with a locked score of **157.446** at **193.9 KiB gzip**. It is one of five tracks, none of them a default; the others have independent cards and metrics.

`Opal-FewShot` is scored under the frozen benchmark track id `growth`, which the locked preregistrations name and whose bytes cannot change. That id belongs to this model, on human gene-pair depletion screens. It is **not** [`Opal-Growth`](../growth/MODEL_CARD.md), which is the digenic yeast SGA model on a different assay. Read `growth` as the track id and `Opal-Growth` as the yeast model. [Norman expression](../norman/MODEL_CARD.md) · [EmeraldBay chemical expression](../emeraldbay/MODEL_CARD.md)

## Opal-FewShot (read first)

Opal-FewShot, in `release-assets/fewshot/opal-fewshot.json`, was trained on 16 licence-clean labs. It is a 7-member tree ensemble (3 LightGBM L2, 2 histogram gradient boosting, 2 LightGBM Extra Trees) with pure NumPy tree evaluation. The per-line calibrator averages 9 Bayesian model blocks with different degrees of freedom over a bounded 5 × 8 prior-scale and noise grid. It uses 2 Huber steps, 1 Tukey step and a gene-propensity term with κ = 3.

Opal-FewShot uses 84 features. Opal builds 17 from single-gene scores, the bundled pair priors and the DepMap cache, and zero-fills missing optional inputs. [The open-priors builder](../../tools/build_open_priors.py) computes 12 optional inputs. [The full feature builder](../../tools/build_c8_features.py) writes all 67 optional columns and implements 62 from user-downloaded sources. The yeast interaction and four UniProt annotation columns stay at zero. The research box recorded this leave-one-lab-out ablation on clean16. It was not re-run in this repository.

Errors are MSE relative to MID. Baseline ratios, lab wins and worst-lab ratios use the 9-feature baseline. GM denotes geometric mean. The full-feature row uses the research box's inputs. The checkout's builder leaves five optional columns at zero, so it cannot reproduce that tier on its own.

| Setting | Populated / zero-filled | Clean k = 5–50 | Clean vs baseline | 10% corruption | Corrupted vs baseline | Lab wins | Worst lab vs baseline | k = 0 original GM / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Built-in only | 17 / 67 | 0.4986 | 0.9493× | 0.5432 | 0.8388× | 10/16 | HARLE25 1.1507× | 0.9973 / 1.0050 |
| With open priors | 29 / 55 | 0.4953 | 0.9430× | 0.5392 | 0.8327× | 11/16 | HARLE25 1.1238× | 0.9955 / 1.0022 |
| Full features | 84 / 0 | 0.4297 | 0.8181× | 0.4712 | 0.7276× | 13/16 | SLC25 1.0121× | 0.9855 / 1.0000 |

At k = 0, sign flips and a +1.5 shift gave GM and maximum MSE ratios of 1.0000 at the displayed precision for all tiers. With 3× scaling, GM / max was 0.9991 / 1.0016, 0.9985 / 1.0006 and 0.9877 / 1.0000, respectively.

The research box reports that its trainer, [`tools/train_c8.py`](../../tools/train_c8.py), reproduces `release-assets/fewshot/opal-fewshot.json` bit-for-bit on the 16 clean16 labs with `python tools/train_c8.py --cache clean16_cache_84.pkl --out release-assets/fewshot/opal-fewshot.json`. Training requires NumPy, pandas, scikit-learn and LightGBM. The training cache is not included. A rebuild here ran the trainer end to end on the public pair table and the rebuilt features, but did not reproduce the shipped file. The `epi_std` training target is now defined in the trainer's docstring and the usage guide, so that is no longer the gap; what remains is the cache, which is not redistributed, and the research box's cohort table, which differs from the public one (see the [replication report](../replication/REPLICATION.md#local-rebuild-of-the-features-and-the-trainer)). See the [usage guide](../usage.md#retrain-the-weights) for the cache layout.

With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

Pass the whole screen to `featurize` so it can centre epistasis scores across all pairs. The research box established that `para_frac`, which controls the KO prior mixture, is the mean of the paralogue flag `par20` over that screen.

The file SHA-256 is `3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7`. The JSON is 582,069 bytes (568.4 KiB raw, 193.9 KiB gzip). The research box recorded 615.6 MB peak RSS, about 1.6 s for the first warm-start featurization and 4.5 ms median CPU for calibration at k = 20. On Windows, the checkout's 1,030-pair development example with 20 measured pairs and intervals used 1,333.3 MiB peak working set and 15.88 s CPU in the built-in-only configuration. See the [local footprint record](../replication/recorded_results/footprint.jsonl) for measurements from this checkout.

The 9-feature baseline stores 496 learned parameters and 5 CRISPRi centre values in 18,635 bytes. The recorded baseline workflow used about 285 MiB peak RSS and about 1.5 s CPU. Its trainer uses scikit-learn, and runtime inference uses NumPy and pandas. The [feature-availability ablation](../preprint.md#feature-availability-ablation) records how Opal-FewShot scored with each feature set, and the [feature inventory](../../src/data/ATTRIBUTION.md) records the research box’s source and licence audit.

## Evidence

Recorded by the research box, not re-run here. All results used 84 features.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

The lab with the largest relative loss was SLC25 (1.0121×). The held-out paralogue-only assay family also lost (1.0036×). The largest k = 0 error ratio to MID was 1.00000 across the 4 registered stress regimes, and reached 1.10279 in a separate adversarial diagnostic.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

On GSE154112, the k = 0 score was 0.99859× MID pooled, with a maximum of 1.00000 across screens. The clean evaluation compared 15 models. Opal v2 had lower pooled clean MSE than the baseline, with higher mean clean MSE on two of the four screens.

See the [preprint](../preprint.md) for the registration results and study history.

## Known losses

- Opal-FewShot lost to the 9-feature baseline on clean GSE343308 (1.0397×) in a retrospective diagnostic. On the public-only growth test split, the k = 5 score was 0.3681× MID versus 0.2623× for the baseline.
- With no external feature tables, Opal uses 17 of its 84 inputs. The research box recorded a smaller gain over the 9-feature baseline than with full inputs, and the built-in-only error on HARLE25 was 1.1507× the baseline.
- The 9-feature baseline lost to frozen ADD on near-additive screens, to ADD + k-shot on a locked-test screen and on NAJM18 at k ≤ 10 (0.047 vs 0.027× MID), and to frozen MIN on a CRISPRi holdout at k = 5. It narrowly lost to MID + k-shot on SHEN26 at k = 5 in an earlier comparison (1.003×), and tied MID + k-shot within noise on HORLBECK18 and IN4MER24.
- The Opal v1 architecture refit on the same measured pairs beat the earlier build at k = 10 on the locked test (0.493 vs 0.529× MID). The earlier zero-shot candidate failed (1.247× MID).
- Baseline evidence puts strong-negative interval coverage at about 0.33 for nominal 90% intervals. The baseline's strong-negative ranking failed to beat MID on the locked test. The baseline held-out-gene task uses a 4-parameter within-lab regression.

The baseline also showed sensitivity to dropping a training lab (NAJM18 error reached 1.154× when TANG22 was dropped). The historical Tukey fit was slightly worse than the no-Tukey fit on NAJM18 (1.0065×), HARLE25 (1.0055×), ITO21 (1.005×) and BURGOLD25 at k = 5 (1.024×). The no-Tukey fit in turn trailed classic calibration on the locked test at k = 5 (1.021×), on BURGOLD25 (1.044×), on ITO21 in development (1.048×), and on other spent single-lab holdouts. The baseline also trailed the 22-lab build on SHEN26 at k = 20 (1.029×).

## Errata

1. The locked-test BURGOLD25 builder used an incorrect table. The historical baseline was trained on the pre-fix table. A corrected retrain failed the registered per-lab non-inferiority gate, exceeding 1.02× on NAJM18 (1.097×), ITO21 (1.061×) and SPIDR25 (1.028×), even though the aggregate passed (1.0023× vs a 1.005 bound). Opal-FewShot exclude BURGOLD25 from training.
2. The first scoring of a restricted reserved holdout used an off-scale table. The licence restriction prevents publication of its individual scores.
3. The original DDR26 table was about 4× off-scale, superseding the small-k floor, interval and guard conclusions. At k = 5, the classic calibration scored 0.728× MID after correction, versus 1.014× before correction.
4. The claim that the 5-seed ensemble improved on development data is withdrawn. It passed the formal rule on only 1 of 10 sets.

## Holdout look counts and multiple testing

The historical look counts, before the December descriptive re-looks, were 4 pre-lock and 24 post-lock locked-test sessions, about 17 SHEN26 looks, and 5 and 4 looks on two other spent holdouts, with additional exploratory training use on the former. A descriptive re-look followed on 5 Dec 2026, and the public locked-test and SHEN26 tables were scored descriptively again on 26 Dec 2026. More than 50 historical pre-registered hypothesis families reused the development labs. The research-box ledger contains 10 spent holdouts, including GSE154112 after its one-shot evaluation. The [preprint](../preprint.md) records the study order.

## Licences and reproduction

Code and weights carry the repository's [GPL-3.0-only licence](../../LICENSE). The [third-party notices](../../THIRD_PARTY_NOTICES.md#licence-status) document the training sources and the research box's provenance audit for all 84 features, including [provenance notes](../../THIRD_PARTY_NOTICES.md#provenance-notes) on MSigDB (only C1, C2:CP:WIKIPATHWAYS, C3:TFT and H are used; none of the KEGG or BIOCARTA subcollections with extra terms), GenePT (the weights were trained on GenePT v0; v2 is the equivalent file; both are CC BY 4.0, and the embeddings were generated with OpenAI `text-embedding-ada-002`), scGPT (listed as MIT upstream, with no separate weights licence file in the checkpoint folder) and CORUM (CC BY 4.0 in its 2022 and 2024 papers, CC BY-NC 4.0 on its website About page). No data or embeddings from these sources are redistributed here. The [replication record](../replication/REPLICATION.md) distinguishes local inference checks from research-box measurements.
