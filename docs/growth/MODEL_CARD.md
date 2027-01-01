# Model Card — Growth (`Opal-Growth`)

- **Model name:** `Opal-Growth`, with the distilled `Compact-r64` and `Tiny-r32` variants, the `ColdStart-PPI` head and the G1 transfer calibrator (`opal.growth`).
- **Endpoint:** Pair fitness on the original assay scale for a digenic yeast SGA pair, from the two single-mutant fitness values.
- **Benchmark:** Sealed five-fold Kuzmin SGA (Kuzmin et al., *Science*, 2018), protocols G2-A (unseen pair, zero external data), G2-B (cold-start unseen query, MIT STRING v9.1 priors) and G1 (human-to-yeast transfer).
- **Code licence:** `GPL-3.0-only`. No upstream data, PPI networks or fitted checkpoints are redistributed.
- **Verdict:** **PROMOTE** for G2-A (all three variants) and G2-B. **REJECT** for G1 transfer, on the unrounded `k = 0` gate. Honest negatives are published below and in the [research record](RESEARCH_RECORD.md).

### Recorded identifiers

The plain name is what this repository calls the model. The sealed preregistration, the frozen receipts and the Opal-Bench leaderboard record the identifier in the right-hand column, and those bytes are hash-locked, so they keep it. Both names mean the same model.

| model | identifier in the sealed records |
| --- | --- |
| `Opal-Growth` | `OpalV3-Growth-CoComplex-Full` |
| `Opal-Growth-Compact-r64` | `OpalV3-Growth-Compact-r64` |
| `Opal-Growth-Tiny-r32` | `OpalV3-Growth-Tiny-r32` |
| `Opal-Growth-ColdStart-PPI` | `OpalV3-Growth-ColdStart-PPI` |
| `Opal-Growth-Transfer` | `OpalV3-Transfer` |

**Honest negative — stress-test loss.** `Opal-Growth` overfits at synthetic label noise σ = **0.05** and **0.10**, and with only **10%** of training data. Its RMSE versus Aniso-r32 was **0.05906 vs 0.05687**, **0.08849 vs 0.06969**, and **0.06374 vs 0.06311**, respectively. Adaptive Marchenko–Pastur λ scaling remains future work. The research record lists the four further DEV negatives: heteroscedastic `sd`-EM weighting, full row/column variance normalization, G2-B PSD PPR-KRR and sick-mutant activity scaling.

## Sealed five-fold Kuzmin SGA, G2-A

These fits used zero external data. Sizes are compressed benchmark representations.

| Model | RMSE | Index | GI r | AUROC | AUPR | Gzip | Fit | Symmetry residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Opal-Growth | **0.05005 ± 0.00051** | 158.08 | 0.6019 | 0.8861 | 0.4270 | 245.4 KB | 1.19 s | 0.0e+00 |
| Compact-r64 | 0.05102 | 152.11 | 0.5826 | 0.8782 | 0.4102 | 85.0 KB | 1.20 s | 0.0e+00 |
| Tiny-r32 | 0.05250 | 143.61 | 0.5501 | 0.8622 | 0.3786 | 44.0 KB | 1.19 s | 0.0e+00 |
| Aniso-r32 | 0.05376 | 137.00 | 0.5145 | | | 93.7 KB | | |
| HistGBDT | 0.05719 | | | | | 533 KB | | |
| RandomForest | 0.05841 | | | | | 10.9 MB | | |
| Multiplicative null | 0.06292 | | | | | | | |

Tiny-r32 beats Aniso-r32 at less than half the compressed size. `Opal-Growth`'s **GI r = 0.6019** exceeds the experimental reciprocal replicate correlation of **0.5592**, measured on **8,814 unordered ORF pairs** screened in both directions. Pooling interaction profiles averages out single-plate measurement noise, which is consistent with the model exceeding the observed agreement between the two screening directions. The two correlations measure different quantities.

## Cold-start G2-B and human-to-yeast G1

Cold-Start PPI scored **0.05949 RMSE** against the prior ceiling of **0.06236**. The MIT-licensed input distribution uses STRING v9.1 from **2013**, which predates the **2018** Kuzmin screen and rules out temporal leakage from that screen into the network version used.

G1 transfer reached **0.06321 ± 0.00046 RMSE** at `k = 20`, from **0.06934 ± 0.00931**, and **0.06291** at `k = 500`, beating the **0.06292** multiplicative baseline. In the [research record](RESEARCH_RECORD.md), zero-shot MID scored **0.06562** versus **0.06292** for multiplicative, and the human prior scored **0.07049**. Removing collinear GBM features brought RMSE to **0.06718 ± 0.00675** at `k = 20`. Strain-level under-shrinkage added **0.00063** RMSE at `k = 100` and **0.00126** at `k = 500`.

**Locked H-G1 verdict is REJECT.** At `k = 0`, transfer matches the multiplicative null at `0.06292385749939415` RMSE, above the literal `0.06292` gate before rounding.

## Package API and records

Use `from opal.growth import OpalGrowthCoComplex` with `variant="full"`, `"compact-r64"`, or `"tiny-r32"`. Construct it with the query and array vocabulary sizes, then call `fit(pairs, singles, outcomes)` and `predict(pairs, singles)`. `pairs` has fixed zero-based query and array columns. `singles` has two fitness values in either order and `outcomes` is the measured pair fitness vector. Use the original assay fitness scale. The reported symmetry swaps the single-fitness inputs while preserving the query/array assay roles.

### Known limitation: one row per (query, array) cell

`OpalGrowthCoComplex.fit` stores stage-1 residuals with `R_raw[query, array] = res`. Fancy-index assignment keeps the last write, so if two training rows describe the same (query, array) cell, the surviving residual is whichever row came last and the fit depends on the order the rows are supplied in. The row and column scaling divides by `Obs.sum(...)`, which counts each cell once, so one measurement per cell is the input shape the surrounding arithmetic expects.

On that intended shape the fit is exactly order-independent: permuting the training rows moves predictions by `1e-16`, which is floating-point noise. On a synthetic 400-row screen deliberately built with 42 to 67 repeated cells, the same permutation moves predictions by `6.9e-2` to `7.4e-2` against a fitness scale of about `1.15`, roughly 6%. Both facts are pinned by tests in [tests/test_tracks.py](../../tests/test_tracks.py).

Aggregating repeats rather than dropping them would be identity on duplicate-free input, so it cannot be validated either way from this checkout: whether the Kuzmin screen used for the sealed run contains repeated cells cannot be determined here, and if it does, changing the semantics would move the sealed figures above. The behaviour is recorded as a limitation rather than changed under a released model. Callers should aggregate repeated cells before calling `fit`.

`growth_ppi_features` builds Cold-Start features and query similarities from caller-supplied STRING channel matrices and strain-to-gene mappings. Feed its outputs to `OpalGrowthColdStartPPI`, which fits on observed queries and predicts on held-out queries. `fit_predict_growth_transfer` takes calibration singles, calibration outcomes and query singles, and returns the multiplicative anchor at `k = 0`.

The [preregistration](../../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.md), [SHA-256 lock](../../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.sha256.json), and confirmation receipts ([seed 0](receipts/results_growth_v3_frontier.json), [seed 999](receipts/results_growth_v3_frontier_rep.json)) document the research run. No upstream data, PPI networks or fitted v3 checkpoints accompany the code. The historical growth track is documented in the [Opal v2 model card](../model_card.md).
