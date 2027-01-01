# Model Card — EmeraldBay (`Opal-EmeraldBay`)

- **Model name:** `Opal-EmeraldBay` (`opal.emeraldbay.OpalEmeraldBay`)
- **Endpoint:** Contextual population-mean expression-effect prediction for two-drug chemical combinations (`log2(1 + 10000 * x / libsize)`, combination minus matched `DMSO_TF` vehicle control) over 1,024 Ensembl genes (also verified on 2,048 genes).
- **Benchmark track:** `emeraldbay-chem` (standalone Opal-Bench track; never averaged with `growth` or `norman-expression`).
- **Code & weights licence:** `GPL-3.0-only`. No upstream dataset or raw single-cell data is redistributed.
- **Verdict:** **PROMOTE**. All four preregistered gates passed on the 12 sealed cell lines. The corrected sealed score is **458.64**, with **ZERO 208.31** and **CPA_STYLE 361.88** against the weak ADD anchor. DEV cross-validation scored **430.63**, and the secondary 2,048-gene sealed check scored **411.38**.

### Recorded identifiers

The plain name is what this repository calls the model. The sealed preregistration, the frozen receipts and the Opal-Bench leaderboard record the identifier in the right-hand column, and those bytes are hash-locked, so they keep it. Both names mean the same model.

| model | identifier in the sealed records |
| --- | --- |
| `Opal-EmeraldBay` | `OPAL_V2_EMERALDBAY` |

`OPAL_V1_EMERALDBAY` is the earlier entrant on this track, kept as a published row. Both identifiers are also the filenames of the sealed receipts in [`receipts/`](receipts/), which `tools/emeraldbay/` reads directly.

## 1. Architecture (Problem-First Inductive Biases)

The installed API canonicalizes both complete drug inputs before fitting, adaptation, and prediction, giving exactly equal predictions under reversal. The historical benchmark used the original operation order and measured a maximum absolute difference of `1.1e-16`. The model starts from measured single-drug effects, uses Hill curves to estimate effects at unmeasured doses, and learns a gated combination residual.

1. **Stage 1 — Universal Denoised Symmetric Physics Backbone (generalizes across unseen contexts, unseen combinations, unseen drugs, and unseen doses):**
   - Projects single-drug effects onto a 24-dim single-drug transcriptional manifold `Us` (fitted strictly on training contexts' singles) and denoises known drugs via latent-space projection gain `gain_A(c) = <z_A(c), mu_A> / (||mu_A||^2 + 1e-4)`, clipped to `[-0.5, 3.0]` (smoothly falling back to `Us`-projected singles for unseen drugs).
   - Combines raw and denoised singles with a per-gene Empirical-Bayes shrunk symmetric linear combiner (`lam_gene = 200.0` toward a global 7-parameter prior) over `[S_den, |A_den - B_den|, max_abs(A_den, B_den), bliss(A_den, B_den), loewe_isobole(A_den, B_den), S_raw, 1]`.
   - For unseen doses (Track D), estimates missing single-drug effects via per-(context, drug) Hill-curve interpolation (`n = 0.75`).
2. **Stage 2 — Dose-Aware Similarity-Gated Low-Rank FiLM Synergy Residual:**
   - Learns a separate 24-dimensional residual basis `Ur` on `R = Y - P_phys`. In Cycle 4, a separate basis improved the DEV score by 31.5 points over the shared-basis candidate.
   - Predicts low-rank synergy from symmetric latent singles (`zA+zB, |zA-zB|, zA*zB`), symmetric RDKit ECFP4 + physchem + target/MOA features (`fA+fB, fA*fB`), basal `DMSO_TF` cell-line expression PCs `zc`, FiLM-style context-drug gating `(fA+fB) * tanh(zc)`, responsiveness gains, and log-doses.
   - Applies a dose-aware chemical-similarity gate `g(A, B, dA, dB) in [0, 1]` (`gate_bw = 0.12`, `dose_gate_bw = 0.25`) and gain-modulated Empirical-Bayes pair residuals (`pair_z0 + pair_zg * (gA + gB - 2)`). The gate shrinks the learned synergy correction as pairs and doses move away from training examples.
3. **Stage 3 — Principled Few-Shot Target-Context Adaptation (`k in {2, 5, 10}`):**
   - Fits a shrunk context amplitude gain `gamma_c` (`tau = 16.0`), an Empirical-Bayes residual shift in `Ur` weighted by latent residual variance (`tau = 8.0`), and a shrunk shift orthogonal to `Ur`. Sealed Track A MSE improved at each measured budget from zero to ten supports.

## 2. Sealed `emeraldbay-chem` Leaderboard (12 Unseen Cell Lines, 1,024 Genes)

The weak anchor `ADD` scores 100.00. ZERO scores 208.31 and CPA_STYLE scores 361.88. The standalone score is `100.0 / geom_mean(Track A MSE_ratio_vs_ADD at k=0, 2, 5, 10)`.
Note: `k = 20` and `k = 50` are `N/A` on exact-matched Track A because each EmeraldBay cell line has 15–17 exact-matched pairs (and <=41 total pairs).

| Rank | Entrant | Score | A(k=0) | A(k=2) | A(k=5) | A(k=10) | B (combo) | C (drug) | D (dose) | Top-50 DE MSE | Pearson r | Params | Gzipped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Opal v2 EmeraldBay** | **458.64** | **0.2278** | **0.2242** | **0.2160** | **0.2049** | **0.4202** | **0.4300** | **0.4096** | **0.0807** | **0.7267** | **70,140** | **125.2 KB** |
| 2 | `CPA_STYLE` | 361.88 | 0.2979 | 0.2847 | 0.2677 | 0.2568 | 0.5743 | 0.6470 | 0.4911 | 0.1375 | 0.5984 | 51,744 | 188.2 KB |
| 3 | `SINGLES_RIDGE` | 251.04 | 0.3942 | 0.4058 | 0.3988 | 0.3947 | 0.4531 | 0.4750 | 0.4116 | 0.1978 | 0.4025 | 3,072 | 11.2 KB |
| 4 | `DEEPCE_MULTIDCP_STYLE` | 247.08 | 0.4243 | 0.4124 | 0.3983 | 0.3849 | 0.8350 | 0.8969 | 0.7079 | 0.0808 | 0.5929 | 61,528 | 221.8 KB |
| 5 | `CHEMCPA_STYLE` | 244.09 | 0.4281 | 0.4173 | 0.4040 | 0.3904 | 0.7126 | 0.7347 | 0.6330 | 0.0904 | 0.5657 | 39,192 | 140.6 KB |
| 6 | `COMBOSC_STYLE` | 236.58 | 0.4428 | 0.4304 | 0.4165 | 0.4022 | 0.7112 | 0.7502 | 0.5811 | 0.1014 | 0.5372 | 35,872 | 130.3 KB |
| 7 | `LOEWE_EXPR` | 232.98 | 0.4328 | 0.4352 | 0.4280 | 0.4209 | 0.4355 | 0.4364 | 0.4314 | 0.2720 | 0.2620 | 2 | 0.0 KB |
| 8 | `OPAL_V1_EMERALDBAY` | 231.14 | 0.4339 | 0.4367 | 0.4343 | 0.4257 | 0.7328 | 0.7981 | 0.7227 | 0.1092 | 0.5404 | 1,864,704 | 6756.0 KB |
| 9 | `ZERO` | 208.31 | 0.4836 | 0.4886 | 0.4781 | 0.4702 | 0.4836 | 0.4836 | 0.4956 | 0.3141 | 0.0000 | 0 | 0.0 KB |
| 10 | `MID` | 200.14 | 0.5031 | 0.5033 | 0.4994 | 0.4929 | 0.5031 | 0.5031 | 0.5038 | 0.2671 | 0.2665 | 0 | 0.0 KB |
| 11 | `MAX_ABS` | 124.40 | 0.8055 | 0.8066 | 0.8024 | 0.8010 | 0.8055 | 0.8055 | 0.8003 | 0.3554 | 0.2405 | 0 | 0.0 KB |
| 12 | `BLISS_EXPR` | 101.13 | 0.9911 | 0.9887 | 0.9894 | 0.9860 | 1.0128 | 1.0144 | 0.9489 | 0.4319 | 0.2593 | 1 | 0.0 KB |
| 13 | `ADD` | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4092 | 0.2665 | 0 | 0.0 KB |

### Comparison with ZERO and CPA_STYLE

Raw `ADD` sums two noisy, vehicle-centered single-drug estimates. Predicting a zero expression change gave much lower MSE, so the table below compares Opal v2 EmeraldBay directly with `ZERO` and the strongest registered frontier-style baseline, `CPA_STYLE`.
| Baseline | A (k=0) | A (k=2) | A (k=5) | A (k=10) | B | C | D |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ZERO` | 0.4711 | 0.4588 | 0.4519 | 0.4357 | 0.8689 | 0.8892 | 0.8265 |
| `CPA_STYLE` | 0.7647 | 0.7874 | 0.8070 | 0.7976 | 0.7317 | 0.6646 | 0.8341 |

- **Context win rate on sealed Track A:** **12 / 12 unseen cell lines (100%)** vs `ADD`, and **95% bootstrap CI** `[0.1811, 0.2728]`.
- **Secondary 2,048-gene panel (sealed):** score `411.38`, Track A ratios `k=0: 0.2539`, `k=2: 0.2493`, `k=5: 0.2403`, `k=10: 0.2296`, `B = 0.4351`, `C = 0.4436`, `D = 0.4146`, `top50 = 0.0948`, `r = 0.7012`.

The `OPAL_V1_EMERALDBAY` score of **231.14** is the blind benchmark's v1-style baseline. The original Opal v1 release never had a valid held-out score for this endpoint. It recorded `combination_outcomes_included: false`, `formal_guarantee: false` and `diagnostic_only_no_coverage_guarantee`.

## 3. Historical footprint (Single-Thread CPU Worker)
- **Historical FP16 export:** `70,140` parameters. **Footprint erratum.** The complete 1,024-gene sealed fit contains `82,105` numeric values, or `164,210` raw bytes at FP16. This includes the fitted drug priors, centering and scaling statistics, gating reference arrays, pooled physics coefficients and residual variances omitted by the historical export.
- **Raw weight bytes:** `140,280 B` (`137.0 KB`)
- **Gzipped weight bytes:** `128,214 B` (`125.2 KB`); compressed `.npz` = `130,046 B`
- **Peak RAM:** `459.46 MB` (including full dataset loader)
- **Single-thread CPU fit time:** `0.27 s`
- **Single-thread CPU inference:** `0.12 ms / pair`
- **Historical pair-order symmetry max abs diff:** `1.1e-16`
- **Historical export size comparison:** The archived FP16 export is 54× smaller than the blind v1-style baseline archive. The full inference footprint comparison has not been established.

## 4. Limitations & Scope
- Predicts **population-mean** expression effects at the 5-day MOSAIC culture endpoint; does not model single-cell distributional variance, cell-cycle heterogeneity, or causal mechanisms.
- Requires measured single-drug profiles (at the target dose or another dose in the same cell line) and matched `DMSO_TF` vehicle controls. The 15 EmeraldBay pair conditions lacking one or both single-drug measurements (e.g., `Dabrafenib+Trametinib`, `Tipiracil+Trifluridine`, `Trastuzumab+Tucatinib`, `PF-06952229`) are outside this single-anchored scope.
- Tracks B and C cover eight matched families and ten matched drugs, respectively. Opal v2 EmeraldBay led the registered baselines on all-gene MSE in both tracks. Assessing extrapolation to arbitrary novel scaffolds requires broader multi-study combination screens.

## 5. Provenance and licences

The model uses population-mean expression effects derived from Tahoe Therapeutics / Tahoe Bio's `tahoebio/EmeraldBay` dataset, pinned to revision `f2a0be6b02f731553657f0115c345b20bb020ede`. The benchmark used all 116 shards, totalling 1,831,648 cells. The pinned dataset card YAML declares `license: cc-by-4.0` and the same revision's `LICENSE.md` reads `CC0 1.0 Universal`; we attribute Tahoe Therapeutics / Tahoe Bio under the stricter CC BY 4.0 terms. [Pinned dataset card](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/README.md) · [Pinned licence](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/LICENSE.md)

The code and weights are GPL-3.0-only. The release carries the historical weights export, benchmark checksums and evaluation records. The aggregate expression NPZ, group-count index, upstream metadata, embeddings and raw upstream data are excluded. [GPL-3.0-only licence](../../LICENSE) · [Historical weights export](../../release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz)

### External replay inputs

The research handoff included the two aggregate files. Its raw drug and cell-line metadata Parquets were missing and were recovered separately from the pinned revision. The replay verifies all four digests before loading the data.

| File | SHA-256 |
|---|---|
| `emeraldbay_full_2048.npz` | `24bece9cf7de2dd70f9743c033f3e1607fbbd03c34531072e5ae5ed3c6191df4` |
| `group_counts.parquet` | `54a3deaee2a45363a94594d69d64e0cdac1044e6bc87def534528d032c6796b7` |
| `metadata/drug_metadata.parquet` | `0c2dde239e719e418db765f391cc64bc940bfee64cda128a26a5b2a64f34864d` |
| `metadata/cell_line_metadata.parquet` | `8cd0e9198b2ea94c2e11cc6a5fbe1e6fb9681905bf489566c18ee29373f40cd2` |

[Pinned drug metadata](https://huggingface.co/datasets/tahoebio/EmeraldBay/resolve/f2a0be6b02f731553657f0115c345b20bb020ede/metadata/drug_metadata.parquet) · [Pinned cell-line metadata](https://huggingface.co/datasets/tahoebio/EmeraldBay/resolve/f2a0be6b02f731553657f0115c345b20bb020ede/metadata/cell_line_metadata.parquet)

## 6. Package API

```python
from opal.emeraldbay import OpalEmeraldBay

model = OpalEmeraldBay(dataset).fit(training_records)
zero_shot = model.predict(query_records)
few_shot = model.adapt(support_records).predict(query_records)
model.reset_adapt()
```

Use the same ordered gene panel for all vectors. Pass a dataset object with these attributes and method.

| Field | Contract |
|---|---|
| `n_genes` | Number of genes in the panel. |
| `controls[context]` | Basal matched vehicle expression, shape `(n_genes,)`. |
| `singles[context][(drug, dose)]` | Measured single-drug effect relative to the vehicle, shape `(n_genes,)`. |
| `drug_feats[drug]` | A finite feature vector of fixed width for every queried or fitted drug. |
| `estimate_single(context, drug, dose, *, mode, hill_n)` | Returns the single-drug effect vector if a record omits measured profiles. The model requests `mode="hill"` and defaults to `hill_n=0.75`. |

Each record supplies `context`, `drug_a`, `dose_a`, `drug_b`, and `dose_b`. Include both `y_a` and `y_b` for measured single-drug profiles, or omit both to use the dataset estimator. Fitting and adaptation also require the observed pair effect vector `y`. Keep support records specific to the target context and reset adaptation before switching contexts. A successful refit resets adaptation as well. Swap the drug, dose and single-drug vector together when reversing a pair. Predictions are exactly equal under this reversal, including when the training or support records are reversed.

## 7. Verify the weights export

```python
from opal.emeraldbay import load_weights_export

arrays = load_weights_export("release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz")
```

The loader verifies SHA-256 `469f6cc13e48296cb382b1b756652e66533ee472184318881cb054bf1ee8ed2b` before opening the archive with pickle disabled. It returns the historical FP16 arrays for inspection. The archive omits fitted normalization statistics, lookup keys, the gating reference context, and adaptation state, so inference requires fitting from a dataset.

## 8. Records

The [research record](RESEARCH_RECORD.md) carries the named DEV cycles, the published negatives and the post-confirmation reproducibility fix, and it holds the replay instructions. The [track specification](../../tools/emeraldbay/TRACK_SPEC.md), the [spent-holdout ledger](SPENT_HOLDOUT_LEDGER.json) and the [sealed receipts](receipts/OPAL_V2_EMERALDBAY__sealed.json) stay frozen.
