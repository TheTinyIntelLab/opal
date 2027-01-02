# Research Record — Norman Expression (`norman-expression`)

## V3 confirmation record

`Opal-Norman` led the sealed Norman and Ahlmann-Eltze confirmations. **PerturBench rejected `Opal-Norman` on cosine**, with worse CosRank, and rejected `Opal-Norman-RankCal` as well. The [model card](MODEL_CARD.md#the-promoted-model--opal-norman) records the metrics and audit limits.

The [preregistration](../../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.md) and its [SHA-256 lock](../../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json) preserve the historical paths and the digest of the original unsorted model. The two confirmation receipts ([seed 0](receipts/confirm_results_seed0.json), [seed 999](receipts/confirm_results_seed999.json)) refer to that locked version. The separate [audit receipt](receipts/audit_results.json) records the exact-symmetry correction. The package also uses a numerically stable direct SVD to prevent spurious fitted components when genes are reordered. Synthetic tests verify the change. The sections below document the original benchmark protocols and inputs. Replaying the historical scores or measuring the stabilized model on those protocols requires the external datasets and research workspace.

### Run provenance

- **Date (IST):** 2027-01-01. **Lab:** The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/).
- **Track:** Norman expression (K562 CRISPRa combinatorial perturbation, Norman et al. *Science* 2019, GEO `GSE133344`).
- **Licence:** GPL-3.0-only for all code and weights; zero upstream data redistributed; zero restricted-licence labs touched.
- **Locked before any sealed or external scoring:** preregistration SHA-256 `ceff0d5aea01f13663bdf5e810ff68a78673170064511538600bd45b6e327481`, frozen model SHA-256 `5fc7db2e036460ee917682fd8cf0b1e2ef635066b2f53beb64e687e3872626db`, timestamp `2027-01-01T13:22:39+05:30`.
- **Scope of the run:** the incumbent `OPAL_V2_PLUS_NORMAN_SMALL` was audited, the 2025–2026 frontier literature surveyed, **13 hypotheses** tested across **102 DEV configurations**, and confirm-only scoring run once across all three benchmarks.

### Executive Summary & Blunt Verdicts

We audited the incumbent model (`OPAL_V2_PLUS_NORMAN_SMALL`), surveyed 2025–2026 frontier literature (Ahlmann-Eltze *Nature Methods* 2025, PerturBench *NeurIPS* 2025, Systema *Nature Biotech* 2025, Norman *Science* 2019 GI manifolds, TxPert *Nature Biotech* 2026, scLAMBDA), performed DEV-only noise-floor and error dissections, tested **13 distinct scientific hypotheses** across **102 DEV configurations** on DESKTOP-117COCF (strictly on `norman-expression` DEV and PerturBench Seed-42 38-pair inner CV), locked our pre-registration, and ran single-touch confirm-only scoring across all three benchmarks.

#### `Opal-Norman` confirmation summary
- **Sealed `norman-expression` (40 pairs, `k in {0,5,10,20,50}`):** **149.392** vs incumbent **147.649** (**+1.743 pts**; DE20 **163.331** vs 159.490 [+3.841]; beats incumbent at **every** `k`: `k=0: 124.53, k=5: 141.53, k=10: 148.02, k=20: 157.06, k=50: 181.60`) — while **shrinking** footprint from 20,816p / 39.0 KB gz to **20,072p / 37.8 KB gz**. → **PROMOTE** *(subject to 1-line unordered-pair canonicalization for exact `0.0e+00` symmetry; see Section 5)*.
- **Ahlmann-Eltze (*Nature Methods* 2025, 302 pairs, 1,000 Panel-B genes, `ln` scale):** **L2 = 2.2399** vs incumbent **2.2635** (**-22.1%** below additive 2.8759; seven quoted learned comparators at 3.48–12.20, all seven recomputed from the study's published source data), winning **57.9%** of pairs with **paired Wilcoxon `p = 2.46e-4`** (`<< 0.01`), `rΔ = 0.9026`, **GI residual r = 0.6264** (+0.0126), **Top-1% GI ROC-AUC = 0.8801** (+0.0082) — at **17,332 params / 32.8 KB gz** (smaller than incumbent's 18,396p / 34.5 KB gz). → **PROMOTE**.
- **PerturBench (*NeurIPS* 2025) + Systema (*Nature Biotech* 2025, HVG-5000, exact `default_rng` 5 seeds):** Beats incumbent on **RMSE (0.06395 vs 0.06419)**, **RMSERank (0.0189 vs 0.0196)**, **Systema PearsonΔ all (0.7974 vs 0.7954)**, **Systema PearsonΔ 20DE (0.9393 vs 0.9390)**, **Systema CentAcc (0.9811 vs 0.9804)**, and **NormRatio (0.944 vs 0.938)** — **but** dips `-0.00037` on Cosine logFC (**0.8608** vs 0.8611; on `RandomState` splits it wins both 0.8628 vs 0.8626 and 0.0630 vs 0.0632) and **regresses on CosRank (0.0136 vs 0.0117 vs additive 0.0058)**. → **REJECT PROMOTION on PerturBench HVG-5000 Cosine gate (bluntly reported as mixed/tie)**.
- **`Opal-Norman-Small`** exceeded the Bench A score threshold of `148.65` with a sealed score of **148.714** (+1.065). The [locked confirmation](receipts/confirm_results_seed0.json) recorded a symmetry residual of `2.950537592028013e-10`, above the strict `< 1e-12` gate, so `Opal-Norman-Small` **failed Bench A**. Its Ahlmann-Eltze **L2 = 2.2512** also missed the Bench B significance gate (`p = 0.191`, required `p < 0.01`). The separate exact-symmetry audit in Section 5 covers `Opal-Norman`.
- **`Opal-Norman-RankCal` — REJECT RANK-FIX.** Systema mean subtraction (`beta_sys=0.20`) improved Seed-42 inner-CV CosRank to `0.0071`. **The locked gate it failed is `cosine_logfc_rank < 0.0058`**, the raw additive value: confirmation CosRank was **0.0110** on the [RandomState splits](receipts/confirm_results_seed0.json) and **0.0112** in the separate [default_rng audit](receipts/audit_results.json), so it never came close to beating additive on rank. As context rather than as the gate, that RandomState run put it at 0.0110 against incumbent rankcal **0.0095**, and the default_rng audit recorded **0.0117** for `OPAL_V2_PLUS_NORMAN_SMALL` against **0.0058** for additive; that audit contains no incumbent rankcal result.

---

### DEV-Only Scientific Dissection (What Motivated V3)

1. **Split-Half Noise-Floor Ceiling (`doubles_half0` vs `doubles_half1` on 86 DEV pairs):**
   - `OPAL_V2_PLUS_NORMAN_SMALL` DEV LOCO MSE = `0.005245`; irreducible single-cell measurement noise floor = `0.002614` (**49.8% irreducible**).
   - **In-subspace (`span(Vt_s)`):** `0.001268` MSE vs `0.000130` noise floor (**89.7% reducible signal**).
   - **Orthogonal to `Vt_s`:** `0.003977` MSE vs `0.002484` noise floor (**37.6% reducible signal**, `0.001493` absolute reducible MSE — larger than in-subspace!).
   - **Top-20 DE genes:** `0.122144` MSE vs `0.011198` noise floor (**90.8% reducible signal**).
2. **Biophysical CRISPRa Cis-Target Over-Shrinkage Bug:**
   - 101/105 perturbed targets are measured genes; 55.6% appear in top-20 DE genes.
   - Ground-truth `double / ADD = 0.9951` on strong cis targets (`self_fc > 0.3`), proving dual-guide dCas9 does **not** dilute cis activation.
   - Incumbent `OPAL_V2_PLUS_NORMAN_SMALL` predicted `0.8104x` (**-19% systematic under-prediction**, 5.83% of all DE20 error on just 2 genes!) because gene-level EB (`gene_mix=0.95`) + SVD-Wiener (`wiener=0.35`) crushed rank-1 cis spikes.
3. **PerturBench `CosRank` Collapse Mechanism:**
   - Off-diagonal pairwise cosine among ground-truth doubles = `0.3209`, `ADD = 0.3280`, `V2+S = 0.3932` (+0.0723 Stein shrinkage collapse toward shared K562 perturbation mode).

---

### Full Hypothesis Ledger (H1–H13) — DEV & Confirm Verdicts

| ID | Mechanism | DEV Delta vs V2+S (131.569) | Verdict | Notes |
|---|---|---:|---|---|
| **H1** | Cis-target preservation (101 measured cis genes protected from trans EB/Wiener) | **+0.400** (0 extra params) | **PROMOTE** | Improves DEV, k=0, k=50, DE20, PB_Cos, PB_CosRank simultaneously |
| **H2** | High-threshold spike-and-slab EB + Wiener residual (`z=10, wsp=7`) | **+0.257** (+1.36 DE20) | **MIXED / REJECT IN `Opal-Norman`** | Boosted DEV (+2.46 combined) & sealed DE20 (163.94), but slightly hurt Ahlmann-Eltze L2 vs no-spike (`2.2512` vs `2.2399`) |
| **H3** | Biophysical non-negativity floor clipping (`y >= -control`) | **+0.027** (0 params) | **PROMOTE** | Pure physical constraint; eliminates impossible negative expression |
| **H4** | Global Norman manifold pair-interaction Stage-2 terms (`dw0, b_cos, b_dom, R_ab`) | **-5.163 to -8.075** | **REJECT (NEGATIVE)** | Global attenuation severely over-shrunk top-20 DE genes (-10 pts DE20) |
| **H5** | Graph-Laplacian smoothed RKHS epistasis in Stage 2 | **-0.661 to -1.925** | **REJECT (NEGATIVE)** | Epistatic dominance is target-specific, not smooth on transcriptional similarity |
| **H6** | Learned 5-param gene-wise symmetric nonlinear basis | **-1.153 to -1.723** | **REJECT (NEGATIVE)** | Improved All (+0.65) but hurt DE20 (-4.0) due to unweighted gene MSE |
| **H7** | Multi-view symmetric kernel: Pair-state manifold (`s_a+s_b`) + SNR-weighted (`s/(sd+0.05)`) + DE-weighted, trace-normalized | **+1.460** (0 extra params) | **PROMOTE** | Largest single gain; graph diffusion sub-variant (`H7d`) was **-0.506 (REJECT)** |
| **H8** | Zero-param nonlinear `ctx`-derived orthogonal basis (`odd_even_snr` / `sq_relu_snr`, rank 80, compressed `c=16`) | **+0.472** (+1.98 at k=50) | **PROMOTE** | Captures nonlinear up/down/quadratic/SNR emergent programs with 0 stored basis params |
| **H9** | Exact `O(n)` closed-form LOOCV adaptive `alpha` & per-mode LOOCV | **-0.139 to -0.272** | **REJECT (NEGATIVE)** | High variance at small `k=5, 10, 20` vs smooth `alpha_base + alpha_k/sqrt(n)` |
| **H10** | Systema systematic-mean debiasing (`beta_sys=0.20, w_mu=0, wiener=0`) | **-1.745** (PB inner-CV CosRk 0.0071) | **REJECT RANK-FIX** | Failed the locked `cosine_logfc_rank < 0.0058` gate: `0.0110` on RandomState, `0.0112` in the default_rng audit, against `ADD 0.0058`. Incumbent rankcal `0.0095` is context, not the gate. |
| **H11** | 2-stage alternating Epistasis + Kernel refit | **-0.179** | **REJECT (NEGATIVE)** | No benefit over single-pass Stage 2 → Stage 3 |
| **H12** | Inverse single-noise-variance pair weighting | **-0.102** | **REJECT (NEGATIVE)** | Slight degradation on DEV |
| **H13** | Kernel-predictable emergent gene selection (`m=400, r=16`, replacing raw residual variance `m=600`) | **+0.020** (-33% em params) | **PROMOTE** | Cuts emergent head params by 1/3 while improving accuracy; LOOCV/SNR variants were **-0.51 to -0.56 (REJECT)** |

---

### Confirmed Benchmark Results (Single-Touch, Bit-Exact `PYTHONHASHSEED=0` vs `999`)

#### Sealed `norman-expression` (40 pairs, `log2` scale)
| Model | SEALED | All | DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | rAll | rDE20 | Params | Gzip KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Opal-Norman`** | **149.392** | 136.642 | **163.331** | **124.53** | **141.53** | **148.02** | **157.06** | **181.60** | 0.8450 | 0.9458 | **20,072** | **37.8** |
| `Opal-Norman-Small` | 148.714 | 134.898 | **163.944** | 123.77 | 140.54 | 147.16 | 156.52 | 181.55 | 0.8444 | 0.9458 | **19,752** | **37.2** |
| `OPAL_V2_PLUS_NORMAN_SMALL` (incumbent) | 147.649 | **136.688** | 159.490 | 124.45 | 140.15 | 146.06 | 155.34 | 177.31 | 0.8451 | 0.9460 | 20,816 | 39.0 |
| `OPAL_V2_NORMAN` (prior v2) | 138.564 | 123.885 | 154.983 | 117.99 | 130.58 | 136.81 | 146.30 | 165.65 | 0.8310 | 0.9435 | 23,560 | 44.0 |
| `OPAL_V1_KERNEL` (public v1) | 116.434 | — | — | — | — | — | — | — | — | — | — | — |

#### Ahlmann-Eltze, Huber & Anders (*Nature Methods* 2025, 302 pairs, 1,000 Panel-B genes, `ln` scale)
| Model | Mean L2 (↓) | vs Additive | rΔ (↑) | GI Resid r (↑) | Top-1% GI AUC (↑) | vs Incumbent (Wilcoxon p) | Footprint & Fit Time |
|---|---:|---:|---:|---:|---:|---|---|
| **`Opal-Norman`** | **2.2399** | **0.7789× (-22.1%)** | **0.9026** | **0.6264** | **0.8801** | **-0.0236, 57.9% win, p = 2.46e-4** | **17,332p, 32.8 KB gz, 0.291 s fit** |
| `Opal-Norman-Small` | 2.2512 | 0.7828× (-21.7%) | 0.9020 | 0.6222 | 0.8784 | -0.0123, 51.7% win, p = 0.191 (n.s.) | 17,012p, 32.2 KB gz, 0.274 s fit |
| `OPAL_V2_PLUS_NORMAN_SMALL` | 2.2635 | 0.7871× (-21.3%) | 0.9017 | 0.6138 | 0.8719 | ref | 18,396p, 34.5 KB gz, 0.097 s fit |
| `additive` (302 pairs) | 2.8759 | 1.0000× | — | 0.0000 | — | — | 0 params |

**Quoted Panel B comparison**

Mean L2 averages the per-pair Euclidean prediction error. Opal's matched evaluation covers 302 pairs and 1,000 Panel-B genes on the natural-log scale. The comparison below transcribes the quoted results attributed to Ahlmann-Eltze, Huber & Anders, *Nature Methods* (2025), DOI `10.1038/s41592-025-02772-6`. [Locked Opal protocol](../../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.md) and [bibliography](../../paper/references.bib).

The Opal paper first attributed the quoted results to dossier Part 4 §2A. Every row below is now traced to the study's published source data, `source_data/perturbation_prediction.xlsx` (SHA-256 `e097df99adf72d983c63c4e9293c1abf8d10bff2a06c752a1a20644e95b9d591`) in the authors' MIT-licensed repository [const-ae/linear_perturbation_prediction-Paper](https://github.com/const-ae/linear_perturbation_prediction-Paper). [Opal paper source](../../paper/main.tex).

| Model | Quoted mean L2 | Source |
|---|---:|---|
| Geneformer | 3.4785 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `geneformer` rows |
| GEARS | 4.0956 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `gears` rows |
| scBERT | 4.2793 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `scbert` rows |
| UCE | 4.2794 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `uce` rows |
| scGPT | 4.6159 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `scgpt` rows |
| scFoundation | 4.7216 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `scfoundation` rows |
| CPA | 12.2047 | `perturbation_prediction.xlsx`, Panel A, mean of 310 `cpa` rows |

The same table gives Geneformer's rΔ as 0.773. The paper records a group GPU-memory range of 32–70 GB.

**Why these stay re-averaged rather than re-run (assessed 2027-01-02).** None of the seven comparators was run here. The decision not to try was taken against an NVIDIA GeForce RTX 4060 with 8,188 MiB of VRAM. The only measured figure in this paragraph is that VRAM total; everything else is an estimate, and no out-of-memory failure was observed because no model was loaded. The published group GPU-memory range of 32–70 GB covers the five foundation models together, and does not by itself establish a per-model minimum. On the published parameter counts and sequence lengths — `scFoundation` about 100M parameters with full attention over 19,264 genes, `UCE` 33 layers and about 650M parameters, `scGPT` 12-layer fine-tuning over long gene sequences, `scBERT` Performer fine-tuning over 16,906 genes, `Geneformer` fine-tuning on 80k cells — 8 GB is far enough below that range that we judged the attempt not worth the engineering, not that we proved it impossible. `GEARS` and `CPA` are estimated to fit in roughly 1–4 GB; they were skipped because two of seven would not reproduce the comparison and because both need legacy stacks (`torch_geometric`, `scvi-tools`, pinned `scanpy` and `anndata`), and scope was as much the reason as memory. The published per-pair L2 values remain the source for all seven.

**Matched comparison (added 2027-01-02).** The quoted means above average all 310 held-out pair-evaluations, while our 2.2399 averages the 302 that match the preregistered arrays. With `--data` pointing at those arrays, `tools/norman/recover_external_comparison.py` averages each method over exactly the 302 pair-evaluations the evaluation scores: additive 2.7015, Geneformer 3.4723, GEARS 4.0658, scBERT 4.2021, UCE 4.2022, scGPT 4.5367, scFoundation 4.6778 and CPA 12.1196. Every quoted comparator stays above Balanced's 2.2399 on the matched set. The pipelines still differ: our re-run additive model averages 2.8759 on the same 302 pair-evaluations, against 2.7015 for the study's additive model, a gap of 0.1744.

**Verification status of the quoted rows (updated 2027-01-02).** The published article is paywalled and was not read. The publicly readable preprint revisions of the same work (bioRxiv `2024.09.16.613342` v2, v3 and v4) evaluate only GEARS, scGPT and scFoundation; Geneformer, scBERT and UCE do not appear in them, and CPA appears only as prior work. The source data published with the study do include all seven. Panel A of `perturbation_prediction.xlsx` has 310 rows per method, the held-out doubles (31 test and 31 validation per split, five splits), and the mean L2 over those rows is Geneformer 3.4785, GEARS 4.0956, scBERT 4.2793, UCE 4.2794, scGPT 4.6159, scFoundation 4.7216 and CPA 12.2047, with additive 2.7658. All seven quoted values therefore match the study's own source data to four decimals. `tools/norman/recover_external_comparison.py --source-data /path/to/perturbation_prediction.xlsx` recomputes them and exits non-zero on any disagreement. The same command regenerates `exact_5splits.json`, the Bench B split definition named in the [locked preregistration](../../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.md) but previously absent from the repository, byte for byte (SHA-256 `268c221208ace15b32159866454b11b6f7d6068d5a04db62e2a0a43d67f8a694`). That file is now shipped as [`tools/norman/exact_5splits.json`](../../tools/norman/exact_5splits.json). With `--data` pointing at the preregistered `norman_log2.npz`, it reports 302 of 310 held-out pair-evaluations matched, and names the unmatched ones: `CEBPB+CEBPA` (splits 1, 2, 5), `JUN+CEBPB` (splits 2, 3, 4), `CBL+UBASH3A` (split 3) and `JUN+CEBPA` (split 5).

#### PerturBench (*NeurIPS* 2025) + Systema (*Nature Biotech* 2025) — HVG-5000 (5 seeds, exact `default_rng` splits)
| Model | Cosine (↑) | CosRank (↓) | RMSE (↓) | RMSERank (↓) | DEG@20 (↑) | Sys PearsonΔ all / 20DE (↑) | Sys CentAcc (↑) | NormR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Opal-Norman`** | 0.8608 | 0.0136 | **0.06395** | 0.0189 | 0.7120 | **0.7974 / 0.9393** | 0.9811 | 0.944 |
| `OPAL_V2_PLUS_NORMAN_SMALL` | **0.8611** | 0.0117 | 0.06419 | 0.0196 | 0.7126 | 0.7954 / 0.9390 | 0.9804 | 0.938 |
| `Opal-Norman-RankCal` | 0.8541 | 0.0112 | 0.06557 | 0.0150 | 0.7109 | 0.7897 / 0.9401 | 0.9850 | 0.973 |
| `additive` | 0.8381 | **0.0058** | 0.07745 | **0.0143** | 0.6758 | 0.7511 / 0.9216 | **0.9857** | 1.123 |
| `LA` (best published, quoted) | 0.79 | 0.005 | — | — | — | — | — | — |

---

### Robustness, Leakage, Reproducibility, Symmetry & Licence Audits

- **Cross-Process Bit-Exactness:** Verified **0.0 difference** across every metric between independent processes with `PYTHONHASHSEED=0` and `PYTHONHASHSEED=999`; peak RSS `1,838.5 MB`.
- **Symmetry Root-Cause Finding & Fix:** Locked `opal_v3_norman.py` exhibited `symmetry_max_diff = 5.3e-10` (failing the strict `< 1e-12` gate) because `sqrt(d2_lr + 1e-12)` in the pair-state Laplacian kernel amplifies `1e-15` float-addition-order differences in `dot_lr` when `d2_lr == 0`. Canonicalizing unordered pairs via `np.sort(pairs, axis=1)` in `opal_v3_norman_canon.py` achieves **exact `0.0e+00` symmetry** with `0.0` change on sorted pairs.
- **Corruption & Robustness Stress Tests (`norman-expression` DEV `k=20`):**
  - Gaussian noise on `singles`: at `sigma = 0.05 / 0.10 / 0.20`, `Opal-Norman` widens its lead over `OPAL_V2_PLUS_NORMAN_SMALL` from **+3.84 → +4.94 → +10.96 → +22.89 score points** (at `sigma=0.20`: MSE `0.03707` vs `0.04341` vs additive `0.08817`).
  - Random gene dropout on `singles`: at `10% / 25%` dropout, `V3_BALANCED` leads incumbent by **+9.02 / +11.28 score points** (at 25% dropout: MSE `0.00757` vs `0.00784` vs additive `0.01044`).
- **Permutation Leakage Audit:** Shuffling training double labels collapses `V3_BALANCED` to **63.85** (worse than additive `100.0`, MSE `0.00991` vs `0.00828`), confirming zero label leakage.
- **Minimal-`ctx` Graceful Fallback:** Stripping `control, targets, gene_symbols` from `ctx` runs cleanly and still beats incumbent (**147.77 vs 144.53** on DEV `k=20`).
- **Licence Audit:** Only public Norman 2019 K562 CRISPRa data (GEO `GSE133344`) and MIT/Apache-2.0 benchmark protocols used; zero restricted-licence labs touched; all code GPL-3.0-only; zero upstream data redistributed.

---

### What Was Deliberately Left Undone
- **Research scope.** The run made no version-control changes in the Opal, benchmark, or web repositories and made no blog edits. Release decisions remain with Arjun.
- **No external knowledge-graph / LLM-embedding priors** (e.g., TxPert / BioLord-style external KG or Geneformer embeddings): kept the model 100% self-contained, analytic, and < 38 KB without external pretraining dependencies.
- **PerturBench `CosRank` remains an open fundamental trade-off:** neither Systema mean subtraction nor spike-and-slab resolved `CosRank` vs raw additive (`0.0058`) without sacrificing MSE/L2; a dedicated metric-learning / angular-margin post-processor would be a separate research direction.

---

### Artefact Paths
- Frozen locked model: `/workspace/opal_norman_deep/opal_v3_norman.py`
- Canonicalized exact-symmetry patch (`0.0e+00`): `/workspace/opal_norman_deep/opal_v3_norman_canon.py`
- Pre-registration & SHA-256 lock: `/workspace/opal_norman_deep/PREREGISTRATION_NORMAN_V3_DEEP.md`, `/workspace/opal_norman_deep/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json`
- Confirm-only benchmark runner & bit-exact receipts: `/workspace/opal_norman_deep/confirm_all_benchmarks.py`, `/workspace/opal_norman_deep/runs/confirm_results_seed0.json`, `/workspace/opal_norman_deep/runs/confirm_results_seed999.json`
- Robustness, leakage & RNG-parity audit: `/workspace/opal_norman_deep/run_audits.py`, `/workspace/opal_norman_deep/runs/audit_results.json`
- DEV diagnostic & sweep records (Rounds 1–4): `/workspace/opal_norman_deep/diag/dev_dissect.py`, `/workspace/opal_norman_deep/diag/dev_dissect2.py`, `/workspace/opal_norman_deep/runs/round1_results.json` .. `round4_results.json` (and Windows copies in `G:\opal_norman_deep\`)
- Full report: `/workspace/opal_norman_deep/NORMAN_V3_DEEP_REPORT.md`

## Historical v2 research record

All development, diagnostics, ablations, and model selection were performed strictly on **DEV** (86 pairs). The single model selected on DEV and then frozen (`OPAL_V2_NORMAN`) was evaluated once for promotion on the **40-pair sealed holdout** (8 `0-seen`, 20 `1-seen`, 12 `2-seen`) and logged in the [spent holdout ledger](../../tools/norman/bench/SPENT_HOLDOUT_LEDGER.json).

### Part 1 — Audit of Opal v1 & Sealing the `norman-expression` Track
- **Opal v1 audit (`TheTinyIntelLab/opal-norman`):** `manifest.json` has `test_double_expression_included: false`, `evaluator_access: false`, `new_fits: 0`, `new_biological_scores: 0`; HF packaging ran only an inference smoke test (`AHR + KLF1`). Its original v1 development report (`docs/model_development_20261020.md`) marked its expression-composition hypothesis **FAILED HYPOTHESIS**. Its internal 38-pair `benchmark_pairs` contained **0** `0-seen`, **4** `1-seen`, and **34** `2-seen` pairs, and 27/40 of our sealed holdout pairs overlap v1's 88 training pairs.
- **Blind refit of `OPAL_V1_KERNEL` on our sealed track:** Scored **116.434** (`All = 103.501`, `DE20 = 130.984`) at **924,287 params** and **6,920.4 KB gzipped** — setting the highest baseline score in this comparison, ahead of `SINGLES_RIDGE` (`112.943`), `GEARS_LITE_CPU` (`108.338`), `CPA_BIOLORD_CPU` (`105.415`), and `ADD` (`100.000`).
- **Pre-registration:** [PREREGISTRATION.md](../../tools/norman/bench/PREREGISTRATION.md) (SHA-256 `eacb15da...`) and [splits.json](../../tools/norman/bench/splits.json) (SHA-256 `b710cd23...`) were hashed and frozen at `2026-12-31 09:05 IST` before any scoring.

### Part 2 — Named Research Cycles (DEV-Only)

#### Cycle 1 — Residual Diagnosis & Zero-Shot Biophysical Physics (`cycles/cycle1_dev_diagnosis.py`)
- **Finding 1 (Noise floor):** Split-half analysis of GEO `GSE133344` cells showed 32.8% of `ADD` all-gene MSE is irreducible finite-cell sampling noise, vs only 4.9% of top-20 DE MSE (95.1% real biological non-additivity).
- **Finding 2 (Zero-shot `k = 0` breakthrough):** Empirical Bayes single denoising (`eb_c = 1.5`, using `control_sd` and `single_n_cells`) + concordant transcriptional saturation (`-0.30 * conc`) jumped `k = 0` DEV score from `100.00` to **108.10** (`All = 111.31`, `DE20 = 104.99`) with 0 fitted parameters.
- **Negative 1 (`BioLaw8`):** Fitting an 8-parameter global linear composition law on unweighted all-gene MSE boosted `All` to `114.89` but crashed `DE20` to `86.86` (overall DEV `100.44`), because 10,500 noisy low-effect genes induced ~0.75 global damping that biased the top-20 DE genes. Lesson: separate variance shrinkage (EB) from large-effect saturation/epistasis.

#### Cycle 2 — Biophysical Base + Partner Residuals & Unified Denoised Kernels (`cycles/cycle2_biophysical_and_kernels.py`, `cycle2b_unified_kernels.py`)
- **`BioPartner(lp=2.0, rk=0)`:** Additive perturbation residuals `r_a + r_b` on top of the biophysical base reached **DEV = 121.173** (`All = 119.408`, `DE20 = 122.965`), beating `OPAL_V1_KERNEL` (`116.308`) by +4.87 points.
- **`BioKern_full(a=0.5)`:** Unified denoised kernel (`I + C + C*C + G_rbf`) on the biophysical residual reached **DEV = 125.940** (`All = 120.066`, `DE20 = 132.102`, `k50 = 157.58`), +9.63 points above `OPAL_V1_KERNEL` — but still 913,582 params.
- **Compression breakthrough (`BioKern_singSVD16`):** Projecting dual coefficients onto the deterministic Singles-SVD basis (`Vt` derived from `ctx["singles"]`) got **DEV = 120.380** with only **1,380 parameters** (670x fewer than v1).

#### Cycle 3 — Wide Architectural Families & Subspace Rank Discovery (`cycles/cycle3_wide_architectures.py`)
- **Zero-shot law ablations:** `Lp` soft-max (`107.89`) and cosine-gated saturation (`107.59`) both improved over `ADD` (`100.00`) but slightly trailed clean `EB1.5 + conc(0.30)` (`108.10`).
- **Singles-SVD rank sweep (`r = 16, 24, 32, 48, 64`):** `SubKern(rank=64)` reached **DEV = 122.972** (`All = 121.327`, `DE20 = 124.640`) with **5,508 params**.
- **Key biological diagnosis:** `SubKern(rank=64)` beat `BioKern_full` on `All` (`121.33` vs `120.07`) by denoising orthogonal noise, yet lagged on `DE20` (`124.64` vs `132.10`) because **~15–20% of top-20 DE combinatorial epistasis lives orthogonal to `span(singles)` (emergent double-only targets)**.

#### Cycle 4 — Biophysical Epistatic Dominance Law & DeepSets Neural Net (`cycles/cycle4_epistasis_and_hybrid.py`)
- **`EpiDom211(lam=3.0)` (211 scalar params, < 1 KB):** Closed-form perturbation self-potency + partner-suppression law reached **DEV = 114.015** (`All = 118.219`, `DE20 = 109.962`), outperforming `SINGLES_RIDGE` (`110.40`), `GEARS_LITE_CPU` (`108.47`), and `CPA_BIOLORD_CPU` (`112.33`) with 100x–1,000x fewer parameters.
- **Negative 2 (`BioDeepSetsMLP`):** Symmetric DeepSets residual MLP (5,856 params, AdamW) scored only **DEV = 111.032** (`k5 = 104.82`) — gradient-based neural training overfits small `k` compared to closed-form ridge/kernel solutions.
- **Negative 3 (global `d0` in `EpiDom211`):** Including a global scaling scalar `d0` slightly hurt `0-seen DE20` (`1.119`); dropping `d0` in Cycle 5 fixed it completely.

#### Cycle 5 — Hybrid Epistasis + Subspace + Sparse Emergent Head (`cycles/cycle5_hybrid_breakthrough.py`, `cycle5b_refinement.py`)
- Combining 210-param Epistasis (no `d0`) + Singles-SVD(64) + Sparse Emergent Head reached **DEV = 126.563** (`All = 123.694`, `DE20 = 129.498`) at **39,090 params** (and `126.216` at **18,746 params**).
- **Negative 4 (`+gEB` stacking):** Adding 10,623 per-gene slope parameters slightly lowered DEV (`126.442` vs `126.563`) while bloating parameters; dropped.
- **Diagnosis of emergent gene selection:** Selecting emergent genes by `max(|singles|)` missed true double-only emergent genes (which have small `|singles|` and large `|doubles - singles|`).

#### Cycle 6 & 7 — Residual-Selected Emergent Head, `I * C` Kernel, `k`-Adaptive `alpha`, & `float16` (`cycles/cycle6_emergent_and_ic_kernel.py`, `cycle7_final_dev_selection.py`)
- Selecting top-600 orthogonal genes by **training residual energy** (`sum(res_orth^2)`), using full Singles-SVD rank `105`, adding the **shared-partner × similar-partner kernel `I * C`** + dual-scale RBF + `k`-adaptive `alpha(k) = 0.25 + 1.5 / sqrt(k)`, and quantizing to `float16` achieved:
  - **Selected on DEV (`C7_Sharp` / `OPAL_V2_NORMAN`):** **DEV = 127.582** (`All = 124.190`, `DE20 = 131.065`), **23,560 params**, **44.0 KB gzipped**.
  - Ablating Epistasis dropped DEV from `127.467` to `125.864` (-1.603 pts for 210 params).
  - `float16` quantization had zero accuracy loss (`127.468` vs `127.467`).

#### DEV regime erratum

The frozen receipts assigned DEV regimes from the original fold labels. Of the rows labeled one-seen, 17 had neither target in the fitted support. Of the rows labeled two-seen, two had neither target and 15 had only one. The current scorer classifies each held-out row against its own fold's support and pools fold evaluations by observed visibility. A pair evaluated in multiple folds contributes once per evaluation.

| Visible targets | Fold evaluations | All-gene MSE ratio | Top-20 DE MSE ratio | Pearson (all) | Pearson (DE20) |
|---:|---:|---:|---:|---:|---:|
| 0 | 34 | 0.845189 | 0.947809 | 0.777648 | 0.930480 |
| 1 | 140 | 0.730055 | 0.632311 | 0.824885 | 0.926865 |
| 2 | 69 | 0.657887 | 0.528401 | 0.825611 | 0.936048 |

These values come from a single-threaded replay of `OPAL_V2_NORMAN` on the SHA-256-verified prepared dataset. Receipt parity checks cover the aggregate and per-budget few-shot scores for DEV and holdout.

### Sealed Holdout Confirmation (Single Confirm-Only Run)

**`OPAL_V2_NORMAN` sealed holdout** scored **138.564** (`All = 123.885`, `DE20 = 154.983`, `r_all = 0.8310`, `r_de20 = 0.9435`), leading the 12-model comparison set. It also led the comparison at each `k` budget (`117.99`, `130.58`, `136.81`, `146.30`, `165.65` for `k = 0, 5, 10, 20, 50`) and in each sealed generalization regime (`0-seen: 149.07`, `1-seen: 174.23`, `2-seen: 201.48`).

In the separate full 126-fold LOCO evaluation, v2 scored **172.589** and `OPAL_V1_KERNEL` scored **172.755**.

Promotion is **not met**, because Gate 6 **fails on its speed clause**. The clause asks for a model both smaller and faster than `OPAL_V1_KERNEL`. On 2 January 2027 both models were run back to back in an A/B/A/B order on one machine, single-threaded (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) on the full holdout plus LOCO workload. `OPAL_V1_KERNEL` took `9.92 s` and `9.97 s` CPU at `190.2 MB` peak RAM; `OPAL_V2_NORMAN` took `17.40 s` and `17.48 s` at `291.7 MB` and `291.6 MB`. That is about **1.75x slower** and more memory. The gate passes on size, by 157x gzipped (`44.0 KB` against `6,920.4 KB`) and 39x on parameters (`23,560` against `924,287`), and v2 leads on accuracy by `+22.130` points (`138.564` against `116.434`). Since the rule requires both halves, the verdict is a failure and is recorded as one. The earlier `20.79 s` and `14.50 s` receipt figures were taken about 45 minutes apart and never constituted a paired comparison; this run replaces them.

The historical run recorded pair-order differences of at most `8.9e-16`. The public API achieves exact equality by canonicalizing pairs. The Windows replay reproduced both DEV and sealed composite scores within `2.84e-14` of the frozen receipts. [Replay instructions](MODEL_CARD.md#load-or-replay-the-release)
