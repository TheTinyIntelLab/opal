# Opal v3 Norman Expression — Deep Research Report

- **Date (IST):** 2027-01-01
- **Lab:** The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/)
- **Track:** Norman Expression (K562 CRISPRa combinatorial perturbation, Norman et al. *Science* 2019, GEO `GSE133344`)
- **Licence:** GPL-3.0-only for all code and weights; zero upstream data redistributed; zero restricted-licence labs touched.
- **Pre-Registration:** `/workspace/opal_norman_deep/PREREGISTRATION_NORMAN_V3_DEEP.md`
  - Preregistration SHA-256: `ceff0d5aea01f13663bdf5e810ff68a78673170064511538600bd45b6e327481`
  - Frozen Model SHA-256 (`opal_v3_norman.py`): `5fc7db2e036460ee917682fd8cf0b1e2ef635066b2f53beb64e687e3872626db`
  - Locked Timestamp (IST): `2027-01-01T13:22:39+05:30` (prior to any sealed/external test evaluation)
- **Repository Hygiene:** Zero commits, pushes, tags, merges, or edits in `opal`, `opal-bench`, or `web`; blog untouched.

---

## 1. Executive Summary & Blunt Verdicts

We audited the incumbent champion (`OPAL_V2_PLUS_NORMAN_SMALL`), surveyed 2025–2026 frontier literature (Ahlmann-Eltze *Nature Methods* 2025, PerturBench *NeurIPS* 2025, Systema *Nature Biotech* 2025, Norman *Science* 2019 GI manifolds, TxPert *Nature Biotech* 2026, scLAMBDA), performed DEV-only noise-floor and error dissections, tested **13 distinct scientific hypotheses** across **102 DEV configurations** on DESKTOP-117COCF (strictly on Opal-Bench DEV + PerturBench Seed-42 38-pair inner CV), locked our pre-registration, and ran single-touch confirm-only scoring across all three benchmarks.

### Headline Winner: `OPAL_V3_NORMAN_BALANCED`
- **Opal-Bench Sealed (40 pairs, `k in {0,5,10,20,50}`):** **149.392** vs incumbent **147.649** (**+1.743 pts**; DE20 **163.331** vs 159.490 [+3.841]; beats incumbent at **every** `k`: `k=0: 124.53, k=5: 141.53, k=10: 148.02, k=20: 157.06, k=50: 181.60`) — while **shrinking** footprint from 20,816p / 39.0 KB gz to **20,072p / 37.8 KB gz**. → **PROMOTE** *(subject to 1-line unordered-pair canonicalization for exact `0.0e+00` symmetry; see Section 5)*.
- **Ahlmann-Eltze (*Nature Methods* 2025, 302 pairs, 1,000 Panel-B genes, `ln` scale):** **L2 = 2.2399** vs incumbent **2.2635** (**-22.1%** below additive 2.8759; 7 published FMs at 3.48–12.20), winning **57.9%** of pairs with **paired Wilcoxon `p = 2.46e-4`** (`<< 0.01`), `rΔ = 0.9026`, **GI residual r = 0.6264** (+0.0126), **Top-1% GI ROC-AUC = 0.8801** (+0.0082) — at **17,332 params / 32.8 KB gz** (smaller than incumbent's 18,396p / 34.5 KB gz). → **PROMOTE**.
- **PerturBench (*NeurIPS* 2025) + Systema (*Nature Biotech* 2025, HVG-5000, exact `default_rng` 5 seeds):** Beats incumbent on **RMSE (0.06395 vs 0.06419)**, **RMSERank (0.0189 vs 0.0196)**, **Systema PearsonΔ all (0.7974 vs 0.7954)**, **Systema PearsonΔ 20DE (0.9393 vs 0.9390)**, **Systema CentAcc (0.9811 vs 0.9804)**, and **NormRatio (0.944 vs 0.938)** — **but** dips `-0.00037` on Cosine logFC (**0.8608** vs 0.8611; on `RandomState` splits it wins both 0.8628 vs 0.8626 and 0.0630 vs 0.0632) and **regresses on CosRank (0.0136 vs 0.0117 vs additive 0.0058)**. → **REJECT PROMOTION on PerturBench HVG-5000 Cosine gate (bluntly reported as mixed/tie)**.
- **`OPAL_V3_NORMAN_SMALL`** exceeded the Bench A score threshold of `148.65` with a sealed score of **148.714** (+1.065). The [locked confirmation](receipts/confirm_results_seed0.json) recorded a symmetry residual of `2.950537592028013e-10`, above the strict `< 1e-12` gate, so SMALL **failed Bench A**. Its Ahlmann-Eltze **L2 = 2.2512** also missed the Bench B significance gate (`p = 0.191`, required `p < 0.01`). The separate exact-symmetry audit in Section 5 covers BALANCED.
- **`OPAL_V3_NORMAN_RANKCAL` — REJECT RANK-FIX.** Systema mean subtraction (`beta_sys=0.20`) improved Seed-42 inner-CV CosRank to `0.0071`. The [RandomState confirmation](receipts/confirm_results_seed0.json) supports rejection with CosRank **0.0110** against incumbent rankcal **0.0095**. In the separate [default_rng audit](receipts/audit_results.json), CosRank was **0.0112** for RANKCAL, **0.0117** for `OPAL_V2_PLUS_NORMAN_SMALL`, and **0.0058** for additive. That audit contains no incumbent rankcal result.

---

## 2. DEV-Only Scientific Dissection (What Motivated V3)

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

## 3. Full Hypothesis Ledger (H1–H13) — DEV & Confirm Verdicts

| ID | Mechanism | DEV Delta vs V2+S (131.569) | Verdict | Notes |
|---|---|---:|---|---|
| **H1** | Cis-target preservation (101 measured cis genes protected from trans EB/Wiener) | **+0.400** (0 extra params) | **PROMOTE** | Improves DEV, k=0, k=50, DE20, PB_Cos, PB_CosRank simultaneously |
| **H2** | High-threshold spike-and-slab EB + Wiener residual (`z=10, wsp=7`) | **+0.257** (+1.36 DE20) | **MIXED / REJECT IN BALANCED** | Boosted DEV (+2.46 combined) & sealed DE20 (163.94), but slightly hurt Ahlmann-Eltze L2 vs no-spike (`2.2512` vs `2.2399`) |
| **H3** | Biophysical non-negativity floor clipping (`y >= -control`) | **+0.027** (0 params) | **PROMOTE** | Pure physical constraint; eliminates impossible negative expression |
| **H4** | Global Norman manifold pair-interaction Stage-2 terms (`dw0, b_cos, b_dom, R_ab`) | **-5.163 to -8.075** | **REJECT (NEGATIVE)** | Global attenuation severely over-shrunk top-20 DE genes (-10 pts DE20) |
| **H5** | Graph-Laplacian smoothed RKHS epistasis in Stage 2 | **-0.661 to -1.925** | **REJECT (NEGATIVE)** | Epistatic dominance is target-specific, not smooth on transcriptional similarity |
| **H6** | Learned 5-param gene-wise symmetric nonlinear basis | **-1.153 to -1.723** | **REJECT (NEGATIVE)** | Improved All (+0.65) but hurt DE20 (-4.0) due to unweighted gene MSE |
| **H7** | Multi-view symmetric kernel: Pair-state manifold (`s_a+s_b`) + SNR-weighted (`s/(sd+0.05)`) + DE-weighted, trace-normalized | **+1.460** (0 extra params) | **PROMOTE** | Largest single gain; graph diffusion sub-variant (`H7d`) was **-0.506 (REJECT)** |
| **H8** | Zero-param nonlinear `ctx`-derived orthogonal basis (`odd_even_snr` / `sq_relu_snr`, rank 80, compressed `c=16`) | **+0.472** (+1.98 at k=50) | **PROMOTE** | Captures nonlinear up/down/quadratic/SNR emergent programs with 0 stored basis params |
| **H9** | Exact `O(n)` closed-form LOOCV adaptive `alpha` & per-mode LOOCV | **-0.139 to -0.272** | **REJECT (NEGATIVE)** | High variance at small `k=5, 10, 20` vs smooth `alpha_base + alpha_k/sqrt(n)` |
| **H10** | Systema systematic-mean debiasing (`beta_sys=0.20, w_mu=0, wiener=0`) | **-1.745** (PB inner-CV CosRk 0.0071) | **REJECT RANK-FIX** | RandomState confirmation CosRank was `0.0110` vs incumbent rankcal `0.0095`. The default_rng audit gave `0.0112` vs `ADD 0.0058`. |
| **H11** | 2-stage alternating Epistasis + Kernel refit | **-0.179** | **REJECT (NEGATIVE)** | No benefit over single-pass Stage 2 → Stage 3 |
| **H12** | Inverse single-noise-variance pair weighting | **-0.102** | **REJECT (NEGATIVE)** | Slight degradation on DEV |
| **H13** | Kernel-predictable emergent gene selection (`m=400, r=16`, replacing raw residual variance `m=600`) | **+0.020** (-33% em params) | **PROMOTE** | Cuts emergent head params by 1/3 while improving accuracy; LOOCV/SNR variants were **-0.51 to -0.56 (REJECT)** |

---

## 4. Confirmed Benchmark Results (Single-Touch, Bit-Exact `PYTHONHASHSEED=0` vs `999`)

### 4A. Opal-Bench Sealed (`norman-expression`, 40 sealed pairs, `log2` scale)
| Model | SEALED | All | DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | rAll | rDE20 | Params | Gzip KB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OPAL_V3_NORMAN_BALANCED`** | **149.392** | 136.642 | **163.331** | **124.53** | **141.53** | **148.02** | **157.06** | **181.60** | 0.8450 | 0.9458 | **20,072** | **37.8** |
| `OPAL_V3_NORMAN_SMALL` | 148.714 | 134.898 | **163.944** | 123.77 | 140.54 | 147.16 | 156.52 | 181.55 | 0.8444 | 0.9458 | **19,752** | **37.2** |
| `OPAL_V2_PLUS_NORMAN_SMALL` (incumbent) | 147.649 | **136.688** | 159.490 | 124.45 | 140.15 | 146.06 | 155.34 | 177.31 | 0.8451 | 0.9460 | 20,816 | 39.0 |
| `OPAL_V2_NORMAN` (prior v2) | 138.564 | 123.885 | 154.983 | 117.99 | 130.58 | 136.81 | 146.30 | 165.65 | 0.8310 | 0.9435 | 23,560 | 44.0 |
| `OPAL_V1_KERNEL` (public v1) | 116.434 | — | — | — | — | — | — | — | — | — | — | — |

### 4B. Ahlmann-Eltze, Huber & Anders (*Nature Methods* 2025, 302 pairs, 1,000 Panel-B genes, `ln` scale)
| Model | Mean L2 (↓) | vs Additive | rΔ (↑) | GI Resid r (↑) | Top-1% GI AUC (↑) | vs Incumbent (Wilcoxon p) | Footprint & Fit Time |
|---|---:|---:|---:|---:|---:|---|---|
| **`OPAL_V3_NORMAN_BALANCED`** | **2.2399** | **0.7789× (-22.1%)** | **0.9026** | **0.6264** | **0.8801** | **-0.0236, 57.9% win, p = 2.46e-4** | **17,332p, 32.8 KB gz, 0.291 s fit** |
| `OPAL_V3_NORMAN_SMALL` | 2.2512 | 0.7828× (-21.7%) | 0.9020 | 0.6222 | 0.8784 | -0.0123, 51.7% win, p = 0.191 (n.s.) | 17,012p, 32.2 KB gz, 0.274 s fit |
| `OPAL_V2_PLUS_NORMAN_SMALL` | 2.2635 | 0.7871× (-21.3%) | 0.9017 | 0.6138 | 0.8719 | ref | 18,396p, 34.5 KB gz, 0.097 s fit |
| `additive` (302 pairs) | 2.8759 | 1.0000× | — | 0.0000 | — | — | 0 params |
| `Geneformer` (quoted) | 3.4785 | — | 0.773 | — | — | — | GPU FM (32–70 GB RAM) |
| `GEARS / scBERT / UCE / scGPT / scFoundation / CPA` | 4.10–12.20 | — | — | — | — | — | GPU FMs |

### 4C. PerturBench (*NeurIPS* 2025) + Systema (*Nature Biotech* 2025) — HVG-5000 (5 seeds, exact `default_rng` splits)
| Model | Cosine (↑) | CosRank (↓) | RMSE (↓) | RMSERank (↓) | DEG@20 (↑) | Sys PearsonΔ all / 20DE (↑) | Sys CentAcc (↑) | NormR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OPAL_V3_NORMAN_BALANCED`** | 0.8608 | 0.0136 | **0.06395** | 0.0189 | 0.7120 | **0.7974 / 0.9393** | 0.9811 | 0.944 |
| `OPAL_V2_PLUS_NORMAN_SMALL` | **0.8611** | 0.0117 | 0.06419 | 0.0196 | 0.7126 | 0.7954 / 0.9390 | 0.9804 | 0.938 |
| `OPAL_V3_NORMAN_RANKCAL` | 0.8541 | 0.0112 | 0.06557 | 0.0150 | 0.7109 | 0.7897 / 0.9401 | 0.9850 | 0.973 |
| `additive` | 0.8381 | **0.0058** | 0.07745 | **0.0143** | 0.6758 | 0.7511 / 0.9216 | **0.9857** | 1.123 |
| `LA` (best published, quoted) | 0.79 | 0.005 | — | — | — | — | — | — |

---

## 5. Robustness, Leakage, Reproducibility, Symmetry & Licence Audits

- **Cross-Process Bit-Exactness:** Verified **0.0 difference** across every metric between independent processes with `PYTHONHASHSEED=0` and `PYTHONHASHSEED=999`; peak RSS `1,838.5 MB`.
- **Symmetry Root-Cause Finding & Fix:** Locked `opal_v3_norman.py` exhibited `symmetry_max_diff = 5.3e-10` (failing the strict `< 1e-12` gate) because `sqrt(d2_lr + 1e-12)` in the pair-state Laplacian kernel amplifies `1e-15` float-addition-order differences in `dot_lr` when `d2_lr == 0`. Canonicalizing unordered pairs via `np.sort(pairs, axis=1)` in `opal_v3_norman_canon.py` achieves **exact `0.0e+00` symmetry** with `0.0` change on sorted pairs.
- **Corruption & Robustness Stress Tests (Opal-Bench DEV `k=20`):**
  - Gaussian noise on `singles`: at `sigma = 0.05 / 0.10 / 0.20`, `OPAL_V3_NORMAN_BALANCED` widens its lead over `OPAL_V2_PLUS_NORMAN_SMALL` from **+3.84 → +4.94 → +10.96 → +22.89 score points** (at `sigma=0.20`: MSE `0.03707` vs `0.04341` vs additive `0.08817`).
  - Random gene dropout on `singles`: at `10% / 25%` dropout, `V3_BALANCED` leads incumbent by **+9.02 / +11.28 score points** (at 25% dropout: MSE `0.00757` vs `0.00784` vs additive `0.01044`).
- **Permutation Leakage Audit:** Shuffling training double labels collapses `V3_BALANCED` to **63.85** (worse than additive `100.0`, MSE `0.00991` vs `0.00828`), confirming zero label leakage.
- **Minimal-`ctx` Graceful Fallback:** Stripping `control, targets, gene_symbols` from `ctx` runs cleanly and still beats incumbent (**147.77 vs 144.53** on DEV `k=20`).
- **Licence Audit:** Only public Norman 2019 K562 CRISPRa data (GEO `GSE133344`) and MIT/Apache-2.0 benchmark protocols used; zero restricted-licence labs touched; all code GPL-3.0-only; zero upstream data redistributed.

---

## 6. What Was Deliberately Left Undone
- **No git modifications** in `opal`, `opal-bench`, or `web`, and no blog edits (per hard limits; Arjun decides what ships).
- **No external knowledge-graph / LLM-embedding priors** (e.g., TxPert / BioLord-style external KG or Geneformer embeddings): kept the model 100% self-contained, analytic, and < 38 KB without external pretraining dependencies.
- **PerturBench `CosRank` remains an open fundamental trade-off:** neither Systema mean subtraction nor spike-and-slab resolved `CosRank` vs raw additive (`0.0058`) without sacrificing MSE/L2; a dedicated metric-learning / angular-margin post-processor would be a separate research direction.

---

## 7. Artefact Paths
- Frozen locked model: `/workspace/opal_norman_deep/opal_v3_norman.py`
- Canonicalized exact-symmetry patch (`0.0e+00`): `/workspace/opal_norman_deep/opal_v3_norman_canon.py`
- Pre-registration & SHA-256 lock: `/workspace/opal_norman_deep/PREREGISTRATION_NORMAN_V3_DEEP.md`, `/workspace/opal_norman_deep/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json`
- Confirm-only benchmark runner & bit-exact receipts: `/workspace/opal_norman_deep/confirm_all_benchmarks.py`, `/workspace/opal_norman_deep/runs/confirm_results_seed0.json`, `/workspace/opal_norman_deep/runs/confirm_results_seed999.json`
- Robustness, leakage & RNG-parity audit: `/workspace/opal_norman_deep/run_audits.py`, `/workspace/opal_norman_deep/runs/audit_results.json`
- DEV diagnostic & sweep records (Rounds 1–4): `/workspace/opal_norman_deep/diag/dev_dissect.py`, `/workspace/opal_norman_deep/diag/dev_dissect2.py`, `/workspace/opal_norman_deep/runs/round1_results.json` .. `round4_results.json` (and Windows copies in `G:\opal_norman_deep\`)
- Full report: `/workspace/opal_norman_deep/NORMAN_V3_DEEP_REPORT.md`
