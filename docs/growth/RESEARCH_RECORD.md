# Research Record — Growth (Kuzmin SGA digenic yeast)

The sealed research run is recorded here as `GROWTH_V3_FRONTIER`; the entrant names below are the published ones. The [model card](MODEL_CARD.md) carries the package API and the headline results.

- **Date (IST):** 2027-01-01 13:20 IST
- **Lab:** The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/)
- **Licence:** GPL-3.0-only for all shipped code and weights; zero upstream data redistributed.
- **Pre-Registration Lock:** `/workspace/opal_growth_frontier/PREREGISTRATION_GROWTH_V3_FRONTIER.md` (SHA-256: `9d8134b652676bd90799a63baa86d8f2f36302382c716eb035f56500360cef30`, locked before any sealed scoring).
- **Reproducibility:** **0 bit-exact metric diffs** across independent subprocesses (`PYTHONHASHSEED=0` vs `999`); exact fitness-swap symmetry error `0.0e+00`; peak RSS `1198.5 MB`.
- **Repository Hygiene:** Zero commits, pushes, tags, merges, or working-tree edits in `opal`, `opal-bench`, or `web`.

---

## 1. Executive Summary & Verdicts

| Hypothesis | Model & Track | Pre-Registered Rule | Sealed Result | Verdict |
|---|---|---|---|---|
| **H-A1** | `OpalV3-Growth-CoComplex-Full` (G2-A, zero external data) | RMSE < 0.05200 (5/5 folds), GI_r >= 0.5600, AUC >= 0.8650, AUPR >= 0.3800, <= 250 KB, fit < 5s, sym <= 1e-12 | RMSE **0.05005** (5/5), Idx **158.08**, GI_r **0.6019**, AUC **0.8861**, AUPR **0.4270**, **245.4 KB**, **1.19 s**, sym `0.0e+00` | **PROMOTE** |
| **H-A2** | `OpalV3-Growth-Compact-r64` (G2-A, zero external data, int8 distilled) | RMSE < 0.05260 (5/5 folds), GI_r >= 0.5500, AUC >= 0.8600, AUPR >= 0.3750, < 93.7 KB | RMSE **0.05102** (5/5), Idx **152.11**, GI_r **0.5826**, AUC **0.8782**, AUPR **0.4102**, **85.0 KB**, **1.20 s**, sym `0.0e+00` | **PROMOTE** |
| **H-A3** | `OpalV3-Growth-Tiny-r32` (G2-A, zero external data, int8 distilled) | RMSE < 0.05350, < 48.7 KB, sym <= 1e-12 | RMSE **0.05250** (5/5), Idx **143.61**, GI_r **0.5501**, AUC **0.8622**, AUPR **0.3786**, **44.0 KB**, **1.19 s**, sym `0.0e+00` | **PROMOTE** |
| **H-B1** | `OpalV3-Growth-ColdStart-PPI` (G2-B, external MIT DANGO STRING v9.1 PPI) | RMSE < 0.06000 (5/5 folds), GI_r >= 0.3000, AUC >= 0.7800, AUPR >= 0.1800, fit < 5s | RMSE **0.05949** (5/5), Idx **111.58**, GI_r **0.3129**, AUC **0.8026**, AUPR **0.2073**, **0.01 s** head fit | **PROMOTE** |
| **H-G1** | `OpalV3-Transfer` (G1 human-to-yeast transfer) | k=0 <= 0.06292; k=20 < 0.06400 (std < 0.001); k=100 < 0.06360; k=500 <= 0.06292 | k=0 **0.06292** rounded (`0.06292385749939415` unrounded), k=20 **0.06321 ± 0.00046**, k=100 **0.06331 ± 0.00077**, k=500 **0.06291 ± 0.00024** | **REJECT** on the unrounded k=0 gate |

---

## 2. Protocol G2-A: Unseen Pair (407,046 Digenic Yeast SGA Pairs, 5-Fold CV, Zero External Data)

| Model | Source | RMSE (↓) | Idx vs Mult (↑) | Fitness r (↑) | GI r (↑) | GI ρ (↑) | Neg-GI AUROC (↑) | Neg-GI AUPR (↑) | Footprint (gz) | CPU Fit / Pred |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Multiplicative` | Prior baseline | 0.06292 | 100.00 | 0.9135 | 0.0000 | 0.0000 | 0.5000 | 0.0226 | 0 B | — |
| `Singles-Ridge` | Prior baseline | 0.06260 | 101.03 | 0.9135 | 0.0451 | 0.0109 | 0.7534 | 0.0690 | <1 KB | 0.04 s / 0.8 ms |
| `RandomForest` (100 trees) | Prior Stage 2a | 0.05841 | 116.05 | 0.9252 | 0.4117 | 0.2408 | 0.8241 | 0.2512 | 417,552 nodes, **10.9 MB** | 16.28 s / 136.8 ms |
| `HistGradientBoosting` (300 iters) | Prior Stage 2a | 0.05719 | 121.06 | 0.9284 | 0.4162 | 0.2530 | 0.7863 | 0.2466 | 18,300 nodes, **533.3 KB** | 4.03 s / 243.5 ms |
| `OpalV2PlusGrowth-Aniso-r16` | Prior Stage 2b | 0.05544 ± 0.00047 | 128.82 | 0.9329 | 0.4697 | 0.3085 | 0.8259 | 0.3024 | 26,234p, **48.7 KB** | 1.58 s / 30.0 ms |
| `OpalV2PlusGrowth-Aniso-r32` | Prior champion (re-run) | 0.05376 ± 0.00048 | 137.00 | 0.9370 | 0.5145 | 0.3479 | 0.8502 | 0.3440 | 50,906p, **93.7 KB** | 2.07 s / 26.8 ms |
| **`OpalV3-Growth-Tiny-r32`** | **New (H-A3)** | **0.05250 ± 0.00043** | **143.61** | **0.9400** | **0.5501** | **0.3859** | **0.8622** | **0.3786** | 50,970p, **44.0 KB** | **1.19 s** |
| **`OpalV3-Growth-Compact-r64`** | **New (H-A2)** | **0.05102 ± 0.00045** | **152.11** | **0.9434** | **0.5826** | **0.4248** | **0.8782** | **0.4102** | 100,378p, **85.0 KB** | **1.20 s** |
| `OpalV3-Growth-r128` | New (Pareto) | 0.05027 ± 0.00049 | 156.68 | 0.9451 | 0.5973 | 0.4450 | 0.8848 | 0.4239 | 199,194p, **168.9 KB** | 1.20 s |
| **`OpalV3-Growth-CoComplex-Full`** | **New Champion (H-A1)** | **0.05005 ± 0.00051** | **158.08** | **0.9456** | **0.6019** | **0.4513** | **0.8861** | **0.4270** | 427,904p, **245.4 KB** | **1.19 s** |

**Key Biological & Mathematical Mechanisms Behind the Jump:**
1. **Full-Spectrum Variance-Balanced Wiener Completion (`lam=1.55, gamma=0.40`):** The Kuzmin digenic residual matrix retains biological signal well past rank 32 (Marchenko-Pastur noise edge sits around rank 70–85; rank 32 discarded >55% of spectral energy). Using exact `eigh(Z @ Z.T)` thin SVD (~15x faster than full SVD), joint EB main-effect updates, partial hub-variance balancing (`gamma=0.40`), and continuous Wiener spectral shrinkage `s^3 / (s^2 + lam^2)` captures all informative functional modules in 1.19 s.
2. **Dual-Sided Non-Linear Co-Complex Profile-Correlation Kernel (`p=5, tau=0.5, w=1.5, it=2`):** Motivated by Costanzo et al. (2016) *Science*, genes in the same protein complex share sharp local synthetic lethal/buffering patterns that global linear factorization smooths over. Two iterations of sharpened cosine profile correlation (`sign(C) |C|^5`) in both query and array profile space push GI Pearson `r` past `0.6019` — **exceeding the empirical reciprocal experimental replicate correlation (`r = 0.5592`, `n = 8,814` unordered ORF pairs measured in both directions)** because the model averages out single-plate measurement noise.
3. **INT8 SVD Distillation:** Distilling the converged full-spectrum Co-Complex matrix into per-component int8-quantized `(U, V)` produces a strictly dominating Pareto frontier: `Tiny-r32` (**44.0 KB**) beats the old `Aniso-r32` (**93.7 KB**) at less than half the size, and `Compact-r64` (**85.0 KB**) beats it by `-0.00274` RMSE and `+0.0681` GI_r while still being smaller.

---

## 3. Protocol G2-B: Cold-Start Unseen Query (361 Queries, 5-Fold CV, External MIT PPI Priors)

| Model | Prior Source | RMSE (↓) | Idx vs Mult (↑) | GI r (↑) | GI ρ (↑) | Neg-GI AUROC (↑) | Neg-GI AUPR (↑) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Multiplicative` | None | 0.06284 | 100.00 | 0.0000 | 0.0000 | 0.5000 | 0.0227 |
| `OpalV2PlusGrowth-Aniso` | None (old ceiling) | 0.06236 ± 0.00357 | 101.56 | 0.0906 | 0.0579 | 0.6931 | 0.0531 |
| **`OpalV3-Growth-ColdStart-PPI`** | **MIT DANGO STRING v9.1 (2013)** | **0.05949 ± 0.00326** | **111.58** | **0.3129** | **0.1456** | **0.8026** | **0.2073** |

- **G2-B-Strict ORF-Overlap Audit:** Of 356 unique query ORFs, 219 have ZERO presence in the array library and 137 overlap with array ORFs. On the **219 strictly non-overlapping query ORFs**, `OpalV3-Growth-ColdStart-PPI` achieves **RMSE 0.05300, GI_r 0.2366, AUROC 0.7814, AUPR 0.1331** (vs old ceiling 0.0906 / 0.6931 / 0.0531); on the 137 overlapping ORFs (higher-degree hub genes with larger variance), **RMSE 0.06807, GI_r 0.3734, AUROC 0.8143, AUPR 0.2711**.
- **Temporal Leakage Audit:** STRING v9.1 was released in 2013 — five years before Kuzmin et al. (2018) *Science*. Zero temporal leakage.
- The [G2-B receipt](receipts/results_growth_v3_frontier.json) records **1,209 parameters and 2,667 gzip bytes (2.6 KiB)** for the Cold-Start PPI head (`opal_v3_coldstart_ppi_head_only_fp`). The full inference fit (`opal_v3_coldstart_ppi`), including the quantized training residual bank, has **427,550 parameters and 219,312 gzip bytes (214.2 KiB)**. The no-PPI baseline (`aniso_r32_no_ppi_prior`) has **1,201 parameters and 2,400 gzip bytes**.

---

## 4. Protocol G1: Human-to-Yeast Transfer Root-Cause Dissection & Fix

### Four Quantified Root Causes of Prior `OpalV2` Failure on G1
1. **Hardcoded `MID` Zero-Shot Anchor (`k=0`):** Shipped `OpalV2.predict()` returns `MID = lo + 0.5*hi` (`0.06562`), whereas yeast SGA follows Multiplicative colony fitness `fA*fB` (`0.06292`), and `35.65%` of yeast pairs have `hi > 0` (`f > 1.0`).
2. **Anti-Calibrated Human Prior (`mu4`):** Raw human prior `mu4` yields `0.07049` at `k=0` on yeast because human CRISPR LFC screens are log-scale and saturation-compressed.
3. **NaN-Prior `gbm` Collinearity Explosion (`k=20`):** With all 7 human biological priors `NaN`, `gbm = MID + delta(lo, hi)` is nearly collinear with `[lo, hi]`, causing `OpalV2._fit` at `k=20` to produce wild cancelling weights (`b = [-0.14, +2.12, +1.78, -0.49, -1.29]`) and degrade RMSE to `0.06934 ± 0.00931`. Dropping `gbm` cuts this to `0.06718 ± 0.00675`.
4. **Hardcoded `gene_prop` Under-Shrinkage (`kappa=3.0` at `k=100, 500`):** At `k=500` random pairs across 1,542 yeast strains, mean observations per strain is `0.65`. Hardcoded `kappa=3.0` over-extrapolates single noisy residuals across hundreds of test pairs, adding `+0.00063` RMSE at `k=100` and `+0.00126` RMSE at `k=500`.

### Analytical Bias-Variance Floor & `OpalV3-Transfer` Result
On all 407,046 yeast pairs, the global 5-parameter OLS oracle over `[1, lo, hi, lo*hi, gbm]` achieves `RMSE = 0.06260` vs Multiplicative `0.06292` — a total global signal of only `0.000040` MSE. Any 4-parameter unshrunk fit at `k=20` pays estimation variance `(4/20)*0.0629^2 = 0.000792` (**20x larger than the true signal**). `OpalV3-Transfer` (assay-unit physical anchor at `k=0`; exact 4x4 Woodbury Bayesian Model Averaging over `{Mult, Add, MID}` with tight `prior_sd = 0.05` and no harmful `kappa=3.0`) fixes all four mechanisms:
- `k=0`: **0.06292** rounded (old: `0.06562`). The [unrounded result](receipts/results_growth_v3_frontier.json) matches the multiplicative null at `0.06292385749939415` and exceeds the locked `0.06292` limit. The other budgets met their thresholds, but the locked rule requires all four, so H-G1 is **REJECT**.
- `k=20`: **0.06321 ± 0.00046** (old: `0.06934 ± 0.00931`, variance cut 400x)
- `k=100`: **0.06331 ± 0.00077** (old: `0.06507 ± 0.00159`)
- `k=500`: **0.06291 ± 0.00024** (beats Multiplicative; old: `0.06512`)

---

## 5. Leakage, Corruption, & Honest Negative Audits

1. **G2-A-Strict Unordered ORF-Pair Leakage Audit (5-Fold CV):** Grouping all 407,046 rows by unordered ORF pair so none of the 8,814 reciprocal pairs (17,628 rows) straddle train/test: `OpalV3-CoComplex-Full` achieves **RMSE 0.05046 ± 0.00053, Idx 155.52, GI_r 0.5930, AUROC 0.8815, AUPR 0.4142** vs `Aniso-r32` **0.05411 ± 0.00050, Idx 135.25, GI_r 0.5054, AUROC 0.8470, AUPR 0.3330**. Zero reciprocal leakage.
2. **C4 Shuffled-ID Permutation Null Sanity Check:** Permuting training residuals yields `GI_r = -0.0019, AUROC = 0.5004, AUPR = 0.0233` — zero structural/split leakage.
3. **Corruption & Sparsity Stress Tests (G2-A Fold 0):**
   - Moderate label noise (`sigma = 0.02`): `OpalV3` **0.05132** (`GI_r 0.5750`) beats `Aniso-r32` `0.05405` (`GI_r 0.5080`).
   - Test fitness corruption (`sigma = 0.02`): `OpalV3` **0.05673** (`GI_r 0.4921`) beats `Aniso-r32` `0.06012` (`GI_r 0.4031`).
   - Training sparsity `50%` and `25%`: `OpalV3` beats `Aniso-r32` at both (**0.05583 vs 0.05745**; **0.06016 vs 0.06047**).
   - **HONEST NEGATIVE / STRESS-TEST VULNERABILITY:** Under extreme synthetic label noise (`sigma = 0.05, 0.10`) or extreme sparsity (`10%`), fixed-`lam=1.55` full-spectrum Wiener + CoComplex overfits injected noise (`0.05906 vs 0.05687` at `sigma=0.05`; `0.08849 vs 0.06969` at `sigma=0.10`; `0.06374 vs 0.06311` at `10%`). Adaptive Marchenko-Pastur `lam` scaling from the empirical bulk edge is the clean remedy for future work.
4. **DEV Negatives Published in Full:**
   - **Heteroscedastic `sd`-EM weighting:** Hurts RMSE (`0.05255 -> 0.05339`) and AUPR (`0.3619 -> 0.3387`) because colony replicate `sd` is biologically confounded with strong negative GI magnitude (`mean_eps = -0.0456` for `sd > 0.12`), causing attenuation bias on synthetic lethals.
   - **Full row/col variance normalization (`gamma = 1.0`):** Improves `GI_ρ` (`0.3992`) and AUROC (`0.8598`) but degrades L2 RMSE (`0.05353`) and AUPR (`0.3358`) by under-weighting hub genes; partial balancing `gamma = 0.40` dominates both.
   - **G2-B PSD PPR-KRR:** Underperforms PPR Nadaraya-Watson (`0.05806, GI_r 0.2958` vs `0.05742, GI_r 0.3276`) because unconstrained negative kernel weights extrapolate poorly on sparse PPI neighborhoods.
   - **Sick-mutant activity scaling (`sick_c > 0`):** Mild gain on rank-32 ALS (`0.05412 -> 0.05401`), hurt when combined with Wiener spectral completion.

---

## 6. Artefacts Produced

- `/workspace/opal_growth_frontier/PREREGISTRATION_GROWTH_V3_FRONTIER.md`
- `/workspace/opal_growth_frontier/PREREGISTRATION_GROWTH_V3_FRONTIER.sha256.json`
- `/workspace/opal_growth_frontier/run_growth_v3_frontier.py` (GPL-3.0-only)
- `/workspace/opal_growth_frontier/results_growth_v3_frontier.json` (`PYTHONHASHSEED=0`)
- `/workspace/opal_growth_frontier/results_growth_v3_frontier_rep.json` (`PYTHONHASHSEED=999`)
- `/workspace/opal_growth_frontier/GROWTH_V3_FRONTIER_REPORT.md`
- DEV-only exploration scripts: `dev_explore_wave1.py`, `dev_explore_wave2.py`, `dev_explore_wave3a.py`, `dev_explore_g1.py`, `dev_explore_wave3c.py`, `dev_explore_wave4.py`, `dev_explore_quick.py`.
