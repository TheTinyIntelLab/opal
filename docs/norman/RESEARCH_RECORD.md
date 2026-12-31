# Research Record — Opal v2 (`norman-expression`)

All development, diagnostics, ablations, and model selection were performed strictly on **DEV** (86 pairs). The single frozen DEV champion (`OPAL_V2_NORMAN`) was evaluated once for promotion on the **40-pair sealed holdout** (8 `0-seen`, 20 `1-seen`, 12 `2-seen`) and logged in the [spent holdout ledger](../../tools/norman/bench/SPENT_HOLDOUT_LEDGER.json).

## Part 1 — Audit of Opal v1 & Sealing the `norman-expression` Track
- **Opal v1 audit (`TheTinyIntelLab/opal-norman`):** `manifest.json` has `test_double_expression_included: false`, `evaluator_access: false`, `new_fits: 0`, `new_biological_scores: 0`; HF packaging ran only an inference smoke test (`AHR + KLF1`). Its original v1 development report (`docs/model_development_20261020.md`) marked its expression-composition hypothesis **FAILED HYPOTHESIS**. Its internal 38-pair `benchmark_pairs` contained **0** `0-seen`, **4** `1-seen`, and **34** `2-seen` pairs, and 27/40 of our sealed holdout pairs overlap v1's 88 training pairs.
- **Blind refit of `OPAL_V1_KERNEL` on our sealed track:** Scored **116.434** (`All = 103.501`, `DE20 = 130.984`) at **924,287 params** and **6,920.4 KB gzipped** — establishing a strong #1 baseline to beat, ahead of `SINGLES_RIDGE` (`112.943`), `GEARS_LITE_CPU` (`108.338`), `CPA_BIOLORD_CPU` (`105.415`), and `ADD` (`100.000`).
- **Pre-registration:** [PREREGISTRATION.md](../../tools/norman/bench/PREREGISTRATION.md) (SHA-256 `eacb15da...`) and [splits.json](../../tools/norman/bench/splits.json) (SHA-256 `b710cd23...`) were hashed and frozen at `2026-12-31 09:05 IST` before any scoring.

## Part 2 — Named Research Cycles (DEV-Only)

### Cycle 1 — Residual Diagnosis & Zero-Shot Biophysical Physics (`cycles/cycle1_dev_diagnosis.py`)
- **Finding 1 (Noise floor):** Split-half analysis of GEO `GSE133344` cells showed 32.8% of `ADD` all-gene MSE is irreducible finite-cell sampling noise, vs only 4.9% of top-20 DE MSE (95.1% real biological non-additivity).
- **Finding 2 (Zero-shot `k = 0` breakthrough):** Empirical Bayes single denoising (`eb_c = 1.5`, using `control_sd` and `single_n_cells`) + concordant transcriptional saturation (`-0.30 * conc`) jumped `k = 0` DEV score from `100.00` to **108.10** (`All = 111.31`, `DE20 = 104.99`) with 0 fitted parameters.
- **Negative 1 (`BioLaw8`):** Fitting an 8-parameter global linear composition law on unweighted all-gene MSE boosted `All` to `114.89` but crashed `DE20` to `86.86` (overall DEV `100.44`), because 10,500 noisy low-effect genes induced ~0.75 global damping that biased the top-20 DE genes. Lesson: separate variance shrinkage (EB) from large-effect saturation/epistasis.

### Cycle 2 — Biophysical Base + Partner Residuals & Unified Denoised Kernels (`cycles/cycle2_biophysical_and_kernels.py`, `cycle2b_unified_kernels.py`)
- **`BioPartner(lp=2.0, rk=0)`:** Additive perturbation residuals `r_a + r_b` on top of the biophysical base reached **DEV = 121.173** (`All = 119.408`, `DE20 = 122.965`), beating `OPAL_V1_KERNEL` (`116.308`) by +4.87 points.
- **`BioKern_full(a=0.5)`:** Unified denoised kernel (`I + C + C*C + G_rbf`) on the biophysical residual reached **DEV = 125.940** (`All = 120.066`, `DE20 = 132.102`, `k50 = 157.58`), +9.63 points above `OPAL_V1_KERNEL` — but still 913,582 params.
- **Compression breakthrough (`BioKern_singSVD16`):** Projecting dual coefficients onto the deterministic Singles-SVD basis (`Vt` derived from `ctx["singles"]`) got **DEV = 120.380** with only **1,380 parameters** (670x fewer than v1).

### Cycle 3 — Wide Architectural Families & Subspace Rank Discovery (`cycles/cycle3_wide_architectures.py`)
- **Zero-shot law ablations:** `Lp` soft-max (`107.89`) and cosine-gated saturation (`107.59`) both improved over `ADD` (`100.00`) but slightly trailed clean `EB1.5 + conc(0.30)` (`108.10`).
- **Singles-SVD rank sweep (`r = 16, 24, 32, 48, 64`):** `SubKern(rank=64)` reached **DEV = 122.972** (`All = 121.327`, `DE20 = 124.640`) with **5,508 params**.
- **Key biological diagnosis:** `SubKern(rank=64)` beat `BioKern_full` on `All` (`121.33` vs `120.07`) by denoising orthogonal noise, yet lagged on `DE20` (`124.64` vs `132.10`) because **~15–20% of top-20 DE combinatorial epistasis lives orthogonal to `span(singles)` (emergent double-only targets)**.

### Cycle 4 — Biophysical Epistatic Dominance Law & DeepSets Neural Net (`cycles/cycle4_epistasis_and_hybrid.py`)
- **`EpiDom211(lam=3.0)` (211 scalar params, < 1 KB):** Closed-form perturbation self-potency + partner-suppression law reached **DEV = 114.015** (`All = 118.219`, `DE20 = 109.962`), outperforming `SINGLES_RIDGE` (`110.40`), `GEARS_LITE_CPU` (`108.47`), and `CPA_BIOLORD_CPU` (`112.33`) with 100x–1,000x fewer parameters.
- **Negative 2 (`BioDeepSetsMLP`):** Symmetric DeepSets residual MLP (5,856 params, AdamW) scored only **DEV = 111.032** (`k5 = 104.82`) — gradient-based neural training overfits small `k` compared to closed-form ridge/kernel solutions.
- **Negative 3 (global `d0` in `EpiDom211`):** Including a global scaling scalar `d0` slightly hurt `0-seen DE20` (`1.119`); dropping `d0` in Cycle 5 fixed it completely.

### Cycle 5 — Hybrid Epistasis + Subspace + Sparse Emergent Head (`cycles/cycle5_hybrid_breakthrough.py`, `cycle5b_refinement.py`)
- Combining 210-param Epistasis (no `d0`) + Singles-SVD(64) + Sparse Emergent Head reached **DEV = 126.563** (`All = 123.694`, `DE20 = 129.498`) at **39,090 params** (and `126.216` at **18,746 params**).
- **Negative 4 (`+gEB` stacking):** Adding 10,623 per-gene slope parameters slightly lowered DEV (`126.442` vs `126.563`) while bloating parameters; dropped.
- **Diagnosis of emergent gene selection:** Selecting emergent genes by `max(|singles|)` missed true double-only emergent genes (which have small `|singles|` and large `|doubles - singles|`).

### Cycle 6 & 7 — Residual-Selected Emergent Head, `I * C` Kernel, `k`-Adaptive `alpha`, & `float16` (`cycles/cycle6_emergent_and_ic_kernel.py`, `cycle7_final_dev_selection.py`)
- Selecting top-600 orthogonal genes by **training residual energy** (`sum(res_orth^2)`), using full Singles-SVD rank `105`, adding the **shared-partner × similar-partner kernel `I * C`** + dual-scale RBF + `k`-adaptive `alpha(k) = 0.25 + 1.5 / sqrt(k)`, and quantizing to `float16` achieved:
  - **DEV Champion (`C7_Sharp` / `OPAL_V2_NORMAN`):** **DEV = 127.582** (`All = 124.190`, `DE20 = 131.065`), **23,560 params**, **44.0 KB gzipped**.
  - Ablating Epistasis dropped DEV from `127.467` to `125.864` (-1.603 pts for 210 params).
  - `float16` quantization had zero accuracy loss (`127.468` vs `127.467`).

## Sealed Holdout Confirmation (Single Confirm-Only Run)
- **`OPAL_V2_NORMAN` sealed holdout:** **138.564** (`All = 123.885`, `DE20 = 154.983`, `r_all = 0.8310`, `r_de20 = 0.9435`), #1 of 12 entrants across every `k` budget (`k=0: 117.99`, `k=5: 130.58`, `k=10: 136.81`, `k=20: 146.30`, `k=50: 165.65`), every generalization regime (`0-seen: 149.07`, `1-seen: 174.23`, `2-seen: 201.48`), and full 126-fold LOCO (`172.59`). **Verdict: PROMOTE.**

The historical run recorded pair-order differences of at most `8.9e-16`. The public API achieves exact equality by canonicalizing pairs. The Windows replay reproduced both DEV and sealed composite scores within `2.84e-14` of the frozen receipts. [Replay instructions](MODEL_CARD.md#load-or-replay-the-release)
