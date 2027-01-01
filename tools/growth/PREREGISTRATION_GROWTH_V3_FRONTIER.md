# Pre-Registration: Opal Growth v3 Frontier Push — Spectral Co-Complex Completion, Multi-Hop PPI Cold-Start, and G1 Transfer Dissection

- **Locked Timestamp (IST):** 2027-01-01T13:15:00+0530
- **Lab:** The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/)
- **Licence:** GPL-3.0-only for all code and weights; zero upstream data redistributed.
- **Workspace:** `/workspace/opal_growth_frontier/`
- **Dev Selection Policy:** All architecture, hyperparameter, and ablation choices were made strictly on the inner DEV splits inside Fold 0 train (`kuzmin_dev_inner_split` and `kuzmin_dev_g2b_split`). Zero sealed 5-fold test splits were evaluated prior to this lock.

---

## 1. Datasets & Licence Audit

1. **Primary Benchmark:** Kuzmin et al. (2018) *Science* (`doi:10.1126/science.aao1729`), `AdditionalDataS1.tsv` distributed via `ma-compbio/DANGO` (*Cell Systems* 2026) under **MIT License**.
   - 407,046 clean digenic *S. cerevisiae* SGA pairs (361 queries / 356 unique ORFs x 1,181 arrays / 1,180 unique ORFs; 9,213 stringent negative GIs at `eps < -0.08, p < 0.05`).
   - 100% cross-species and disjoint from Opal-Bench human labs.
2. **External Cold-Start Biological Prior (Protocol G2-B External-Prior Track ONLY):** Six *S. cerevisiae* PPI networks (`experimental`, `database`, `coexpression`, `neighborhood`, `fusion`, `cooccurence`) from STRING v9.1 (released 2013 — five years before Kuzmin 2018, zero temporal leakage) distributed in `ma-compbio/DANGO` under **MIT License** (STRING upstream CC-BY). Never used in G2-A zero-external-data comparisons; zero upstream data redistributed.

---

## 2. Splits (Exact Parity with Prior Champion + Strict Leakage Audits)

- **G2-A (Standard Unseen Pair, 5-Fold SHA-256 CV):** Exact `sha_seed("kuzmin_g2a_5fold")` 5-fold split over all 407,046 digenic rows (identical to `run_growth_v2_aniso.py`).
- **G2-A-Strict (Leakage Audit — Unordered ORF-Pair 5-Fold CV):** 5-fold SHA-256 CV (`sha_seed("kuzmin_g2a_strict_orf_5fold")`) grouped by unordered ORF pair `{min(q_orf, a_orf), max(q_orf, a_orf)}` so none of the 8,814 reciprocal ORF pairs (17,628 rows) can straddle train and test.
- **G2-B (Cold-Start Unseen Query, 5-Fold SHA-256 CV):** Exact `sha_seed("kuzmin_g2b_5fold")` 5-fold split over all 361 queries (identical to `run_growth_v2_aniso.py`).
- **G2-B-Strict (ORF-Overlap Audit):** Stratified reporting on G2-B test queries split into (a) the 219 query ORFs with ZERO presence in the array library and (b) the 137 query ORFs that also appear as array ORFs.
- **G1 (Human-to-Yeast Transfer):** Exact `sha_seed(f"kuzmin_g1_k{k}_d{d_i}")` 20-draw protocol for `k in {0, 20, 100, 500}` (identical to `run_growth_external.py`).

---

## 3. Frozen Candidate Models & Pre-Registered Promotion Rules

### Track A — G2-A Unseen Pair (ZERO External Data)
Prior Champion: `OpalV2PlusGrowth-Aniso-r32` (RMSE `0.05376`, Idx `137.00`, GI_r `0.5145`, GI_rho `0.3479`, AUROC `0.8502`, AUPR `0.3440`, 93.7 KB gz) and `Aniso-r16` (RMSE `0.05544`, 48.7 KB gz).

1. **H-A1: `OpalV3-Growth-CoComplex-Full`**
   - Architecture: Multiplicative anchor `fA*fB` + symmetric 20-term fitness spline (`reg=10.0`) + joint EB main effects (`tau=10.0`) + Variance-Balanced Iterative Wiener Spectral Completion (`lam=1.55, power=2.0, gamma=0.40, n_iter=35`) + Dual-Sided Non-Linear Co-Complex Profile-Correlation Kernel (`p=5, tau=0.5, w=1.5, it=2`), stored as int8 quantized full matrix `M`.
   - **PROMOTE iff ALL hold on 5-fold G2-A:**
     - Mean RMSE `< 0.05200` AND beats `Aniso-r32` on 5/5 folds.
     - Mean GI Pearson `r >= 0.5600`.
     - Mean Neg-GI AUROC `>= 0.8650` AND Mean Neg-GI AUPR `>= 0.3800`.
     - Max fitness-swap symmetry error `<= 1e-12`, gzipped footprint `<= 250 KB`, mean CPU fit `< 5.0 s`, bit-exact across `PYTHONHASHSEED=0` vs `999`.

2. **H-A2: `OpalV3-Growth-Compact-r64`**
   - Architecture: Rank-64 per-component int8-quantized SVD distillation of `OpalV3-Growth-CoComplex-Full`.
   - **PROMOTE iff ALL hold on 5-fold G2-A:**
     - Mean RMSE `< 0.05260` AND beats `Aniso-r32` on 5/5 folds.
     - Mean GI Pearson `r >= 0.5500`, AUROC `>= 0.8600`, AUPR `>= 0.3750`.
     - Gzipped footprint `< 93.7 KB` (strictly smaller than old `Aniso-r32`), symmetry `<= 1e-12`, bit-exact.

3. **H-A3: `OpalV3-Growth-Tiny-r32`**
   - Architecture: Rank-32 per-component int8-quantized SVD distillation of `OpalV3-Growth-CoComplex-Full`.
   - **PROMOTE iff ALL hold on 5-fold G2-A:**
     - Mean RMSE `< 0.05350` (beats BOTH old `Aniso-r16` AND old `Aniso-r32`!).
     - Gzipped footprint `< 48.7 KB` (strictly smaller than old `Aniso-r16`), symmetry `<= 1e-12`, bit-exact.

### Track B — G2-B Cold-Start Unseen Query (External MIT PPI Prior Track)
Prior Champion (no PPI): `OpalV2PlusGrowth-Aniso` (RMSE `0.06236`, Idx `101.56`, GI_r `0.0907`, AUROC `0.6932`, AUPR `0.0531`).

4. **H-B1: `OpalV3-Growth-ColdStart-PPI`**
   - Architecture: Multiplicative anchor + symmetric 20-term fitness spline + array main effects `ba` (`tau=10.0`) + 8-parameter Direct 6-Net + 2-Hop QA PPI Ridge (`reg=10.0`) + 6,400-gene Multi-Hop PPR Nadaraya-Watson Query Propagation (`alpha_1=1.0, alpha_2=0.5, alpha_3=0.25, tau=0.20`).
   - **PROMOTE iff ALL hold on 5-fold G2-B:**
     - Mean RMSE `< 0.06000` AND beats `Aniso-r32` on 5/5 folds.
     - Mean GI Pearson `r >= 0.3000`.
     - Mean Neg-GI AUROC `>= 0.7800` AND Mean Neg-GI AUPR `>= 0.1800`.
     - Mean CPU fit `< 5.0 s`, bit-exact across `PYTHONHASHSEED=0` vs `999`.

### Track C — G1 Human-to-Yeast Transfer (Root-Cause Dissection & Fix)
Prior Shipped Human `OpalV2`: `k=0` `0.06562`, `k=20` `0.06934 ± 0.00931`, `k=100` `0.06507`, `k=500` `0.06512`.

5. **H-G1: `OpalV3-Transfer`**
   - Architecture: Assay-unit physical anchor at `k=0` (relative fitness -> Multiplicative), and for `k >= 20` exact Woodbury Bayesian Model Averaging over `{Multiplicative, Additive, MID}` + collinearity-free symmetric basis `[1, sA+sB, sA*sB, |sA-sB|]` with tight Empirical Bayes shrinkage (`prior_sd = 0.05`), zero hardcoded `kappa=3.0` gene_prop harm.
   - **PROMOTE iff ALL hold across 20 draws:**
     - `k=0` RMSE `<= 0.06292`; `k=20` RMSE `< 0.06400` and std `< 0.00100`; `k=100` RMSE `< 0.06360`; `k=500` RMSE `<= 0.06292`.

---

## 4. Mandatory Audits

1. **Leakage Audits:** G2-A-Strict unordered-ORF-pair 5-fold CV; G2-B-Strict non-overlapping vs overlapping ORF stratification; Shuffled-ID permutation null sanity check (`GI_r ~ 0.0, AUROC ~ 0.50`).
2. **Corruption & Robustness Audits (G2-A Fold 0):**
   - Training label Gaussian noise `sigma in {0.02, 0.05, 0.10}` (clean test).
   - Training pair subsampling `{50%, 25%, 10%}`.
   - Test single-mutant fitness corruption `sigma = 0.02`.
3. **Reproducibility Audit:** Two independent subprocess runs with `PYTHONHASHSEED=0` and `PYTHONHASHSEED=999` must produce identical JSON hashes / exact bit-for-bit metrics.
