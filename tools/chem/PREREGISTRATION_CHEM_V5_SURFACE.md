# Pre-Registration — Chemical Combinations Frontier Push (Stage 3e: OpalV2PlusChem-Surface)

- **Owner / Lab:** Arjun Vijay Prakash, The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/)
- **Track:** Chemical Combinations (External Benchmark: NCI-ALMANAC / comboFM)
- **Date (IST):** 2027-01-01
- **Dataset & Licence:** NCI-ALMANAC (`ComboDrugGrowth_Nov2017.csv`, Holbeck et al. 2017, **US Government Public Domain**), exact same preprocessing as `run_chem_v4_spline.py`: 362,754 unique `(CELLNAME, NSC1, CONC1, NSC2, CONC2)` rows, 50 FDA drugs, 617 pairs, 60 NCI-60 cell lines, 36,632 matrices. Zero restricted-licence labs used; zero upstream data redistributed; code/weights GPL-3.0-only.
- **Dev-Only Selection Guarantee:** All model design, diagnostics, ablations, and hyperparameter choices were performed strictly on inner-DEV splits carved from Fold 0 training indices ONLY (`itr_b/iva_b`, `itr_c/iva_c`, plus a synthetic severe cell-starvation stress test `min_cell_tr=40`). Zero sealed 5-fold CV scores have been computed for any Stage 3e candidate prior to locking this document.

## 1. Exact Evaluation Splits (Identical to Stage 3d `run_chem_v4_spline.py`)
1. **Primary Scenario B (`GroupKFold(5)` on `mat_id`):** Exact deterministic split for continuity with Bench 3 and v4 (includes Fold 4 cell-starvation stress where `min_cell_tr = 42`).
2. **Secondary Scenario B-Balanced (SHA-256 shuffled `mat_id`, seed `nci_scenB_balanced_5fold`):** Balanced across all 60 cell lines; direct comparison vs `OpalV2PlusChem-Spline` (8.531), `HistGradientBoosting` (8.677, 351.0 KB gz, 122.3 ms pred), and `RandomForest` (9.102, 4.16 MB gz, 59.4 ms pred).
3. **Scenario C — Unseen Drug Pair (`GroupKFold(5)` on `pair_id`):** Direct comparison vs `OpalV2PlusChem-Spline` (9.612), `OpalV2PlusChem` v1 (9.570), `HistGradientBoosting` (9.683), and `RandomForest` (9.839).

## 2. Pre-Registered Hypotheses & Promotion Rules

### H1 — `OpalV2PlusChem-Spline-Fast` (Zero-Allocation Precomputed Stage-1 Path for v4)
- **Hypothesis:** Pre-folding the 6 linear/bilinear FiLM blocks into `50x60` and `50x50` lookup tables, replacing dense `D_blk`/`C_blk` materialization with direct indexed accumulation, and replacing the Python dict pair lookup with an `int32` LUT yields bit-equivalent predictions to `OpalV2PlusChem-Spline` while slashing predict time by >5x.
- **PROMOTE Rule:**
  1. Max absolute prediction difference vs reference `OpalV2PlusChem-Spline` `< 1e-11` on all 3 splits.
  2. Pair-order symmetry residual `< 1e-12`.
  3. Mean predict time for 72.5k rows `< 100 ms` (beating HistGBDT's `122.3 ms` and >5x faster than v4's `565 ms`).

### H2 — `OpalV2PlusChem-Surface-Lite` (Compact Pareto Champion)
- **Architecture:** Potency-normalized concentration `c_rel`, NCI formula discrepancy `eg_diff`, cytostatic/cytotoxic `g=0` regime hinges, 128-center multi-scale Rational-Quadratic (`rq2`) Nyström dose-response kernel (`lam_rbf=20`), expanded symmetric `D_blk` (25 feats/drug) & `C_blk` (26 feats/cell), Empirical-Bayes symmetric 4-feature `(Drug, Cell)` surface (`lam_dc=100`), 4-basis bilinear `Drug x Drug` surface, 16-feature anisotropic per-pair spline (`tau_pair=4`), symmetric 3-way CP tensor (`r=12, cp_lam=200`), 3-pass BCD, physical `-100` floor, chunked low-RAM fit & fast chunked predict.
- **PROMOTE Rule (Compact Pareto Champion):**
  1. Beats `OpalV2PlusChem-Spline` on ALL THREE splits by at least `-0.15` RMSE on Scen B Balanced (`< 8.381`), `-0.10` RMSE on Scen B Primary (`< 8.812`), and `-0.15` RMSE on Scen C (`< 9.462`).
  2. Beats `HistGradientBoosting` and `RandomForest` on ALL THREE splits.
  3. Footprint `< 80 KB` gzipped (>4x smaller than HistGBDT's 351 KB).
  4. Mean predict time `< 150 ms` for 72.5k rows.
  5. Symmetry residual `< 1e-11`, cross-process bit-exact (`0.0` max diff) between `PYTHONHASHSEED=0` and `999`.

### H3 — `OpalV2PlusChem-Surface` (Full Frontier Champion)
- **Architecture:** Full model with 384-center multi-scale Rational-Quadratic (`rq2`) Nyström kernel (`lam_rbf=25`), expanded symmetric `D_blk`/`C_blk`, 14-feature anisotropic EB `(Drug, Cell)` surface (`lam_dc=180`), 10-basis bilinear `Drug x Drug` surface (`lam_dd=100`), 24-feature anisotropic per-pair spline (`tau_pair=4`), `Pair x Cell-PC x [1, eg]` (`r=4, lam_pc=300`), symmetric 3-way + `eg`-modulated 4-way CP tensor (`r=12, cp_lam=200`), 3-pass BCD, physical `-100` floor, chunked low-RAM fit & fast chunked predict.
- **PROMOTE Rule (Overall Frontier Champion):**
  1. Beats `OpalV2PlusChem-Spline` on ALL THREE splits by at least `-0.25` RMSE on Scen B Balanced (`< 8.281`), `-0.20` RMSE on Scen B Primary (`< 8.712`), and `-0.25` RMSE on Scen C (`< 9.362`).
  2. Beats `OpalV2PlusChem` v1's previous Scen C best (`9.570`) by at least `-0.20` RMSE (`< 9.370`).
  3. Strictly beats `OpalV2PlusChem-Surface-Lite` on ALL THREE splits.
  4. Footprint `< 175 KB` gzipped (>2x smaller than HistGBDT's 351 KB and >23x smaller than RF's 4.16 MB).
  5. Symmetry residual `< 1e-11`, cross-process bit-exact (`0.0` max diff) between `PYTHONHASHSEED=0` and `999`.

## 3. Recorded Inner-DEV Negatives (Not Promoted)
1. **Column-centered multi-view monotherapy SVD (`M_rc, M_std, M_slp`):** Degraded both Scen B (`8.5921` vs `8.5829`) and Scen C (`9.1318` vs `9.1095`) on inner-DEV; dropped.
2. **4-pass BCD (`n_bcd=4`):** Marginal `-0.001` on Scen B (`8.2504` vs `8.2515`) at the cost of `+0.024` overfitting on Scen C (`8.8689` vs `8.8445`); dropped in favor of `n_bcd=3`.
3. **Unconstrained `Pair x Cell` ALS (prior Stage 3d negative):** Confirmed replaced by factorized `Pair x Cell-PC x [1, eg]` (`r=4`) + symmetric 3-way/4-way `Drug x Drug x Cell` CP tensor.

## 4. Mandatory Audits Before Final Verdict
- **Cross-Process Bit-Exactness:** Full run under `PYTHONHASHSEED=0` vs `PYTHONHASHSEED=999`, asserting `0.0` max diff on all metrics.
- **Leakage Audit:** Programmatic assertions of zero group overlap per fold and strict `tr_idx`-only estimation of every statistic (`d_c_mu, d_c_sd, dc_gmean, drug_emb, cell_emb, rbf_C, rbf_mu, rbf_inv_sd`).
- **Corruption & Robustness Audit (Scen B Balanced Fold 0):** Gaussian noise on test `gA, gB` (`sigma = 2, 5, 10`) and test `log10(conc)` jitter (`sigma = 0.5`), compared head-to-head against `OpalV2PlusChem-Spline` and `HistGradientBoosting`.
