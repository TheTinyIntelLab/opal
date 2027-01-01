# Pre-Registration: Opal v3 Norman Expression Deep Research Push

- **Locked Timestamp (IST):** 2027-01-01T13:18:00+05:30
- **Lab:** The Tiny Intelligence Lab (https://thetinyintelligencelab.vercel.app/)
- **Licence:** GPL-3.0-only for all shipped code and weights; zero upstream data redistributed.
- **Workspace:** `/workspace/opal_norman_deep/`
- **Model File (Frozen):** `/workspace/opal_norman_deep/opal_v3_norman.py`

## 1. Development & Selection Hygiene (Completed Prior to Lock)
- All 102 candidate configurations across Rounds 1–4 were evaluated **strictly on DEV**:
  1. Opal-Bench internal DEV (`splits.json["dev_idx"]`, 86 pairs, `k in {0, 5, 10, 20, 50}`, 20 draws/k), and
  2. PerturBench Seed-42 inner 5-fold CV (strictly inside the 38 training duals; HVG-5000 computed on singles + 38 train duals only).
- **Zero** Opal-Bench sealed holdout pairs (40 pairs), **zero** Ahlmann-Eltze published test splits (302 pairs), and **zero** PerturBench test duals (5 seeds × 88 pairs) were evaluated prior to this lock.

## 2. Frozen Candidates Evaluated (Confirm-Only, Single-Touch)
1. **`OPAL_V2_PLUS_NORMAN_SMALL`** (incumbent champion reference, `/workspace/opal_v2_plus/norman/opal_v2_plus_norman.py`, DEV 131.569, sealed 147.649, Ahlmann-Eltze L2 2.2635, PerturBench Cos 0.8611, 20,816p / 39.0 KB gz on full DEV).
2. **`OPAL_V2_PLUS_NORMAN_RANKCAL`** (incumbent rank-calibrated Pareto reference).
3. **`OPAL_V3_NORMAN_SMALL`** (`make_opal_v3_small`, DEV 134.032 [+2.463], 19,752p / 37.3 KB gz): cis-target preservation + spike-and-slab EB (`spike_z=10, wsp=7`) + `lam_epi=20` + trace-normalized pair-state & SNR multi-view kernel + zero-param `sq_relu_snr` orthogonal basis (`r=60, c=16`) + kernel-predictable emergent head (`m=400, r=16`) + biophysical floor clip.
4. **`OPAL_V3_NORMAN_BALANCED`** (`make_opal_v3_balanced`, DEV 133.847 [+2.278], DEV All 134.717, PB inner-CV Cos 0.8711, 20,072p / 37.8 KB gz): same architecture with `odd_even_snr` orthogonal basis (`r=80, c=16`), balanced kernel weights, and no spike-and-slab.
5. **`OPAL_V3_NORMAN_RANKCAL`** (`make_opal_v3_rankcal`, PB inner-CV CosRank 0.0071, RMSERank 0.0164, 19,857p / 37.7 KB gz): V3 architecture with Systema systematic-mean debiasing (`beta_sys=0.20, w_mu=0.0, eb_c=0.5, wiener=0.0`).

## 3. Benchmarks, Splits & Exact Protocol Reuse
- **Benchmark A — Opal-Bench Sealed (`norman-expression`):** `splits.json["holdout_idx"]` (40 sealed pairs, `k in {0, 5, 10, 20, 50}`, 20 MD5-seeded draws/k, exact `scorer.py` metrics: `Norman_Score`, `score_all`, `score_de20`, `pearson_delta_all`, `pearson_delta_de20`).
- **Benchmark B — Ahlmann-Eltze, Huber & Anders (*Nature Methods* 2025, `s41592-025-02772-6`):** Exact 5 published splits (`exact_5splits.json`, 302/310 matched pairs, top 1,000 Panel-B genes, `ln` scale). Primary: mean L2 (↓) + paired Wilcoxon test vs incumbent `OPAL_V2_PLUS_NORMAN_SMALL`. Secondary: PearsonΔ, GI residual r, Top-1% / Top-5% GI ROC-AUC & PR-AUC.
- **Benchmark C — PerturBench (*NeurIPS* 2025, Apache-2.0) + Systema (*Nature Biotech* 2025):** Exact 5 seeds `[42, 43, 44, 45, 46]`, 38 train / 88 test duals, HVG-5000 & ALL-10623. Metrics: Cosine logFC (↑), CosRank (↓), RMSE (↓), RMSERank (↓), DEG@20 (↑), Systema PearsonΔ all / 20DE (↑), Systema Centroid Accuracy (↑), NormRatio.

## 4. Pre-Registered Promotion Rules (Blunt Verdicts — No Post-Hoc Tuning)
1. **Opal-Bench Sealed Promotion (Bench A):**
   - **PROMOTE** `OPAL_V3_NORMAN_SMALL` (or `BALANCED`) over `OPAL_V2_PLUS_NORMAN_SMALL` (`147.649`) iff sealed `Norman_Score >= 148.65` (`+1.0` pt minimum gain) AND gzipped footprint `<= 45.0 KB` AND `symmetry_max_diff < 1e-12` AND bit-exact across `PYTHONHASHSEED=0` vs `999`. Otherwise **REJECT**.
2. **Ahlmann-Eltze External Promotion (Bench B):**
   - **PROMOTE** over `OPAL_V2_PLUS_NORMAN_SMALL` (`L2 = 2.2635`) iff mean L2 `< 2.2635` with paired Wilcoxon `p < 0.01` across the 302 test pairs AND `symmetry_max_diff < 1e-12`. Otherwise **REJECT**.
3. **PerturBench + Systema External Promotion (Bench C):**
   - **PROMOTE** primary/balanced candidate over `OPAL_V2_PLUS_NORMAN_SMALL` iff HVG-5000 Cosine logFC `> 0.8611` AND RMSE `< 0.0642`. Otherwise **REJECT** (and report exact trade-off bluntly).
   - **RANK-FIX VERDICT (`OPAL_V3_NORMAN_RANKCAL`):** **PROMOTE RANK-FIX** iff it beats raw `additive` on BOTH `cosine_logfc_rank` (`< 0.0058`) AND `rmse_mean_rank` (`< 0.0143`) while beating `OPAL_V2_PLUS_NORMAN_RANKCAL` (`Cos > 0.8552, RMSE < 0.0658`). Otherwise **REJECT RANK-FIX** and report exact Pareto numbers bluntly.
4. **Robustness, Leakage & Reproducibility Gates:**
   - Must pass (a) exact symmetry `< 1e-12`, (b) bit-exact cross-process reproducibility (`PYTHONHASHSEED=0` vs `999`, diff `0.0`), (c) permutation leakage test (shuffled training pair labels collapse to null/worse than additive), (d) graceful fallback when optional `ctx` keys (`control, targets, gene_symbols`) are omitted, and (e) corruption stress tests (Gaussian noise on singles + random gene dropout) showing strictly superior robustness vs `additive` and non-degradation vs `OPAL_V2_PLUS_NORMAN_SMALL`.
