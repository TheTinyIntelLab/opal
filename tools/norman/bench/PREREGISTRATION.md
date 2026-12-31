# Pre-Registration: `norman-expression` Benchmark Track & Opal v2 Norman Promotion Rules

- **Timestamp (IST, UTC+5:30):** 2026-12-31 09:05 IST
- **Track Name:** `norman-expression` (standalone track; never averaged with `growth` or `emeraldbay-chem`)
- **Context & Endpoint:** `K562/CRISPRa/Norman2019` population-mean expression-effect vector over 10,623 eligible Ensembl genes on `log2` scale (`log2(mean_norm + 1) - log2(control_norm + 1)`, normalized to median control library size `14048.0`), matching Opal v1 `gene_order` and `references.npz`.
- **Primary Data:** NCBI GEO `GSE133344` (Norman et al., *Science* 2019), 105 single perturbations, 126 double perturbations.

## 1. Benchmark Contract (Aligned with Opal-Bench)
- **Anchor Baseline:** `ADD` (`y_hat(a, b) = s_a + s_b`). Anchor score = `100.000` (higher is better).
- **Few-Shot Budgets:** `k in {0, 5, 10, 20, 50}` observed pairs in the target context; 20 deterministic MD5-seeded draws per `k > 0`, 1 draw at `k = 0`.
- **Metrics:**
  1. All-gene MSE ratio vs `ADD`: `G_all(k) = exp(mean_r log(MSE_all(model; k, r) / MSE_all(ADD; k, r)))`, `Ratio_all = exp(mean_k log G_all(k))`, `Score_all = 100.0 / Ratio_all`.
  2. Top-20 DE-gene MSE ratio vs `ADD`: per-pair top-20 genes by `|y_true|` (evaluation-only, never provided to models), `G_de20(k) = exp(mean_r log(MSE_de20(model; k, r) / MSE_de20(ADD; k, r)))`, `Ratio_de20 = exp(mean_k log G_de20(k))`, `Score_de20 = 100.0 / Ratio_de20`.
  3. **Headline `norman-expression` Score:** `Norman_Score = sqrt(Score_all * Score_de20) = 100.0 / sqrt(Ratio_all * Ratio_de20)`.
  4. **Pearson delta:** mean per-pair Pearson correlation across all 10,623 genes (`pearson_delta_all`) and across per-pair top-20 DE genes (`pearson_delta_de20`).
- **Splits:**
  - **DEV pool (86 pairs):** used exclusively for model development, ablations, and hyperparameter selection via `dev_fewshot` (`k in {0,5,10,20,50}`), `dev_gene_folds` (5-fold gene holdout for 0-seen/1-seen), `dev_pair_folds` (5-fold 2-seen), and `dev_loco` (86-fold).
  - **SEALED HOLDOUT (40 pairs = 8 `0-seen` + 20 `1-seen` + 12 `2-seen`):** confirm-only. Never used for model or hyperparameter selection. Every sealed-holdout evaluation is logged in `SPENT_HOLDOUT_LEDGER.json`.
  - **Full-dataset LOCO (126-fold):** leaderboard comparability column only; never used for selection.
- **Resource & Footprint Caps:**
  - `CAP_CPU = 600s` single-thread CPU time (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`).
  - `CAP_RAM = 8 GB` peak RSS in isolated worker subprocess.
  - Every entrant receipt records `n_params`, `raw_bytes`, `gzip_bytes`, `peak_ram_mb`, `cpu_time_s`, `wall_time_s`, and SHA-256 hashes.

## 2. Pre-Registered Promotion Rules for Opal v2 Norman
An Opal v2 Norman candidate is selected strictly on **DEV** (`dev_fewshot` + `dev_gene_folds` + `dev_pair_folds`). Before touching the sealed holdout, ONE candidate (the DEV champion) is frozen and evaluated ONCE on the sealed holdout.

**PROMOTE** requires ALL of the following on the **SEALED HOLDOUT**:
1. **Beat `ADD` overall:** Sealed holdout `Norman_Score > 103.0` (i.e. > 3% composite geometric MSE reduction vs `ADD`), with BOTH `Score_all > 102.0` AND `Score_de20 > 102.0` (no gaming one metric at the expense of the other).
2. **Beat every registered baseline:** Sealed holdout `Norman_Score` strictly exceeds `ADD`, `MID`, `ZERO`, `TRAIN_MEAN`, `MAX_ABS`, `SINGLES_RIDGE`, `PCA_LINEAR_RIDGE`, `OPAL_V1_KERNEL`, and `GEARS_LITE_CPU`.
3. **Positive generalization across regimes (full-DEV train `k = 86`):** Beats `ADD` on `2-seen`, `1-seen`, and does not catastrophically degrade `0-seen` (0-seen composite ratio `<= 1.00`, i.e., at least matching `ADD`).
4. **No degradation at `k = 0`:** At `k = 0` (zero observed pairs), composite ratio `<= 1.00` (never worse than `ADD`).
5. **Exact pair-order symmetry:** `max |f(a, b) - f(b, a)| <= 1e-10`.
6. **Small-model footprint:** Fits comfortably under `CAP_CPU = 600s` and `CAP_RAM = 8 GB`, smaller and faster than `OPAL_V1_KERNEL` (`7.2 MB` raw, `945,535` params), GPL-3.0-only, zero upstream data/embeddings redistributed.

If ANY criterion fails, the verdict is an **HONEST NEGATIVE** (do not promote; publish the negative and diagnostic breakdown openly).
