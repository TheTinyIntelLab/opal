# Opal-Bench Track Specification: `emeraldbay-chem`

**Track ID:** `emeraldbay-chem` (standalone; never averaged with `growth` or `norman-expression`)
**Status:** Sealed pre-registration (benchmark built and sealed before any Opal v2 model is scored)

## 1. Source Dataset & Live-Verified Provenance

| Field | Value |
|---|---|
| Dataset | Tahoe Bio / Tahoe Therapeutics — EmeraldBay (`tahoebio/EmeraldBay`) |
| Pinned Revision | `f2a0be6b02f731553657f0115c345b20bb020ede` |
| Licence (live-verified) | HF Dataset Card YAML: `license: cc-by-4.0`; `LICENSE.md` in pinned commit: `CC0 1.0 Universal`. Treated under the stricter **CC BY 4.0** attribution requirement to Tahoe Therapeutics / Tahoe Bio. No raw upstream data redistributed. |
| Scope | All 116 shards (`train-00000`..`train-00115`), 1,831,648 single-cell profiles, 52 cancer cell lines (48 with >=20 cells/condition), 91 treatments. |
| Reference Context Example | `CVCL_0320` = **HT-29** (human colon adenocarcinoma, 44Y female, ATCC HTB-38; verified via Cellosaurus API). |
| Aggregation | Population-mean `log2(1 + 10000 * x / libsize)` per `(cell_line, condition)` with `n_cells >= 20`; expression effect = `mean(condition) - mean(matched DMSO_TF vehicle)`. |
| Primary Gene Panel | Top **1,024** Ensembl genes selected strictly on `DMSO_TF` vehicle controls across all 116 shards (zero perturbation leakage). Secondary check: 2,048 vehicle-selected genes. |

### Pair Coverage Audit (41 arity-2 conditions, 1,956 valid rows across 48 cell lines)
- **17 exact-dose matched pair conditions** (8 unordered drug-pair families, 10 drugs, **808 rows**: 606 DEV, 202 SEALED; 15–17 pairs per cell line): both singles measured at the exact same dose in the same cell line.
- **9 unmatched-dose drug-matched pair conditions** (**432 rows**: 324 DEV, 108 SEALED): both drugs measured as singles in the same cell line, at *other* doses (natural unseen-dose split).
- **15 missing-single pair conditions** (**716 rows**): 6 with one drug unmeasured as a single (`PF-06952229`), 9 with neither drug measured as a single (`Dabrafenib+Trametinib`, `Tipiracil+Trifluridine`, `Trastuzumab+Tucatinib`). Excluded from single-anchored tracks and documented transparently.

### Audit of Opal v1 (`opal-emeraldbay`)
Opal v1 (`TheTinyIntelLab/opal-emeraldbay`, v1.0.0) had **no valid held-out chemical pair evaluation** in its original release:
- `manifest.json`: `combination_outcomes_included: false`, `reliability: "diagnostic_only_no_coverage_guarantee"`, `population_mean_only: true`.
- `fitted.npz`: trained on only **54 pairs** across **6 source contexts** from the **first 6 of 116 shards**.
- `calibration.json`: `calibration_groups: 4`, `calibration_rows: 18`, `formal_guarantee: false`, `radius: null`, `status: "finite_radius_unavailable"`.
- `verification.json`: `new_fits: 0`, `new_biological_scores: 0`.
The independent blind benchmark's v1-style baseline scored **231.14**.

## 2. Splits (Locked SHA-256: `2b39ce2d92f04dded7c34d7bb9c21b95769370f504bdaa3994e265a37865e6d5`)

36 DEV cell lines (6-fold Leave-6-Contexts-Out CV, stratified by organ) and 12 SEALED cell lines (confirm-only, logged in `SPENT_HOLDOUT_LEDGER.json`):
- **Track A (`unseen_context`, primary):** Train on DEV contexts, evaluate on held-out contexts across the 17 exact-matched pairs.
  - **Few-shot target-context curve:** `k in {0, 2, 5, 10}` observed pairs in the target context (5 deterministic draws per context for `k > 0`, scored on the remaining pairs in that context).
  - **Note on `k = 20, 50`:** Each EmeraldBay cell line has only **15–17 exact-matched pairs** (and at most 41 total pairs), so `k = 20` and `k = 50` exceed the exact-matched per-context ceiling and are explicitly reported as `N/A`.
- **Track B (`unseen_combination`):** Leave-one-drug-pair-family-out across all 8 matched families (`k = 0`). Sealed confirmation excludes the target family from DEV training (simultaneous unseen context + unseen combination).
- **Track C (`unseen_drug`):** Leave-one-drug-out across all 10 matched drugs (`k = 0`). Sealed confirmation excludes the target drug from DEV training (simultaneous unseen context + unseen drug).
- **Track D (`unseen_dose`):** The 9 unmatched-dose pair conditions (`k = 0`), testing explicit dose-response parameterisation (e.g., Hill curve / log-dose interpolation).

## 3. Metrics, Anchor & Headline Score

- **Anchor baseline:** `ADD` (`y_A + y_B`; on Track D, nearest-dose single sum `y_A(d_near) + y_B(d_near)` so ADD requires zero dose-model tuning).
- **Per-split metrics:**
  - `all_gene_mse` (primary: equal-condition mean MSE over 1,024 genes)
  - `mse_ratio_vs_ADD` (with 1,000-draw context block-bootstrap 95% CI)
  - `top50_de_mse` (equal-condition mean MSE over each condition's top 50 `|y_true|` genes)
  - `pearson_delta` (equal-condition mean Pearson `r` over 1,024 genes)
  - `ctx_win_rate_vs_ADD` (fraction of contexts where candidate MSE < ADD MSE)
- **Standalone Track Score (`EmeraldBay-Chem Score`):**
  `Score = 100.0 / geom_mean(ratio_k0, ratio_k2, ratio_k5, ratio_k10)` on Track A, where `ADD = 100.0` and higher is better. Never averaged with `growth` or `norman-expression`.

## 4. Footprint & Contract Caps

The replay commands supervise each evaluation in a single-threaded subprocess (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) with:
- `CAP_CPU = 600s` (wall-clock deadline per worker, including input loading)
- `CAP_RAM = 8 GiB` (sampled resident-memory watchdog with a final peak check)
- Recorded footprint: `n_params`, `raw_bytes`, `gzip_bytes`, `peak_ram_mb`, `fit_cpu_s`, `infer_ms_per_pair`, `symmetry_max_abs_diff`.
- Frozen receipts in `docs/emeraldbay/receipts/<entrant>__<split>.json` with SHA-256 hashes of data, splits, pre-registration, code, and predictions.

## 5. Promotion Gates for Opal v2 EmeraldBay

- **G1 (Primary Unseen Context, `k=0`):** On Track A SEALED_CTX (1,024 genes): `MSE_ratio_vs_ADD <= 0.900` with 95% bootstrap CI upper bound `< 1.000`, and strictly lower `all_gene_mse` than `MID`, `BLISS_EXPR`, `LOEWE_EXPR`, `SINGLES_RIDGE`, and `OPAL_V1_EMERALDBAY`.
- **G2 (Biological Signal):** On Track A SEALED_CTX (`k=0`): `top50_de_mse` ratio vs ADD `< 0.950` and strictly `< MID`, and `pearson_delta` strictly higher than `ADD`, `MID`, and `OPAL_V1_EMERALDBAY`.
- **G3 (Generalization Breadth):** `MSE_ratio_vs_ADD < 1.000` AND strictly beats `OPAL_V1_EMERALDBAY` on Track B (unseen combination), Track C (unseen drug), and Track D (unseen dose) on SEALED_CTX, AND beats `ADD` across the few-shot curve `k in {0, 2, 5, 10}`.
- **G4 (Opal Footprint & Licence Contract):** Pair-order symmetry (`max_abs_diff <= 1e-10`), `< 250,000` learned parameters, `< 2 MB` gzipped weights, `< 500 MB` peak RAM, `< 50 ms` single-thread CPU inference per pair, GPL-3.0-only code, full licence clearance.
