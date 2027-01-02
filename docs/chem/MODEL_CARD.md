# Model Card — Chemical Combinations (`Opal-Chem`)

- **Model name:** `Opal-Chem` (`opal.chem.OpalChemSpline`).
- **Endpoint:** Percent growth for a two-drug dose-matrix row — `(drug A, drug B, cell line, log10 conc A, log10 conc B)` — predicted as a correction to the assay's own `EXPECTEDGROWTH` reference.
- **Benchmark:** NCI-ALMANAC / comboFM, an external benchmark scored independently of `fewshot`, `norman-expression` and `emeraldbay-chem`.
- **Code and weights licence:** `GPL-3.0-only`. The fitted weights ship separately. The upstream data and preprocessed cache stay external.
- **Verdict:** **PROMOTE**. The model met every pre-registered gate on all three splits. Two larger variants were **REJECTED** and are published below as honest negatives.

### Recorded identifiers

The names in the left column are used in this repository. Their identifiers in the right column come from hash-locked preregistrations and receipts. Match those identifiers by exact string when looking up recorded results.

| model | identifier in the sealed records |
| --- | --- |
| `Opal-Chem` | `OpalV2PlusChem-Spline-Fast` |
| `Opal-Chem-Surface-Lite` | `OpalV2PlusChem-Surface-Lite` |
| `Opal-Chem-Surface` | `OpalV2PlusChem-Surface` |

## 1. What the model does

Three fitted stages, in fit order:

1. One ridge over symmetric dose and growth spline features (61 columns), a rank-12 monotherapy SVD embedding with eight FiLM-style bilinear blocks, and seven features per drug and per cell line. The intercept is unpenalized; everything else takes `lam_stage1 = 100`.
2. A rank-8 shrunk eigen-decomposition of the symmetric drug-by-drug residual matrix (`lam_dd = 50`).
3. A 16-feature ridge spline per **observed** drug pair (`tau_pair = 2`), keyed on the canonical `(min, max)` drug order. Rows whose pair was never trained on fall back to stages 1 and 2.

Every feature is a symmetric function of the pair, so swapping the two drugs — together with their single-agent growths and concentrations — leaves predictions unchanged. The sealed runs measured a maximum symmetry residual of `2.8e-14`.

`predict` has two paths. The default **fast path** pre-folds every linear and bilinear block into `50 × 60` and `50 × 50` lookup tables at fit time, replaces dense per-drug and per-cell block materialization with direct indexed accumulation, and replaces the Python dict pair lookup with an `int32` table, so it allocates no block matrices while predicting. The **reference path** (`reference=True`) rebuilds the stage-1 design matrix exactly as the research runner did. Over all 362,754 rows the two agreed to `1.71e-13`–`1.85e-13`.

## 2. Sealed five-fold results

Three pre-registered splits, all scored once after the preregistration was locked. RMSE is in percent growth units; lower is better.

| Split & model | RMSE | Pearson r | Spearman ρ | Synergy r | Params / gzip | Predict, 72.5k rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Scenario B Primary** (`GroupKFold(5)` on `mat_id`) | | | | | | |
| `nci_expectedgrowth` (null) | 10.584 ± 0.480 | 0.9752 | 0.9470 | 0.0000 | 0p / 0 B | — |
| `RandomForest` | 9.221 ± 0.455 | 0.9807 | 0.9531 | 0.4895 | ~4.2 MB | 200.5 ms |
| `HistGradientBoosting` | 8.932 ± 0.481 | 0.9819 | 0.9557 | 0.5263 | ~351 KB | 1.13 s |
| **`Opal-Chem`** | **8.912 ± 0.467** | **0.9821** | **0.9560** | 0.5317 | 12,527p / 25.4 KB | **53.2 ms** Win / **39.5 ms** Linux |
| **Scenario B Balanced** (SHA-256 shuffled unseen matrix) | | | | | | |
| `RandomForest` | 9.102 ± 0.095 | 0.9814 | 0.9548 | 0.5101 | 4.16 MB | 59.4 ms |
| `HistGradientBoosting` | 8.677 ± 0.070 | 0.9831 | 0.9572 | 0.5677 | 351.0 KB | 122.3 ms |
| **`Opal-Chem`** | **8.531 ± 0.087** | 0.9837 | 0.9592 | 0.5804 | 12,527p / 25.3 KB | **50.1 ms** Win / **39.9 ms** Linux |
| **Scenario C** (unseen drug pair, `GroupKFold(5)` on `pair_id`) | | | | | | |
| `nci_expectedgrowth` (null) | 10.583 ± 0.501 | 0.9756 | 0.9470 | 0.0000 | 0p / 0 B | — |
| `RandomForest` | 9.839 ± 0.540 | 0.9783 | — | 0.3484 | ~4.2 MB | — |
| `HistGradientBoosting` | 9.683 ± 0.465 | 0.9790 | — | 0.3827 | ~351 KB | — |
| `OpalV2PlusChem` v1 (previous best) | 9.570 | 0.9795 | 0.9533 | 0.4122 | 12,907p / 25.5 KB | — |
| **`Opal-Chem`** | **9.612 ± 0.537** | 0.9793 | 0.9532 | 0.3979 | 10,559p / 21.8 KB | **39.2 ms** Win / **30.5 ms** Linux |

The fast path left accuracy untouched: it reproduces the reference path to `1.71e-13`–`1.85e-13`, so every RMSE above is the reference model's as well. What changed is speed. Against the reference path's `570.9 / 543.4 / 536.0 ms` on Windows it predicts 72,500 rows in `50.1 / 53.2 / 39.2 ms` (**10.2×–13.7×**), and against `591.6 / 639.3 / 620.5 ms` on Linux in `39.9 / 39.5 / 30.5 ms` (**14.8×–20.3×**). That is faster than RandomForest (59.4 ms, 4.16 MB) and HistGradientBoosting (122.3 ms, 351 KB), at 25.3–25.4 KB gzipped — 21.8 KB on Scenario C, where fewer training pairs mean fewer per-pair splines (10,559 parameters).

Exact per-fold numbers are in the [sealed receipt](receipts/results_chem_v5_surface.json).

## 3. Honest negatives — two rejected variants

`Opal-Chem-Surface-Lite` and `Opal-Chem-Surface` are **REJECTS** under the pre-registered all-three-splits gate. Neither is shipped in this package, and neither is a promoted model. They are published because they are a real, split-dependent result.

| Split | `Opal-Chem` (promoted) | `Opal-Chem-Surface-Lite` (REJECT) | `Opal-Chem-Surface` (REJECT) | HistGBDT | RandomForest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scenario B Primary | **8.912 ± 0.467** | 8.923 ± 0.485 — **FAIL** | 8.920 ± 0.483 — **FAIL** | 8.932 | 9.221 |
| Scenario B Balanced | 8.531 ± 0.087 | **8.214 ± 0.081** — PASS | **8.132 ± 0.086** — PASS | 8.677 | 9.102 |
| Scenario C | 9.612 ± 0.537 | **9.296 ± 0.548** — PASS | **9.235 ± 0.548** — PASS | 9.683 | 9.839 |
| Synergy r, Balanced | 0.5804 | 0.6208 | 0.6306 | 0.5677 | 0.5101 |
| Gzip, Balanced | 25.3 KB | 66.8 KB | 145.6 KB | 351.0 KB | 4.16 MB |

The gzip figures in this card and in the tables above measure the float16 benchmark representation. The shipped inference checkpoint keeps float64 and is 111,956 bytes on disk, as the [chemical manifest](../../release-assets/chem/manifest.json) records.

The Balanced and Scenario C gains are large and hold on 5 of 5 folds. The gate still fails: it required all three splits, and **Scenario B Primary failed**. No threshold was moved after seeing the scores. The locked thresholds were `< 8.812` (Lite) and `< 8.712` (`Opal-Chem-Surface`) on Primary; both landed near 8.92. `Opal-Chem-Surface-Lite` also missed its `< 150 ms` Windows predict-time gate at 226.5 ms.

**Why Primary behaves differently, in plain words.** `mat_id = pair_id * 60 + cell`, so `GroupKFold(5)` on it starves 12 cell lines per fold: 82.4%–82.9% of test rows land in cells with under 2,000 training rows, 7.4%–19.4% of test rows have a drug-cell pairing that never appears in training, and the median drug-cell training count is 15 against about 200 on Balanced. Two things then go wrong. The extra per-cell surface capacity (26 features per cell instead of 7, at `lam = 100`) overfits those starved cells. And fitting the drug-cell surface *inside* the block-coordinate-descent loop lets it absorb drug and cell main effects on the 48 well-covered cells, which attenuates the per-drug and per-pair blocks exactly where the starved test cells need them. Per fold, `Surface` beat the promoted model on folds 1 and 4 and lost on folds 0 and 2.

**A dev-only remedy, not a result.** Keeping the cell block lean (7 features per cell, `lam_c = 250`), running two block-coordinate-descent passes over stage 1, the drug-by-drug term and the pair term *first*, and fitting the drug-cell surface post-residual with zero-mean cell centering moved the inner-development Primary mimic from `8.4720` to `8.3613` while Balanced (`8.3322`) and Scenario C (`8.9014`) held. **This is dev-only and has not been sealed-confirmed.** It was measured on inner-development splits carved from fold-0 training indices, is not pre-registered, and is not a promotion claim.

**Other recorded negatives.**

- Column-centered multi-view monotherapy SVD (`M_rc, M_std, M_slp`) hurt both inner-development splits: `8.5921` against `8.5829`, and `9.1318` against `9.1095`. Dropped.
- Four-pass block-coordinate descent overfit Scenario C (`8.8689` against `8.8445`) for a negligible Scenario B gain. Dropped in favour of three passes.
- Under extreme concentration jitter (`σ = 0.5 log10`, a 3.16× shift), `Opal-Chem-Surface-Lite` is the most robust model at 8.765, while the full `Surface` degrades to 8.874 — the promoted model sits at 8.793 and HistGBDT at 8.786. Under single-agent growth noise at `σ = 10`, HistGBDT (9.530) beats the promoted model (10.465).

## 4. Audits and reproducibility

- **Leakage.** Programmatic assertions verified zero `mat_id` overlap across the five folds of both Scenario B splits and zero `pair_id` overlap across Scenario C. Every fitted statistic is estimated strictly inside the training indices of its fold.
- **Bit-exactness, and where it is partial.** The promoted model showed a **0.0** maximum fold RMSE difference across all three splits and all 15 folds between `PYTHONHASHSEED=0` and `PYTHONHASHSEED=999` — the full audit the preregistration asks for. The two rejected models were checked on **fold 0 only** of all three splits and gave **6 of 6 identical** raw `float64` prediction-vector SHA-256 hashes, so for them the mandatory audit is **partial rather than a full pass**. Their rejection rests on the sealed RMSE gates, not on this audit. Receipts: [seed 0](receipts/bitexact_seed0.json), [seed 999](receipts/bitexact_seed999.json).
- **Bit-exactness is conditional on the BLAS thread count.** `PYTHONHASHSEED` does not reach these models: there is no unordered-container iteration for it to perturb. The thread count does. The same fit under `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=4` produces different weights and a different prediction hash, because threaded matrix products accumulate in completion order. Set `OMP_NUM_THREADS=1` (with `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to match) to reproduce the recorded bytes.
- **Caveat, stated plainly.** The Windows machine went offline mid-run, so the cross-process bit-exactness check finished on the Linux box rather than on both. The Windows and Linux RMSE figures that were collected agreed to three or more decimal places on every checked fold.
- **Resources.** Peak resident memory on the Linux box was 4,686.2 MB. The fit materializes the stage-1 design matrix, so it is memory-hungry by construction; `predict` is chunked and is not.

## 5. Data licence and provenance

NCI-ALMANAC (`ComboDrugGrowth_Nov2017.csv`, Holbeck et al. 2017) is **US Government Public Domain**. The evaluation follows the comboFM preprocessing scale (Julkunen et al., *Nature Communications*, 2020): 362,754 unique `(CELLNAME, NSC1, CONC1, NSC2, CONC2)` rows, 50 FDA-approved drugs, 617 drug pairs, 60 NCI-60 cell lines, 36,632 dose matrices.

**No upstream data is redistributed.** The preprocessed cache (`nci_almanac_top50_617.npz`) stays outside the repository; callers supply their own arrays. Nothing from a restricted-licence lab (`ABBVIE25`, `KLINGBEIL24`, `SCHEMATIC25`, `DU17`, `HAN17`, `PARPI25`, `RAS+`, `ChemoGenix`) is used here, directly or through fitted weights.

## 6. Package API

```python
from opal.chem import OpalChemSpline

model = OpalChemSpline(n_drugs=50, n_cells=60).fit(
    pairs, cells, singles, doses, expected, outcomes
)
predictions = model.predict(pairs, cells, singles, doses, expected)
```

`pairs` is an integer array of shape `(n_rows, 2)` holding zero-based drug indices in either order. `cells` is the zero-based cell-line index per row. `singles` and `doses` hold the two single-agent percent growths and the two base-10 log molar concentrations, in the same column order as `pairs`. `expected` is the assay's expected growth for the row and `outcomes` the measured combination percent growth. Swapping the drug columns of `pairs`, `singles` and `doses` together leaves predictions unchanged.

Pass `reference=True` to `predict` to take the reference path instead of the fast one; the two agree to better than `1e-12`. `chunk` sets the row block size and does not change results. `footprint()` reports the parameter count and the compressed size of the recorded export, and `state_dict()` returns the stored arrays — `pair_lut` among them, which indexes the fit rather than parametrizing the model and is excluded from `n_params`.

## 7. Limitations

- **Observed pairs only for stage 3.** A drug pair absent from training gets no per-pair spline. That is by design and is what Scenario C measures; accuracy there is meaningfully worse (9.612 against 8.531).
- **Cytotoxic regime.** Residual analysis found 1.5× higher RMSE where expected growth is negative (`12.055` against `7.811` for expected growth at or above 50) with a strong negative bias.
- **Noise floor.** Replicate measurement noise across multi-study rows has a median standard deviation of `6.028`, so RMSE near 8–9 is within a few units of the achievable floor.
- **Scale.** Inputs must be on the original NCI-ALMANAC percent-growth and `log10` molar concentration scales; the feature scaling constants assume them.
- **Evaluation scope.** The [released checkpoint](../../release-assets/chem/manifest.json) uses the whole benchmark for inference. Replaying the sealed scores requires the external cache and a separate fit per fold. See the [checkpoint loading instructions](../usage.md#chemical-combinations).

## 8. Records

The [preregistration](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md) and its [SHA-256 lock](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json) were locked at `2027-01-01T13:33:31+0530` IST, before any sealed scoring. The [research record](RESEARCH_RECORD.md) carries the full frontier report, and the [sealed receipt](receipts/results_chem_v5_surface.json) and the two bit-exactness receipts hold the recorded numbers.
