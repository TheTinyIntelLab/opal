# Research Record — Chemical Combinations (NCI-ALMANAC / comboFM)

- **Owner / lab:** Arjun Vijay Prakash, The Tiny Intelligence Lab (`https://thetinyintelligencelab.vercel.app/`)
- **Date (IST):** 2027-01-01
- **Benchmark & licence:** NCI-ALMANAC (`ComboDrugGrowth_Nov2017.csv`, Holbeck et al. 2017, **US Government Public Domain**), 362,754 unique `(CELLNAME, NSC1, CONC1, NSC2, CONC2)` rows, 50 FDA-approved drugs, 617 drug pairs, 60 NCI-60 cell lines, 36,632 dose matrices, on the comboFM preprocessing scale (Julkunen et al., *Nature Communications*, 2020).
- **Preregistration lock:** [`PREREGISTRATION_CHEM_V5_SURFACE.md`](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md), SHA-256 `26f3ae944687bd267661aed8a2e9669f93f940aa475be3c9e8b0dd5f7d240cc6`, locked `2027-01-01T13:33:31+0530` IST — before any sealed scoring. The [lock file](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json) records the original workspace path.
- **Governance:** All code GPL-3.0-only. No upstream data redistributed. No restricted-licence lab used. This run used only the external NCI-ALMANAC / comboFM benchmark. The frozen records and splits for the other tracks remained intact.

## 1. Verdicts

Against the locked rules, with zero threshold changes after scoring:

| Hypothesis | Model | Footprint (Balanced) | Scen B Primary | Scen B Balanced | Scen C | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| H1 | `Opal-Chem` | 12,527p, 25.3 KB gz | **8.912 ± 0.467** | **8.531 ± 0.087** | **9.612 ± 0.537** | **PROMOTE** |
| H2 | `Opal-Chem-Surface-Lite` | 33,834p, 66.8 KB gz | 8.923 ± 0.485 (FAIL `< 8.812`) | 8.214 ± 0.081 (PASS `< 8.381`) | 9.296 ± 0.548 (PASS `< 9.462`) | **REJECT** |
| H3 | `Opal-Chem-Surface` | 80,546p, 145.6 KB gz | 8.920 ± 0.483 (FAIL `< 8.712`) | 8.132 ± 0.086 (PASS `< 8.281`) | 9.235 ± 0.548 (PASS `< 9.362`) | **REJECT** |

H1 is promoted as a drop-in replacement for the reference path it was distilled from: bit-equivalent predictions (`1.71e-13`–`1.85e-13` maximum difference over 362,754 rows) at **10.2×–20.3×** faster prediction, and faster than both RandomForest (59.4 ms, 4.16 MB) and HistGradientBoosting (122.3 ms, 351 KB) at 25.3 KB gzipped. It ships as [`opal.chem.OpalChemSpline`](../../src/chem.py); the [model card](MODEL_CARD.md) carries the API and the full results.

H2 and H3 are honestly rejected under the strict all-three-splits rule, and published as a **split-dependent breakthrough**:

- On **Scenario B Balanced**, H3 drops RMSE from 8.531 to **8.132** (5 of 5 folds), raises synergy Pearson r from 0.5804 to **0.6306**, and beats HistGradientBoosting (8.677, 351 KB) by -0.545 RMSE at 2.41× smaller footprint and RandomForest (9.102, 4.16 MB) by -0.970 RMSE at 29.2× smaller footprint. H2 reaches **8.214** at 66.8 KB gzipped.
- On **Scenario C**, H3 drops RMSE from 9.612 to **9.235** (5 of 5 folds), raises synergy r from 0.3979 to **0.4725**, and beats HistGradientBoosting (9.683) by -0.448, RandomForest (9.839) by -0.604, and the previous Scenario C best `OpalV2PlusChem` v1 (9.570) by -0.335. H2 reaches **9.296** at 63.5 KB gzipped.
- On **Scenario B Primary**, both trailed the promoted model by +0.008 and +0.011 RMSE despite better synergy r (0.5317 to 0.5401). The root cause is dissected in section 4.

## 2. Literature synthesis and what it changed

We surveyed comboFM (Julkunen et al., *Nature Communications*, 2020), comboLTR (Wang et al., *Bioinformatics*, 2021), MuSyC (Wooten et al., *Nature Communications*, 2021) and comboKR (Huusari, Wang, Szedmak, Aittokallio & Rousu, *npj Drug Discovery*, 2025):

- **Continuous dose-response surface physics** (MuSyC, comboKR): treat combination response as a continuous two-dimensional surface over potency-normalized concentrations rather than raw molarity, which spans six orders of magnitude across the 50 drugs.
- **Higher-order tensor interactions** (comboFM, comboLTR): comboFM's fifth-order tensor works because it shares factors across `(drug, cell)` and `(drug A, drug B, cell)` — structure the spline model lacked after its raw `(drug, cell)` table was dropped.
- **Residual dissection** (development-only): replicate noise floor across multi-study measurements has median standard deviation `6.028`; remaining residual variance is **74.5% within-matrix** and **25.5% between-matrix**; the cytotoxic regime (expected growth below 0) has **1.5× higher RMSE** (`12.055` against `7.811` for expected growth at or above 50) with strong negative bias (`-0.892` / `-1.839`); the assay's `EXPECTEDGROWTH` differs from the piecewise formula by RMSE `5.344` because of per-replicate clipping above 100, which makes that discrepancy an informative physical feature. A HistGradientBoosting residual probe attributed the remaining non-linear gap to 62% pure nine-dimensional symmetric dose-response surface, 36% drug-by-dose plus cell-by-dose, and under 11% residual entity interaction.

## 3. Audits

1. **Leakage — PASSED.** Zero `mat_id` overlap across all five folds of both Scenario B splits; zero `pair_id` overlap across Scenario C. Every statistic (`d_c_mu, d_c_sd, dc_gmean, drug_emb, cell_emb, rbf_C, rbf_mu, rbf_inv_sd`) is fit strictly inside the fold's training indices.
2. **Cross-process bit-exactness — PASSED FOR H1, PARTIAL FOR H2 AND H3.** `PYTHONHASHSEED=0` against `999`, verified on the Linux box ([seed 0](receipts/bitexact_seed0.json), [seed 999](receipts/bitexact_seed999.json)). The locked audit asks for a full run under both seeds on every model. H1 got exactly that: across all three splits and all 15 folds its maximum fold RMSE difference was **0.0**. H2 and H3 were checked on **fold 0 only** of all three splits, where their raw `float64` prediction-vector SHA-256 hashes matched **6 of 6** identically, because the Windows machine went offline mid-run (negative 5). For those two models the mandatory audit is therefore partial, and is recorded as partial rather than reported as a full pass; their rejection rests on the sealed RMSE gates, not on this audit. Cross-platform Windows against Linux RMSE agreement was exact to three or more decimal places on every checked fold. Peak resident memory on the Linux box: **4,686.2 MB**, down from the previous stage's 5,652.7 MB.

   What that audit does not establish, stated plainly: these models contain no set or dict iteration over unordered keys, so `PYTHONHASHSEED` has nothing to perturb and the check passes for that reason rather than by chance. The variable that does move the bytes is the BLAS thread count. Fitting the same data under `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=4` gives different stage-1 weights and a different prediction SHA-256, because a threaded matrix product sums its partial results in whatever order the threads finish. Bit-exactness here is therefore conditional on a fixed thread count, not absolute, and the receipts above were taken single-threaded. The preregistered wording is kept as locked; this note records what it covers.
3. **Corruption and robustness** (Scenario B Balanced, fold 0, RMSE lower is better):

| Corruption | HistGBDT | `Spline` (promoted) | `Surface-Lite` | `Surface` |
| --- | ---: | ---: | ---: | ---: |
| Clean | 8.671 | 8.548 | 8.225 | **8.144** |
| Single-agent growth noise `σ = 2` | 8.703 | 8.633 | 8.282 | **8.205** |
| Single-agent growth noise `σ = 5` | 8.869 | 9.064 | 8.574 | **8.515** |
| Single-agent growth noise `σ = 10` | **9.530** | 10.465 | 9.577 | 9.552 |
| Concentration jitter `σ = 0.5 log10` (3.16×) | 8.786 | 8.793 | **8.765** | 8.874 |

At `σ = 5`, the promoted model degraded worse than HistGradientBoosting (9.064 against 8.869) while both rejected variants beat it. At `σ = 10` the full `Surface` cut the promoted model's blow-up by -0.91 RMSE. The honest trade-off runs the other way under extreme concentration jitter: `Opal-Chem-Surface-Lite` (8.765) is the most robust model there and the full `Surface` (8.874) the most sensitive, because of its 14-feature drug-cell dose terms.

## 4. Honest negatives and root cause

1. **Scenario B Primary regression in H2 and H3 — diagnosed.**
   - **Geometry.** Because `mat_id = pair_id * 60 + cell`, `GroupKFold(5)` puts **82.4%–82.9% of all test rows** into 12 starved cell lines per fold (under 2,000 training rows, median drug-cell training count 15 against about 200 on Balanced), and **7.4%–19.4% of test rows have a drug-cell pairing unseen in training**.
   - **Per-fold H3 against the promoted model:** fold 1 `9.021` against `9.123` (**-0.102**), fold 4 `8.037` against `8.086` (**-0.049**), fold 3 `9.507` against `9.506` (tie), fold 0 `9.096` against `8.992` (**+0.104**), fold 2 `8.940` against `8.850` (**+0.090**).
   - **Root cause.** Expanding the per-cell block from 7 to 26 features at `lam = 100` overfits the 12 starved cells; and fitting the drug-cell surface inside the block-coordinate-descent loop lets it absorb drug and cell main effects on the 48 well-covered cells, attenuating the per-drug and per-pair blocks on the starved test cells where that surface is near zero.
   - **Development-only remedy — NOT sealed-confirmed.** Keeping the cell block lean (7 features per cell, `lam_c = 250`), running two block-coordinate-descent passes over stage 1, the drug-by-drug term and the pair term first, and fitting the drug-cell surface post-residual with zero-mean cell centering improved the starved-cell inner-development split from **8.4720 to 8.3613** while Balanced (`8.3322`) and Scenario C (`8.9014`) held. This was measured on inner-development splits carved from fold-0 training indices only. **It is development-only: not pre-registered, not sealed-scored, and not a promotion claim.**
2. **Column-centered multi-view monotherapy SVD** (`M_rc, M_std, M_slp`): hurt both inner-development splits — `8.5921` against `8.5829`, and `9.1318` against `9.1095`. Dropped.
3. **Four-pass block-coordinate descent:** overfit Scenario C (`8.8689` against `8.8445`) for a negligible Scenario B gain (`-0.0011`). Dropped in favour of three passes.
4. **Unconstrained pair-by-cell ALS** (an earlier stage's negative): confirmed replaced by a factorized `pair × cell-PC × [1, expected growth]` term plus a symmetric three-way and four-way drug-drug-cell CP tensor.
5. **Interrupted replication.** The full five-fold `PYTHONHASHSEED=999` replication on the Windows machine stopped when that machine went offline mid-run. It was substituted with the full three-split, five-fold H1 check plus fold-0 raw `float64` SHA-256 bit-exactness for all three models on the Linux box. The substitution is recorded rather than smoothed over.

## 5. Deliberately left undone

- **A sealed confirmation of the lean-cell-block remedy.** It is validated on inner-development data only. Pre-registering and sealing a second pass while the Windows machine is offline would have rushed it.
- **An `emeraldbay-chem` evaluation.** The study was scoped to the external NCI-ALMANAC / comboFM benchmark.

## 6. Artefacts

Landed in this repository:

- [`tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md`](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md) and its [SHA-256 lock](../../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json), byte-identical to the locked originals.
- [`docs/chem/receipts/results_chem_v5_surface.json`](receipts/results_chem_v5_surface.json) — the sealed three-split, five-fold results, including every per-fold number and the corruption audit.
- [`docs/chem/receipts/bitexact_seed0.json`](receipts/bitexact_seed0.json) and [`docs/chem/receipts/bitexact_seed999.json`](receipts/bitexact_seed999.json) — the cross-process bit-exactness receipts.
- [`src/chem.py`](../../src/chem.py) — the promoted model, with [`tests/test_chem.py`](../../tests/test_chem.py) covering both predict paths, symmetry, determinism, validation, footprint and packaging.

Kept outside this repository, and not redistributed:

- The sealed evaluation runner `run_chem_v5_surface.py`, the bit-exactness driver `verify_bitexact_box.py`, and the development-only diagnostics `diag_residuals.py`, `dev_explore_p1.py` through `dev_explore_p5.py`, `dev_profile_fast.py` and `dev_stage3f_fix.py`.
- The preprocessed cache `nci_almanac_top50_617.npz`. NCI-ALMANAC is public domain, but this package redistributes no upstream data; callers build their own arrays.

## Replay status (2027-01-02)

The sealed three-split evaluation replays. `tools/chem/reproduce.py` reconstructs the three
pre-registered five-fold splits directly from the prepared cache and scores the promoted
`OpalChemSpline` against the sealed receipt. Run in this checkout from the public NCI-ALMANAC
archive alone, it matched all three splits by five folds by four metrics: B Primary RMSE
`8.911525` with a maximum fold delta of `5.51e-14`, B Balanced `8.531123` at `1.42e-14`, and C
`9.612414` at `8.88e-15`, with zero group leakage across the fifteen folds.

The splits are fully determined by the cache, which is why no fold manifest is needed:

- `pair_id = dA * n_drugs + dB` and `mat_id = pair_id * n_cells + cIdx`.
- B Primary: `GroupKFold(5)` on `mat_id`. C: `GroupKFold(5)` on `pair_id`. Neither takes a seed.
- B Balanced: permute `np.unique(mat_id)` with `np.random.default_rng(seed)` where `seed` is the
  first four bytes of `sha256(b"nci_scenB_balanced_5fold")` read little-endian, split the result
  into five parts with `np.array_split`, and hold out `np.isin(mat_id, part)` in each fold.

**Scope.** This replays the promoted model that `src/chem.py` ships. The receipt also records the
two rejected Surface variants, which are not shipped and not replayed here, and a corruption audit,
which is also not replayed.

**The archive reproduces byte for byte.** Reaching
`f6347c809be32daeb07bf2c094f6727d763fa6045328d8e07df1723f0650eed8` at 21,769,007 bytes needed four
things beyond correct arrays: the index columns stored as `int32`, the `drugs` and `cells` label
vectors written last, no compression, and a ZIP `create_system` field of 3.

The last of those is worth recording, because it cost the most to find. Every one of the eleven
`.npy` members hashed identically to the historical archive, in the right order, at the right total
size, and the digest still differed. ZIP entries carry a byte naming the operating system that
wrote them, and Python's `zipfile` fills it from `sys.platform`: 0 on Windows, 3 everywhere else.
The locked archive was written on Linux, so no amount of correctness in the arrays could reproduce
it from Windows. `write_archive` in [`prepare_data.py`](../../tools/chem/prepare_data.py) now pins
the field to 3, which leaves output from the original platform unchanged and makes the recorded
digest reachable from any platform. Verified here on Windows under Python 3.14.0 and NumPy 2.3.5:
`Matched the locked SHA-256.`, after which `reproduce.py` passes with its cache-digest gate on.

The environment that produced the original archive is recorded for completeness: Python 3.13.5 with
NumPy 2.5.5, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, zlib 1.3.1 and BLAS
`scipy-openblas 0.3.34.237.2`. Nothing in the rebuild now depends on matching it.
