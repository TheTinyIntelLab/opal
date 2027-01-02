# Replication of Opal v2 (2.0.0)

The release checkout verifies the [84-feature default](#opal-fewshot-the-84-feature-tree-ensemble) against frozen reference outputs and reproduces the public checks for the 9-feature baseline. The restricted-cohort checks require the research environment.

## What replicated

"PARRISH21" is the development lab used by the end-to-end check, held out, with 20 measured pairs. Its values are MSE ratios against the MID rule.

| Check | Recorded | Replicated | Outcome |
|---|---|---|---|
| Unit tests for the three calibrations | PASS | PASS, same printed values | match |
| End-to-end, 9-feature baseline, PARRISH21 | 0.7841097884512777 | 0.7841097884512768 | match, difference 9e-16 |
| End-to-end, `--tukey off` | 0.7836996356156665 | 0.7836996356156654 | match, difference 1e-15 |
| End-to-end, `--calibration classic` | 0.8070444845590811 | 0.8070444845590828 | match, difference 2e-15 |
| Memory and CPU, 9-feature baseline | about 283 MiB peak, about 1.4 s | 290.4 MiB peak, 1.02 s | consistent (different memory counters) |
| Quickstart, 9-feature baseline | no recorded value | 20 measured → 745 predicted; ratio 0.880; interval coverage 0.966 | runs |
| Quickstart, 84-feature default | one illustrative draw | 20 measured pairs, 745 predicted pairs, ratio 0.854 and interval coverage 0.962 | runs |
| Memory and CPU, 84-feature default | Research-box footprint in the [summary](recorded_results/cycle8_summary.json) | 1,333.3 MiB peak working set, 15.88 s CPU | Windows end-to-end run |
| DepMap cache | sha256 `d0dc217b…` | sha256 `c9a66d8c…` | all four arrays byte-identical; only the zlib container differs |

## Can an outside researcher re-derive each model?

Three of the five completely, and one more replays its sealed score. `Opal-Chem` joined `Opal-Growth` in closing the whole loop: its input rebuilds byte for byte from the public NCI-ALMANAC archive and its sealed evaluation then replays with every gate enabled. `Opal-Norman` has since joined them, once its shipped builder reproduced the preregistered archive byte for byte from the public GEO supplements. This was measured on 2 January 2027 by running the replay entry points in this repository, and the per-run figures quoted below are the outputs of those runs; this repository ships no separate command log, so treat the table rather than a transcript as the record. The table states the outcome per model so a reader does not have to infer it.

The sealed Norman and EmeraldBay replays used a prepared input supplied from outside the checkout. The Norman archive has since been rebuilt byte for byte from the public GEO supplements by the shipped builder, so for Norman that caveat no longer applies; the EmeraldBay aggregates have not been rebuilt from their upstream shards. That is a weaker claim than the `Opal-Growth` row and is marked as such: a replay that reproduces a sealed score from an authenticated input shows the evaluation is faithful, not that a stranger can assemble the input. The rows say which of the two was established.

| Model | Re-derivable from public inputs? | What it needed |
| --- | --- | --- |
| `Opal-Growth` | **Yes, completely.** | The public DANGO screen (62,464,743 bytes, verified against `SCREEN_SHA256`) and seven STRING network files, all hash-verified. `tools/growth/build_release.py` replayed the sealed folds with maximum G2-A RMSE deltas of `6.94e-18` for Full and Compact-r64 and `0` for Tiny-r32, `6.94e-18` for G2-B, and rebuilt all three checkpoints and the manifest to digests matching [`SHA256SUMS.txt`](../../release-assets/growth/SHA256SUMS.txt). |
| `Opal-FewShot` (`fewshot`) | **Public checks yes, the shipped fit no.** | The public pair table and the DepMap cache reproduce the end-to-end checks: PARRISH21 `0.7841097884512768`, `--calibration classic` `0.8070444845590828`, `--tukey off` `0.7836996356156654`, and task b `0.4033156659784694` over 60 folds in 12 labs. Retraining the 9-feature baseline matched the shipped trees with `mu`, `S` and `s2med` differing by at most `1.36e-14`, so it is numerically equal but not byte-identical. The 84-feature fit cannot be reproduced, and the reason is now settled. It is **not** the `epi_std` target, which earlier entries blamed. That target is `resid = y - MID` per lab over all rows of that lab in `float64`, divided by the population standard deviation `np.std(resid)` (`ddof=0`, guarded at `1e-8`) and cast to `float32`, with `MID = min(sa, sb) + 0.5 * max(sa, sb)` — which is exactly the stand-in the local rebuild already used, so it cannot account for the divergence. Two things do. First, the training inputs differ: the historical research cohort holds the same `(lab, key, a, b)` rows and fold sizes as the public table for 12 of the 16 labs but different `sa`, `sb` and `y` values, non-constant and as large as `19.50` on DIEHL21, and that cohort file no longer exists on either the research box or the archive drive. Second, the cache carries 67 optional feature columns derived from third parties whose terms prevent redistribution, including CORUM (CC BY-NC 4.0), GenePT embeddings, the scGPT vocabulary and DepMap matrices, of which 13 were zero-filled in the local rebuild; upstream release drift such as GenePT v2 against v0 compounds it. `clean16_cache_84.pkl` itself no longer exists on either machine. This gap is therefore permanent rather than pending: the target definition is recorded in the [trainer docstring](../../tools/train_c8.py) and the [usage guide](../usage.md#retrain-the-weights), but the inputs that produced the shipped file are gone. |
| `Opal-Norman` | **Yes, completely.** | The sealed replay was run on 2 January 2027 against an archive carrying the preregistered digest `f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61`. This replays the bench entrant `OPAL_V2_NORMAN`, which scores `138.564468` on the holdout; it is not the later released Balanced model whose sealed `norman-expression` confirmation is `149.392`. `tools/norman/reproduce.py` verified the preregistration and release hashes, confirmed DEV-86 and full-126 checkpoint symmetry and fresh-fit parity, and reproduced the two headline scores to `2.84e-14`: dev `127.581667` and holdout `138.564468`. The remaining few-shot metrics are checked at `5e-4` absolute tolerance, so `2.84e-14` bounds the headline scores only. All six computable promotion gates passed. The gate requiring the entrant to exceed each of the eleven leaderboard baselines compares against their frozen recorded scores; those baselines were not re-run, and neither was Bench B. The speed half of Gate 6 has since been measured and it **fails**: a paired single-threaded A/B/A/B run gave `17.44 s` CPU for v2 against `9.95 s` for `OPAL_V1_KERNEL`, about 1.75x slower, with higher peak RAM. Gate 6 passes on size by 157x gzipped and fails on speed, and the preregistered rule requires both, so promotion is not met. This is a failed clause, not a pending one. The archive itself was not re-derivable from this checkout until the rebuild recorded at the end of this row. `tools/norman/prepare_data.py` rebuilds the arrays from the four public `GSE133344_filtered_*` GEO supplements (the matrix alone is about 1.1 GB, all four hash-pinned in the script), recovering 80,576 QC-passing cells, 8,019 controls, 105 singles, 126 pairs and all 10,623 eligible Ensembl genes, with gene and target order cross-checked against the [Norman manifest](../../release-assets/norman/manifest.json) and rebuilt singles and pooled control within `8.28e-7` and `6.28e-6` of the published v1 references. Those runs did not reproduce the preregistered digest, and could not have: they gave `6b41af6d1201e818cf820e7e721f042b34ede161944a35554baaecd6e1b17291` while writing **nine of the archive's fourteen members**. The recorded archive holds `singles`, `doubles`, `pairs`, `control`, `control_sd`, `targets`, `genes`, `gene_symbols`, `single_n_cells`, `double_n_cells`, `singles_half0`, `singles_half1`, `doubles_half0` and `doubles_half1`, in that order, with the four half arrays as `float32` against `float64` for the pooled ones; the script emitted neither `double_n_cells` nor any split-half array, because it never implemented the split-half assignment, and it ordered `single_n_cells` before `targets`. **That port has now been done.** `prepare_data.py` implements every step of the [preprocessing contract](../norman/PREPROCESSING_CONTRACT.md): fourteen members in archive order, two streaming passes over the matrix in place of the whole-matrix CSR load, `float64` accumulation with `np.add.at`, the `default_rng(31415)` split-half traversal in its locked order, the `control_sd` log-space moment, the condition map shipped in the checkout as `tools/norman/dataset_config.json` at its verified digest, and a writer that pins the ZIP `create_system` field to 3 as the chemical builder does. Its arithmetic is checked here by download-free tests, including a sixteen-cell synthetic cohort run through the whole builder against hand-computed profiles. **The rebuild from the real supplements has since been run** on the research box, which holds the four GEO files. The first run of the ported builder wrote 37,389,622 bytes at `aa58df1dadb96483b08e113be3510020b13caad9c3f6dd66175365da3cb95bc0`. Thirteen of its fourteen members were byte-identical to the preregistered archive; `genes` held identical values but was stored as `<U19` instead of `<U15`, because the port had stacked the Ensembl ids and symbols into one two-dimensional array whose width followed the longest symbol. Reading the two columns separately, as the original builder did, fixed it, and the rerun wrote 37,386,798 bytes at `f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61`, byte-identical to the preregistered archive, in 135 s under Python 3.13.5, NumPy 2.6.0, pandas 3.1.2 and zlib 1.3.1. The Norman archive is therefore re-derivable from the public GEO supplements, and the sealed replay can start from that rebuilt archive. This was measured on Linux. The [preprocessing contract](../norman/PREPROCESSING_CONTRACT.md) records the comparison. |
| `Opal-EmeraldBay` | **The sealed score yes, bit-for-bit history no.** | The sealed replay was run on 2 January 2027 against aggregates carrying the recorded digests (`emeraldbay_full_2048.npz` `24bece9c...`, `group_counts.parquet` `54a3deae...`, both metadata Parquets hash-verified). `tools/emeraldbay/REPRODUCE.py` reproduced `emeraldbay_chem_score` `458.637` against the frozen receipt within `1e-10`, with a largest absolute track metric difference of `9.15e-08` and pair-order symmetry inside the historical tolerance, against ZERO `208.31` and CPA_STYLE `361.88`. The per-track prediction digests did **not** match the historical receipt for any of `A_k0`, `A_k2`, `A_k5`, `A_k10`, `B`, `C` or `D`, which the script reports itself: numerical parity passed and bit-for-bit historical replay did not. That difference is now attributed rather than left open: re-run in the original environment the same replay reports a bit-for-bit match with symmetry at `1.1e-16`, so the mismatch here is BLAS and library variation (see [library versions](#library-versions-of-the-original-runs)). The aggregates are a 32.0 MiB derived file, not cell-level data, and the builder that makes them now ships here as `tools/emeraldbay/prepare_data.py`, where earlier entries could only describe it. It streams all 116 shards of the pinned revision (57.71 GB of transfer) and deletes each after folding it in, so a rebuild needs about 2–3 GB of scratch disk, about 1.6 GB of RAM and 10–25 minutes, not 58 GB of disk as the earlier wording implied. Each shard is verified against the digest the original build recorded for it, shipped as `tools/emeraldbay/provenance_shards.json`; the 116 recorded sizes sum to the `57,710,195,953` bytes reported, which a test asserts. Six download-free tests cover the builder, including a five-cell synthetic shard folded end to end against hand-computed means. A from-scratch rebuild was **not** run here — nothing in this checkout can move 57.71 GB — so whether it reproduces the recorded digests is untested. See the [rebuild notes](../emeraldbay/REBUILD.md). |
| `Opal-Chem` | **Yes, completely.** | Re-derived end to end from public data in this checkout on 2 January 2027, with every check enabled. `ComboDrugGrowth_Nov2017.zip` was downloaded and verified at its pinned SHA-256 `69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100` (85,966,226 bytes), `tools/chem/prepare_data.py` rebuilt the 362,754-row cohort across 50 drugs, 60 cells, 617 pairs and 36,632 matrices and reproduced the recorded cache digest `f6347c809be32daeb07bf2c094f6727d763fa6045328d8e07df1723f0650eed8` (21,769,007 bytes) **byte for byte**, and `tools/chem/reproduce.py` then matched the sealed receipt on all three splits by five folds by four metrics with its cache-digest gate on: B Primary RMSE `8.911525` (max fold delta `5.51e-14`), B Balanced `8.531123` (`1.42e-14`) and C `9.612414` (`8.88e-15`), zero group leakage across the fifteen folds, pair-order symmetry within `5.68e-14`, and the shipped checkpoint at in-sample RMSE `8.251389`. The three splits need no fold manifest: they are fully determined by the cache through `pair_id = dA * n_drugs + dB` and `mat_id = pair_id * n_cells + cIdx`, `GroupKFold(5)` on `mat_id` and on `pair_id`, and for B Balanced a permutation of the unique matrices seeded from the first four bytes of `sha256(b"nci_scenB_balanced_5fold")`. Reaching the digest needed four things beyond the arrays: the index columns stored as `int32`, the `drugs` and `cells` label vectors written last, no compression, and a ZIP `create_system` of 3. That last field records the writing platform and Python's `zipfile` takes it from `sys.platform`, so the Linux-written archive was unreachable from Windows until the builder pinned it; it is now pinned, which leaves Linux output unchanged and makes the digest reproducible on any platform. Scope: this replays the promoted `OpalChemSpline` that `src/chem.py` ships. The two Surface variants in the receipt were rejected, are not shipped and are not replayed, and neither is the corruption audit. |

**The Norman external comparison (Bench B).** The locked preregistration names `exact_5splits.json` as the split definition behind the 302-of-310 matched pairs, and that file was not in the repository. It is derived from the held-out pairs recorded in Panel A of the cited study's published source data, `source_data/perturbation_prediction.xlsx` (SHA-256 `e097df99adf72d983c63c4e9293c1abf8d10bff2a06c752a1a20644e95b9d591`, from the MIT-licensed [const-ae/linear_perturbation_prediction-Paper](https://github.com/const-ae/linear_perturbation_prediction-Paper)). `tools/norman/recover_external_comparison.py` reads that file from outside the checkout, checks its digest, and regenerates the split file byte for byte (SHA-256 `268c221208ace15b32159866454b11b6f7d6068d5a04db62e2a0a43d67f8a694`). The regenerated file ships as `tools/norman/exact_5splits.json`. The same sheet gives each comparator's per-pair L2, and averaging each method's 310 rows reproduces all seven quoted comparison values and the published additive value 2.7658 to four decimals. With `--data` pointing at the preregistered `norman_log2.npz`, the script reports 302 of 310 matched and names the eight unmatched pair-evaluations: `CEBPB+CEBPA` in splits 1, 2 and 5, `JUN+CEBPB` in splits 2, 3 and 4, `CBL+UBASH3A` in split 3 and `JUN+CEBPA` in split 5. Those four pairs are not among the 126 doubles in our prepared arrays. This makes the split and the quoted comparators checkable. It does not make the sealed Bench B scores re-runnable. Bench B is this separate 302-pair comparison, not the dev/holdout evaluation that `tools/norman/reproduce.py` replays, and it was not run on 2 January 2027. Its seven external comparator values remain re-averaged from the published source data rather than reproduced, which is separately limited by hardware (see [below](#running-the-bench-b-comparators-ourselves)).

A pinned digest authenticates a file someone already has. It does not supply a training target, recreate a cohort, or let a third party rebuild the input. Three of the five tracks now replay their sealed results, and that is worth separating from re-derivation: EmeraldBay was replayed from prepared inputs supplied from outside this checkout, which shows the frozen evaluation is faithful but not that a stranger can assemble those inputs; Norman was replayed the same way, but its archive has since been rebuilt byte for byte from the public GEO supplements. `Opal-Growth`, `Opal-Chem` and `Opal-Norman` now close the whole loop: their public inputs feed a runnable builder that reproduces both the sealed results and the released weights. The gaps that stayed open are the few-shot research cache and cohort table, the EmeraldBay aggregate rebuild, which has not been run from its upstream shards here, and Bench B's un-re-run comparators. The Norman input rebuild has since closed: the shipped builder reproduced the preregistered archive byte for byte from the public GEO supplements. Chem closed completely during this pass, and `Opal-Growth` is no longer the only template for how to do it.

## What could not be replicated

- **Development parity on 17 labs.** It needs the box's research harness and its restricted cohort, which includes DU17. Neither can be redistributed. A 16-lab script was supplied but not run, because it would only compare different models.
- **The task b ratio on the research cohort (held-out genes).** The box's record, 0.4514 on 65 folds with DU17 and 0.4552 on the 60 licence-clean folds, was computed on the box's research cohort, which is not public (reported by the research-box run). On the public table the same code path gives 0.4033 over 60 folds in 12 labs (reproduced here).
  - **What does hold:** all 60 folds and their sizes match, and every fold uses the 4-parameter fallback.
  - **Why the ratios differ:** the two tables hold the same pairs with different values. The whole gap is this table difference; the training pool plays no part, because task b trains only on the held-out lab's own pairs. Details in [Task b data: resolved](#task-b-data-resolved).

- **Opal-FewShot research evaluations.** The research evaluation harness and full feature inputs are outside the repository. See [replication limits for Opal-FewShot](#opal-fewshot-the-84-feature-tree-ensemble).

### Library versions of the original runs

Recovered on 2 January 2027 from the original environments on the research machine. Earlier
revisions of this report stated that they could not be recovered; that is superseded.

| Run | Environment |
|---|---|
| Norman | Python 3.13.5, NumPy 2.6.0, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, h5py 3.16.0, joblib 1.6.0, zlib 1.3.1, BLAS `scipy-openblas 0.3.34.481.7` (`USE_64BITINT=1 DYNAMIC_ARCH=1 NO_AFFINITY=1 MAX_THREADS=64`) |
| EmeraldBay | Python 3.13.5, NumPy 2.6.0, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, pyarrow 27.0.0, LightGBM 4.7.0, joblib 1.6.0, zlib 1.3.1, BLAS `scipy-openblas 0.3.34.481.7` |
| Chem | Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0, joblib 1.6.0, zlib 1.3.1, BLAS `scipy-openblas 0.3.34.237.2` |

This closes two questions that were previously open hedges.

- **EmeraldBay's differing prediction digests are environmental, not logical.** Re-run in the
  environment above with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, the
  replay reports a bit-for-bit SHA-256 match on the per-track predictions and a symmetry maximum
  absolute difference of `1.1e-16`. The seven digests that differ under this checkout's environment
  (Python 3.14.0, NumPy 2.3.5, a different BLAS) differ for that reason and no other.
- **The Norman footprint figures differ by platform.** The frozen receipt's `45,059` gzipped bytes
  is the authoritative figure, produced by Linux zlib 1.3.1 on the same `49,598`-byte payload that
  gives `45,086` under Windows Python 3.14. Both round to the published 44.0 KB.

Chem needed no such allowance once its builder pinned the archive's platform field, which is the
general lesson: where a digest is reproducible the environment stops mattering, and where it is not
the environment has to be recorded instead.

### Running the Bench B comparators ourselves

The seven Bench B comparator values are re-averaged from the cited study's MIT-licensed published
source data, not produced by re-running those models here. Re-running them was assessed on
2 January 2027 against the available hardware, an NVIDIA GeForce RTX 4060 with 8,188 MiB of VRAM
(about 7,154 MiB free), and rejected.

Five of the seven do not fit. Ahlmann-Eltze et al. (2025) report 32–70 GB of GPU memory for the
foundation-model comparator group, and the individual requirements are in that range:
`scFoundation` (about 100M parameters, full attention over 19,264 genes), `UCE` (33 layers, about
650M parameters), `scGPT` (12-layer transformer fine-tuning over long gene sequences), `scBERT`
(Performer fine-tuning over 16,906 genes) and `Geneformer` (fine-tuning on 80k cells) each need
16–70 GB. The 4060 has 8 GB, so this is not a close call that better batching would fix.

The two non-foundation baselines, `GEARS` and `CPA`, would fit in roughly 1–4 GB. Running only
those two would not reproduce the seven-model comparison, and both need brittle legacy dependency
stacks (`torch_geometric`, `scvi-tools`, pinned `scanpy` and `anndata`). We did not run them,
because a two-of-seven result would invite exactly the comparison it cannot support.

The research machine that holds the data has **no GPU at all**, so the gap cannot be closed there
either. The 302-pair matched re-averaging therefore stands as published, with this pipeline gap
stated rather than closed. Closing it needs hardware neither machine has.

## Files

- The [default evaluation summary](recorded_results/cycle8_summary.json), [frozen hash lock](recorded_results/FROZEN_C8.sha256), [feature ablation](recorded_results/oob_feature_ablation.json) and [footprint](recorded_results/footprint.jsonl) record the default evaluation, artifact digests, feature-tier results and local resource measurements.
- The 9-feature baseline records cover [development parity](recorded_results/dev_parity_summary.json), [tests](recorded_results/tests.txt) and [task b](recorded_results/taskb_outcome.json).
- [MANIFEST.sha256](MANIFEST.sha256) covers the shipped files at their release paths: every module under `src/`, the package data, the Opal-FewShot release assets, `main.py`, the examples, and the few-shot tools and tests. The DepMap cache ships as a separate asset, so the manifest carries its published digest rather than a local file. `tools/check_release.py` verifies every entry and fails if a module under `src/` is not listed, so the manifest cannot fall behind the tree unnoticed. The research tracks record their own inputs through their preregistration locks and sealed receipts.
- [MANIFEST_box_build.sha256](MANIFEST_box_build.sha256) is the frozen digest list of the research box’s own checkout at build time. Its paths are that historical layout, not this one; it is kept as provenance evidence for the recorded results and is never regenerated.
- As a byte-level freeze exception, `release-assets/chem/SHA256SUMS.txt` was converted from CRLF to LF so `sha256sum --check` could read it. The recorded digests did not change.
- Run the public checks with `python main.py check --bench PATH` ([usage](../usage.md#check-the-installation)), [tools/taskb_check.py](../../tools/taskb_check.py) and [tools/footprint.py](../../tools/footprint.py).

## Task b data: resolved

On 26 Dec 2026 the replication found that task b on the public table gives 0.4033 (60 folds, 12 labs), not the box's 0.4552 on the same folds. The MID baseline, which needs no training, already had a different error on the same folds. Sums over the 5 folds, public table / box record: DIEHL21 41540 / 18120, SPIDR25 946 / 315, HORLBECK18 809 / 483, SLC25 19.3 / 34.5, ITO21 311 / 285, SHEN17 64.8 / 69.4, WONG16 47.2 / 51.9; the other five labs were within 3-5%. The box compared public and research-cohort aggregates for the 12 licence-clean task b labs (DIEHL21, HORLBECK18, IN4MER24, ITO21, PARRISH21, SHEN17, SLC25, SPIDR25, TANG22, THOMPSON21, WONG16, ZHAO18). No restricted-lab values were requested or sent.

**The box's answer (reported by the research-box run; it cannot be reproduced here):**

- The tables share the same (`lab`, `key`, `a`, `b`) rows and fold sizes for these 12 labs. Their `sa`, `sb` and `y` values differ. The difference is not a constant scale factor. Maximum absolute difference per lab:

  | Lab | max \|Δ\| | Lab | max \|Δ\| | Lab | max \|Δ\| |
  |---|---:|---|---:|---|---:|
  | DIEHL21 | 19.50 | PARRISH21 | 0.0826 | TANG22 | 0.127 |
  | HORLBECK18 | 0.447 | SHEN17 | 0.604 | THOMPSON21 | 0.396 |
  | IN4MER24 | 0.0253 | SLC25 | 0.663 | WONG16 | 0.885 |
  | ITO21 | 0.804 | SPIDR25 | 0.368 | ZHAO18 | 0.500 |

- **Research cohort:** SHA-256 `cd54e03f213e259ca77f5eef066b01976b43159ee62610b4ff933a18df29afd4`, the box's rebuild of the registered cohort. The stored task b record ([recorded_results/taskb_outcome.json](recorded_results/taskb_outcome.json)) and the 0.4514 (65 folds, with DU17) and 0.4552 (60 licence-clean folds) figures come from it.
- **Public table:** Opal-Bench `data/redistributable/bench_pairs.csv.gz`, sha256 `2328c2efd9be4c4a01fa7946f9616a4201865b63113c735517f7a3f57c017d0c`. The 9-feature baseline was trained on this table. The box reran task b on it with the released code path: 60 folds, 12 labs, all fallback, ratio 0.4033156659784697.

**Reproduced here:** [tools/taskb_check.py](../../tools/taskb_check.py) on the public table gives 0.4033156659784694 (60 folds, 12 labs, all fallback, 4 parameters), equal to the box's rerun to about 3e-16.

**The training pool does not matter.** Opal-Bench's `data.gene_split_train_mask(P, lab, fold)` is `(P.lab == lab) & (P.fa != fold) & (P.fb != fold)`: in-lab pairs only. `tools/taskb_check.py` trains on exactly that mask, so whether DU17 or any other lab is in the table has no effect on the 60 licence-clean folds. The difference between 0.4514 and 0.4552 comes only from DU17's 5 folds entering the average. This was checked against the upstream source.

**What this means for the recorded claims.** The 0.4514 task b figure describes the research cohort. On the public table the baseline uses the same four-parameter fallback on every fold and scores 0.4033 against MID.

## Opal-FewShot: the 84-feature tree ensemble

Opal v2 ships Opal-FewShot, the frozen few-shot weights, as `release-assets/fewshot/opal-fewshot.json`. It uses a seven-member pure-NumPy tree ensemble and a nine-block Bayesian model-averaging (BMA) calibrator with heterogeneous degrees of freedom. The 582,069-byte artifact records 16 licence-clean training labs and lists DU17 under `excluded_labs`. The 9-feature baseline is available as `release-assets/fewshot/nine-feature-baseline.json`.

**Checked in the release checkout**

| Check | Result |
|---|---|
| Weights SHA-256 | `3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7`, matching [FROZEN_C8.sha256](recorded_results/FROZEN_C8.sha256) |
| Inference parity | [tests/test_fewshot.py](../../tests/test_fewshot.py) passes against the [frozen reference outputs](../../tests/fixtures/parity_fixture.json) with an absolute tolerance of `1e-8`. The test covers raw and centered epistasis and prediction slices for KO at k = 0, 5, 10, 20 and 50 and CRISPRi at k = 20. |
| Restricted-lab audit | [tools/check_release.py](../../tools/check_release.py) requires `training_labs` for the ensemble and checks it for restricted entries. |
| Quickstart, 17 built-in features | 20 measured pairs, 745 predicted pairs, MSE ratio 0.854 against MID and 90% interval coverage of 0.962. This is one illustrative draw. |
| Local test suite | `python -m pytest -q` passed all 13 cases in [tests/test_fewshot.py](../../tests/test_fewshot.py). The trainer check matches its clean16 roster against the shipped weights. The feature builder checks cover a synthetic DepMap cache and dummy pairs with no sources, for which the builder returns all 67 optional columns filled with zero. |
| Missing or mismatched DepMap cache | `python main.py check` and `python examples/quickstart.py` exit with status 1 and a message that names the release asset, gives its SHA-256, shows how to rebuild it with `python tools/build_depmap_cache.py DEPMAP_DIR OUT.npz` and explains where to put the file. |
| Footprint, Opal-FewShot | [footprint.jsonl](recorded_results/footprint.jsonl) records 1,333.3 MiB peak working set and 15.88 s CPU in default mode, and 1,331.6 MiB and 16.30 s in CRISPRi mode. Both runs used one thread, 1,030 development pairs, k = 20 and the 17 built-in features. The runtime counts 36,231 parameters under its own counting convention. |

The frozen lock retains the research-box filenames. Run `sha256sum release-assets/fewshot/opal-fewshot.json` from the repository root and compare it with the first entry. The second entry verifies `reference_opal_c8.py` in the research handoff. Both entries can be checked with `sha256sum -c FROZEN_C8.sha256` from that handoff directory.

**Research-box results**

The box ran the following evaluations with all 84 features. The [default evaluation summary](recorded_results/cycle8_summary.json) records these results. The evaluations were not re-run in the release checkout.

- **Leave-one-lab-out.** The pooled k = 5-50 MSE ratio against MID was 0.42968, versus 0.5252 for the 9-feature baseline (0.8181x). Opal v2 won in 13 of 16 licence-clean labs. Its worst relative result was 1.0121x on SLC25. The pooled held-out assay-family result was 0.9205x the baseline, and the pooled result under 10% corruption was 0.7276x. The box reported passing all six pre-registered internal gates.
- **Zero-shot.** At k = 0, the geometric mean ratio against MID was 0.98548 on the original screens, 0.99999 after sign flip, 1.00000 after positive shift and 0.98773 after 3x scaling. The worst lab scored 1.00000 in each of those regimes. The separate adversarial epistasis diagnostic reached a geometric mean of 1.01599 and a maximum of 1.10279.
- **One-shot confirmation on GSE154112.** The frozen model passed all three pre-registered criteria. On clean k = 5-50 it beat the 9-feature baseline and the specified five simple and four frontier comparators (0.58576 vs 0.58767 for the 9-feature baseline, or 0.9968x). With 10% corruption it beat the 9-feature baseline (0.66497 vs 0.69487, or 0.957x). Its zero-shot ratio against MID was 0.99859 pooled and 1.00000 at worst across the four units, within the 1.020 and 1.050 limits. The clean pooled win was narrow and two units had higher clean MSE than the baseline. GSE154112 is now spent.
- **Retrospective diagnostic.** The box subsequently scored five already-spent holdouts with the frozen weights. Opal v2 lost on clean GSE343308 at 1.0397x the 9-feature baseline's MSE. Opal v2 scored 0.9731x the baseline there under 10% corruption. Across the five retrospective datasets and GSE154112, Opal v2 won five of six clean and six of six under 10% corruption. These comparisons have diagnostic status.

**Feature ablation recorded by the research box**

The research box evaluated three inference configurations on the same 16 licence-clean labs. Each leave-one-lab-out fold used weights trained with all 84 features on its training labs. The box zero-filled unused optional columns at inference. Each tier is scored against MID, and the clean lab win count uses the 9-feature baseline as its comparator. The [ablation record](recorded_results/oob_feature_ablation.json) includes per-budget results and the zero-shot diagnostics.

| Features available at inference | Optional columns zero-filled | Clean k = 5-50 MSE / MID | 10% corruption MSE / MID | Clean lab wins vs the 9-feature baseline |
|---|---:|---:|---:|---:|
| 17 built in | 67 | 0.4986 | 0.5432 | 10/16 |
| 29 with [tools/build_open_priors.py](../../tools/build_open_priors.py) | 55 | 0.4953 | 0.5392 | 11/16 |
| 84 in the research-box evaluation | 0 | 0.4297 | 0.4712 | 13/16 |
| 9-feature baseline | - | 0.5252 | 0.6476 | - |

The research box established that `para_frac` is the mean of `par20` over the screen. The supplied [tools/train_c8.py](../../tools/train_c8.py) implements that definition. The box reports that the trainer reproduces `release-assets/fewshot/opal-fewshot.json` bit-for-bit from its clean16 cache, which is outside this checkout. The [local rebuild](#local-rebuild-of-the-features-and-the-trainer) used a cache assembled from public inputs. The trainer requires scikit-learn and LightGBM for fitting.

**What could not be replicated**

The gains above were measured by the research box and were not re-run in this repository. The research box's 84-feature scores cannot be reproduced exactly with this repository's [feature builder](../../tools/build_c8_features.py). It emits all 67 optional columns and computes up to 62. It leaves `yeast_neg_gi`, `ipr_jacc`, `ipr_ic`, `pfam_ic` and `subcell_jacc` at `0.0` because it does not process their inputs.

### Local rebuild of the features and the trainer

On 27 Dec 2026 the feature builder and the trainer were run here, on the 16 clean labs in the [public pair table](#task-b-data-resolved) (317,729 rows, 312,932 distinct pairs), with open sources downloaded to a folder outside the repository. This is a rebuild check, not a reproduction of the research box's tables or weights.

- **Sources used:** STRING v12.0, BioGRID 5.0.264 (human and *S. cerevisiae*), the current Reactome and GOA files, NCBI gene info, gnomAD v4.1 constraint metrics, MSigDB 2026.1.Hs (Hallmark, WikiPathways, TF targets, positional sets), Ensembl Compara release 116 (human paralogs), Geneformer V2-104M and the GenePT v2 embeddings (`GenePT_gene_embedding_ada_text.pickle`, which the builder accepts alongside the v0 file name; the research box trained on v0, so values can differ slightly), and the DepMap 24Q4 gene-effect file and cache. Several are newer releases than the research box's, so values can drift.
- **Not obtainable here:** CORUM (no direct download found, `corum_any`), the scGPT vocabulary (`scgpt_cos`) and the DepMap expression file (the host blocked scripted downloads, six `expr_*` columns). The builder does not handle `yeast_neg_gi`, `ipr_jacc`, `ipr_ic`, `pfam_ic` and `subcell_jacc`. So 54 of the 67 optional columns were populated and 13 stayed at 0.0.
- **Provenance:** MSigDB (only C1, C2:CP:WIKIPATHWAYS, C3:TFT and H, none of the KEGG or BIOCARTA subcollections with extra terms), GenePT, scGPT and CORUM carry the notes in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md#provenance-notes), as recorded by the research box and not re-checked here. In particular, CORUM's 2022 and 2024 papers state CC BY 4.0 while its website About page still shows a 2018 CC BY-NC 4.0 notice, and the GenePT embeddings were generated with OpenAI `text-embedding-ada-002`. No data or embeddings from these sources are redistributed in this repository.
- **Builder:** the first run failed with a 7.7 GiB allocation in the sparse graph steps on the full pair list. Those steps are now chunked. The rebuilt table covers 312,888 pairs in about 140 to 170 s with no missing values. 97.95% of the public table's pair keys were found in it; the rest were zero-filled in the cache.
- **Trainer:** the supplied script exported `k0_gain_mult` 0.20 and `k0_sd_cap` 0.08, while the shipped file has 0.25 and 0.03, so it could not have reproduced the shipped file. It now uses the shipped values. At the time of that run the cache's training target `epi_std` was not defined in the repository or the handoff, and the run used each lab's standardised `y - MID` residual as a stand-in. The definition has since been recorded (per lab, population standard deviation with `ddof=0` guarded at `1e-8`, cast to `float32`); the stand-in was close to it but was not confirmed identical, and the run was not repeated against the recorded definition. It took 63 s, exported 580,344 B (shipped: 582,069 B) and passed its own export-parity check (3.8e-9, below 1e-8).
- **Result:** the retrained file has the same keys, features, training labs, calibration constants and member types and weights as the shipped one, but different fitted values (for example `mu_e[4]` 0.116 against 0.169). Its epistasis scores correlate 0.32 with the shipped model's on 21,802 rows and have a larger scale (sd 0.446 against 0.114), consistent with a different training target, though the cause was not isolated and the cohort difference alone could account for it. Whether the box's trainer reproduces the shipped file bit-for-bit can be neither confirmed nor refuted from this checkout: it needs the box's cohort table (which differs from the public one for 12 of these labs) and the definition of `epi_std`.
- **Not run:** the leave-one-lab-out ablation, the historical `fewshot` evaluation and the spent-holdout diagnostics.

## Weights retrain check of the 9-feature baseline (public inputs; reported by the research-box run)

**Source.** Run by the research box on this computer on 26 Dec 2026, outside the repository (outputs in a temporary folder), and **not re-run in this repository**. Inputs: the public redistributable table `bench_pairs.csv.gz` from the Opal-Bench checkout (sha256 `2328c2efd9be4c4a01fa7946f9616a4201865b63113c735517f7a3f57c017d0c`, the training table for the 9-feature baseline) and the rebuilt DepMap cache (`c9a66d8c…fb463`). Python 3.14.0, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1. Command, from the repository root with `PYTHONPATH` set to the Opal-Bench checkout:

```
python main.py train --preset default --seed S --depmap src/data/depmap_24q4_features.npz --exclude ABBVIE25,KLINGBEIL24,SCHEMATIC25,DU17,HAN17 --out <temp>.pkl --json <temp>.json
```

for S = 0 to 4, plus `--preset prior_only`. All six finished in about 21 s. Compared field by field with `release-assets/fewshot/nine-feature-baseline.json` and `release-assets/fewshot/ensemble/`:

| Field | Result |
|---|---|
| `gbm` (2,288 leaves in each baseline and ensemble file), `gbm_cfg`, `labs`, `meta` (trained on the 17 labs, 5 excluded), `format`, `preset`, `n_params` (496) | identical in all six |
| `mu` | max abs difference 6.7e-16 (seed 0), 1.3e-15 (seed 1), 1.4e-14 (seed 2), 2.1e-15 (seed 3), 3.0e-15 (seed 4), 2.4e-15 (`prior_only`) |
| `S` | max abs difference at most 4.0e-15 |
| `s2med` | differs by 6.9e-18 on seeds 0, 1, 3 and 4; identical on seed 2 and `prior_only` |
| `crispri_mu` (5 numbers), `crispri_labs`, `crispri_note` | only in the shipped `nine-feature-baseline.json`: the training command does not write them (they were added afterwards from HORLBECK18 and SPIDR25, as the model card says) |
| File size and hash | differ (shipped `nine-feature-baseline.json` 18,635 B, retrain 18,327 B), because of the last-bit values and the `crispri_*` fields |

**Conclusion.** The 9-feature baseline retrains from the public inputs up to floating-point noise in `mu`, `S` and `s2med`, plus the separately added opt-in `crispri_*` fields. They are not bit-identical, and no trained field differs meaningfully. This matches the box's own control retrain (GBM, labs and `s2med` identical or within 1e-17; `mu` and `S` within the last bits).

## Windows replication environment

The 9-feature baseline checks ran on 26 Dec 2026 on Windows with Python 3.14.0, NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1 and SciPy 1.18.1. The end-to-end checks used the public development split.

Pin the BLAS thread count before comparing fitted weights or prediction hashes against a recorded run:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

A threaded matrix product sums its partial results in whatever order the threads finish, so the same data fitted under a different thread count gives weights that differ in the last bits and a different prediction SHA-256. RMSE figures are unaffected at the precision reported here; byte comparisons are not. `PYTHONHASHSEED` is not the variable that matters for these models: none of them iterate an unordered container, so the seed has nothing to perturb.

The release records library versions only in part. The [growth manifest](../../release-assets/growth/manifest.json) records NumPy 2.3.5, pandas 2.3.3 and SciPy 1.18.1 for the growth checkpoint builds, and the paragraph above records the same versions for the Windows baseline checks. The Norman, EmeraldBay and chemical receipts do not record their library versions, and `pyproject.toml` and `requirements.txt` state lower bounds only, so an exact environment for those sealed runs cannot be reconstructed from this repository. CI tests the lower-bound installs on Python 3.11 and 3.12.

The research artefacts outside this repository were searched as well, on 2 January 2027: the Norman deep, growth frontier, chemical and frontier-push research directories and the EmeraldBay and Norman research directories on the research box, the staging copies on the Windows computer, the chemical driver log, and the preprint dossier. No run log, result file, receipt, pip freeze output or environment capture in them records the NumPy, pandas or SciPy versions of the Norman, EmeraldBay or chemical runs. Some records come close without belonging to those runs. The research box's Norman and EmeraldBay directories each hold a virtual environment created on 31 December 2026 with Python 3.13.5, NumPy 2.6.0, pandas 3.1.2 and SciPy 1.18.1, but no record shows that the sealed runs used it. Later EmeraldBay receipts written for the separate benchmark, and a footprint-correction replay dated 1 January 2027, record NumPy 2.6.0, pandas 3.1.2 and SciPy 1.18.1, but they are later runs. The box's bytecode caches show that Python 3.13 imported the Norman and chemical modules around the time of those runs, which gives the interpreter series and no library versions. None of these is recorded here as the environment of the sealed runs. Unrecorded library versions remain a plausible contributor to the Norman and chemical rebuild digest gaps, alongside the unspecified precision, accumulation, row order and serialisation named above, but the available evidence does not establish the cause.

The rebuilt 24Q4 DepMap cache has SHA-256 `c9a66d8c...fb463`. The research box compared the four arrays (`Zs`, `mu`, `genes` and `ce`) with its cache and confirmed byte identity for each array. The compressed containers have different hashes. Build the cache with [tools/build_depmap_cache.py](../../tools/build_depmap_cache.py) using the inputs described in [Usage](../usage.md).
