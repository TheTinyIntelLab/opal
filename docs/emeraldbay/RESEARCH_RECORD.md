# Research Record — Opal v2 EmeraldBay (`emeraldbay-chem`)

All architecture design, featurisation, and hyperparameter selection was performed strictly on the 36-context **DEV 6-fold CV** split. The 12-context **SEALED** holdout was reserved for confirmation. The ledger records the original confirmation and the reruns needed to correct and verify the few-shot seeding. [Spent holdout ledger](SPENT_HOLDOUT_LEDGER.json)

## Summary of Named Research Cycles (DEV 6-fold CV, 1,024 genes)

| Cycle / Candidate | Headline Score | A(k=0) | A(k=10) | B (combo) | C (drug) | D (dose) | Top-50 DE MSE | Pearson r | Params | Gzipped | Diagnosis / Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Baseline: `ADD`* | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4184 | 0.2552 | 0 | 0.0 KB | Weak additive anchor with higher all-gene MSE than ZERO. |
| *Baseline: `ZERO`* | 220.35 | 0.4519 | 0.4589 | 0.4519 | 0.4519 | 0.4595 | 0.3089 | 0.0000 | 0 | 0.0 KB | Beats raw `ADD` and `MID` on all-gene MSE. |
| *Baseline: `LOEWE_EXPR`* | 241.53 | 0.4131 | 0.4157 | 0.4155 | 0.4167 | 0.4102 | 0.2728 | 0.2522 | 2 | 0.0 KB | Strongest simple baseline on B/C/D. |
| *Baseline: `OPAL_V1_EMERALDBAY`* | 207.03 | 0.4846 | 0.4796 | 0.7351 | 0.7991 | 0.7445 | 0.1277 | 0.4970 | 1,560,576 | 5653.7 KB | Overfits with `alpha=0.01`; leaks 992 noisy raw `yA+yB` dims. |
| *Frontier: `CPA_STYLE`* | 346.58 | 0.3019 | 0.2777 | 0.5518 | 0.6100 | 0.4700 | 0.1450 | 0.5628 | 51,744 | 188.1 KB | Best frontier overall; fails on B/C and blurs top-50 DE peaks. |
| *Frontier: `DEEPCE_MULTIDCP_STYLE`* | 220.86 | 0.4725 | 0.4327 | 0.8436 | 0.9185 | 0.7047 | 0.0925 | 0.5547 | 61,528 | 221.8 KB | Best frontier top-50 DE, but leaks raw `yA+yB` noise & blows up on B/C. |
| **C1A** `ShrunkSymmSingle` | 271.68 | 0.3686 | 0.3693 | 0.4114 | 0.4222 | 0.3952 | 0.2157 | 0.4055 | 5,120 | 18.3 KB | Universal gene-wise physics beats `LOEWE` on B & D. |
| **C1B** `SVDDenoised_r32` | 348.86 | 0.2882 | 0.2850 | 0.5101 | 0.5384 | 0.4723 | 0.1280 | 0.6067 | 38,016 | 138.1 KB | Beats `CPA` on Track A, but unrestricted latent `W` hurts B/C. |
| **C2A** `CrossCtxGain_wPair` | 394.28 | 0.2552 | 0.2519 | 0.5717 | 0.6222 | 0.5036 | 0.1031 | 0.6645 | 51,936 | 189.1 KB | Huge Track A jump (+48 Score) via 1,024-gene projection gain denoising; still hurts B/C/D. |
| **C3B** `CrossCtx_Phys` | — | 0.3667 | — | 0.4139 | 0.4255 | 0.3948 | 0.2162 | 0.4078 | 31,272 | 113.4 KB | Clean universal Stage 1 backbone. |
| **C3C** `Phys_GatedSynergy` (`bw=0.65`) | — | 0.2374 | — | 0.5325 | 0.5762 | 0.4656 | 0.0874 | 0.6954 | 68,660 | 248.5 KB | **Negative on B/C/D:** `gate_bw=0.65` too wide; residual still fires on unseen drugs. |
| **C3C** `Phys_TightGate` (`bw=0.25`) | — | 0.2374 | — | 0.4254 | 0.4369 | 0.4598 | 0.0874 | 0.6954 | 68,660 | 248.5 KB | Tighter chem gate rescues B/C with zero Track A loss; Track D still needs dose gate. |
| **C3D** `Phys_GatedKernel` | — | 0.2482 | — | 0.4293 | 0.4409 | 0.4375 | 0.1090 | 0.6747 | 107,684 | 366.0 KB | Principled v2 kernel fixes Opal v1, but larger & slightly behind FiLM ridge. |
| **C3E** `Phys_LGBM` | — | — | — | — | — | — | — | — | — | — | **Negative (stopped):** 16 LightGBM trees x 114 folds too slow for single-thread CPU budget. |
| **C4** `SharedBasis_r28` | 390.45 | 0.2564 | 0.2545 | 0.4116 | 0.4231 | 0.4080 | 0.1021 | 0.6531 | 50,636 | 183.2 KB | **Negative:** Sharing `Us` and `Ur` loses 31.5 Score points — synergy subspace != single subspace. |
| **C4** `HybridKernel03` | 425.43 | 0.2354 | 0.2330 | 0.4125 | 0.4240 | 0.4128 | 0.0880 | 0.6983 | 134,656 | 445.7 KB | +3.5 Score over FiLM ridge, but doubles params/size. |
| **C5** `FS_DualU_Affine` (`tau=3`) | 428.44 | 0.2374 | 0.2247 | 0.4123 | 0.4239 | 0.4186 | 0.0875 | 0.6957 | 70,140 | 254.2 KB | Strong `k=10` gain, but `tau=3` caused tiny `+0.0002` bump at `k=2`. |
| **C6D** `Full_24x24_Tight` | 433.54 | 0.2374 | 0.2238 | 0.4079 | 0.4192 | 0.3900 | 0.0881 | 0.6955 | 70,140 | 254.1 KB | Tight dose gate (`0.25`) + `fs_tau=8, fs_gain_tau=16` gives monotonic few-shot & beats all on B & D. |
| **C7C** `24x24_lam200_FP16` (**Champion**) | **430.63** | **0.2375** | **0.2258** | **0.4052** | **0.4145** | **0.3896** | **0.0888** | **0.6947** | **70,140** | **125.3 KB** | Selected on DEV. Metrics in this row use the corrected DEV receipt. |

**Footprint erratum.** The historical FP16 export counted `70,140` parameters. The replay counts `82,105` values for the first DEV fold fit and for the primary sealed fit when it includes all fitted arrays. [Model card](MODEL_CARD.md)

## Post-confirmation reproducibility fix (2026-12-31, IST)

The original few-shot draw used Python's process-dependent `hash(context)`, so changing `PYTHONHASHSEED` changed the support and query sets at `k=2, 5, 10`. Track A at `k=0` and Tracks B, C and D use no few-shot draws and were unaffected. The original confirmation is marked superseded in the ledger.

The corrected harness derives the context seed from the first eight bytes of its UTF-8 SHA-256 digest. It keeps the preregistered contexts, gates, model and archived weights. Single-thread environment settings are applied before importing NumPy. The registered baselines and both confirmatory panels were rerun for the corrected receipts.

Opal v2 EmeraldBay scored **458.64**, with **ZERO 208.31** and **CPA_STYLE 361.88**. ADD is a weak anchor. All four gates passed with a **PROMOTE** verdict. Corrected DEV cross-validation scored **430.63** and the secondary sealed 2,048-gene check scored **411.38**. The full leaderboard and all corrected primary and secondary metrics are available in the model card and receipts. [Model card](MODEL_CARD.md) · [Primary sealed receipt](receipts/OPAL_V2_EMERALDBAY__sealed.json) · [Secondary receipt](secondary_2048_check.json)

## Replay the historical benchmark

The handoff included the aggregate NPZ and group-count index but lacked both raw metadata Parquets. Obtain the metadata from the pinned public dataset and keep all four inputs outside this checkout. The aggregate pair of files must come from the historical benchmark handoff or an independent reconstruction that matches their recorded hashes. The command verifies all input digests before loading the data. [Provenance and input hashes](MODEL_CARD.md#external-replay-inputs)

The replay tools use NumPy, pandas, PyArrow, RDKit (historical version 2026.09.3) and psutil. Install the dependencies with `pip install ".[reproduce]"` and pass the four paths from a checkout. Each evaluation runs in a single-threaded worker. The supervisor stops the worker at 600 seconds or when its sampled memory exceeds 8 GiB. It also checks the operating system's reported peak for completed workers. Memory sampling can lag short allocations.

```text
python tools/emeraldbay/REPRODUCE.py --data-npz /path/to/emeraldbay_full_2048.npz --group-counts /path/to/group_counts.parquet --drug-metadata /path/to/drug_metadata.parquet --cell-line-metadata /path/to/cell_line_metadata.parquet
```

The replay uses the original arithmetic order and SHA-256-seeded few-shot draws. It checks the sealed score to absolute tolerance `1e-10` and each track metric to `1e-6`, then reports the local prediction hashes and whether they match the historical receipt. On Windows, seeds 41 and 97 generated identical local prediction hashes. The historical Linux hashes differed on all seven arrays, and the largest absolute track metric difference was `9.15e-08`. Use `--strict-hashes` to require bit-for-bit historical prediction hashes. Exact replay requires matching the historical numerical environment, including its linear algebra stack.

To rerun DEV and SEALED on 1,024 genes, check the original promotion gates against the frozen baseline receipts, and rerun the secondary 2,048-gene panel, pass the same four arguments to `tools/emeraldbay/confirm_sealed.py` and add `--output-dir /path/to/new-directory`. It writes local receipts, refitted weights and a confirmation report there. The local footprint gates use the replay machine's measurements. The historical receipts, weights and spent-holdout ledger stay frozen.

The historical model source SHA-256 is `87b74bad4059f31c1d70cd9370967b8083f3a4129e18e55c617aa70c3dd54d3a`. Replay calculates the adapted source hash directly from `src/emeraldbay.py`. The frozen primary sealed receipt SHA-256 is `5bd8370479f744734d1f0ebcd8af4def555047a7f6647a51e387c950ab76ea1f`. The benchmark preregistration and split files retain their original bytes. The separate research preregistration is a portable transcription of the original, with a relative split path, and its historical digest is recorded in the ledger; its [own lock](../../tools/emeraldbay/PREREGISTRATION.sha256.json) pins the transcription's bytes and carries that historical digest alongside them. The release check verifies both preregistrations, and cross-checks the benchmark preregistration and the locked splits against the digests the ledger recorded. [Track specification](../../tools/emeraldbay/TRACK_SPEC.md) · [Spent-holdout ledger](SPENT_HOLDOUT_LEDGER.json)
