# Opal v2

Opal v2 · package version 2.0.0 · GPL-3.0-only code and weights.

Opal 2.0.0 is released, dated 2 January 2027, and covers five research tracks with one assay-specific model each. No model is a default: all five are release assets, and the Python package ships no weights.

| Model | Headline result | Fitted weights |
| --- | --- | --- |
| [`Opal-FewShot`](docs/fewshot/MODEL_CARD.md) | **157.446** under the frozen `growth` track id, which names this model and not `Opal-Growth`; 193.9 KiB gzip | [`release-assets/fewshot/`](release-assets/fewshot/) |
| [`Opal-Norman`](docs/norman/MODEL_CARD.md) | sealed **149.392** against the incumbent's 147.649, 20,072 parameters / 37.8 KB gzip | [`release-assets/norman/`](release-assets/norman/) |
| [`Opal-EmeraldBay`](docs/emeraldbay/MODEL_CARD.md) | `emeraldbay-chem` score **458.637**, all four gates passed | [`release-assets/emeraldbay/`](release-assets/emeraldbay/) |
| [`Opal-Chem`](docs/chem/MODEL_CARD.md) | **8.912 / 8.531 / 9.612** RMSE on three pre-registered NCI-ALMANAC splits, 12,527 parameters / 25.4 KB gzip (float16 benchmark representation; the shipped float64 checkpoint is 111,956 bytes) | [`release-assets/chem/`](release-assets/chem/) |
| [`Opal-Growth`](docs/growth/MODEL_CARD.md) | **0.05005 ± 0.00051** RMSE on sealed five-fold Kuzmin SGA | Full, Compact-r64 and Tiny-r32 in [`release-assets/growth/`](release-assets/growth/) |

Every track publishes its rejected variants and failed gates in full: `Opal-Norman` is rejected on PerturBench, `Opal-Growth`'s G1 transfer is rejected on the unrounded gate, and two larger `Opal-Chem` variants are rejects under the all-three-splits gate. Each model card and research record carries the complete ledger.

The Balanced Norman checkpoint uses all 126 measured pairs. The Growth G2-A and Chem checkpoints likewise use all eligible rows for inference. Their headline scores come from the separate sealed evaluations. ColdStart-PPI uses a local Kuzmin and STRING fit because its prediction state retains observation-level residuals. The [usage guide](docs/usage.md#use-the-research-track-models) gives the loader and rebuild commands. [`tools/check_release.py`](tools/check_release.py) verifies the checkpoint digests.

### The few-shot growth model


Opal-FewShot is a 7-member tree ensemble (3 LightGBM L2, 2 histogram gradient boosting, 2 LightGBM Extra Trees) with pure NumPy tree evaluation. The per-line calibrator averages 9 Bayesian model blocks with different degrees of freedom over a bounded 5 × 8 prior-scale and noise grid. It uses 2 Huber steps, 1 Tukey step and a gene-propensity term with κ = 3.

Opal-FewShot uses 84 features. Opal builds 17 from single-gene scores, the bundled pair priors and the DepMap cache, and zero-fills missing optional inputs. [The open-priors builder](tools/build_open_priors.py) computes 12 optional inputs. [The full feature builder](tools/build_c8_features.py) writes all 67 optional columns and implements 62 from user-downloaded sources. The yeast interaction and four UniProt annotation columns stay at zero, so the builder alone cannot reproduce the full tier. The [three-tier ablation](docs/preprint.md#feature-availability-ablation) reports the research box's scores at each level of feature coverage.

With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

The 9-feature baseline remains available in `release-assets/fewshot/nine-feature-baseline.json`, with its trainer and calibration options. [`tools/train_c8.py`](tools/train_c8.py) adds the research box's default-weights trainer. The research box reports it reproduces the shipped weights bit-for-bit; a local rebuild ran it end to end but could not confirm that (the cache's `epi_std` target is undefined here, and the cohort table differs), see the [replication report](docs/replication/REPLICATION.md#local-rebuild-of-the-features-and-the-trainer). Tests cover the builder's missing-input fallback and cache reader, the trainer's cohort checks and the CLI's cache guidance.

## Results

The research box recorded the results below using 84 features. They were not re-run in this repository.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

See the [preprint](docs/preprint.md) for the evaluation results and the research decisions. It is now a LaTeX manuscript in [`paper/`](paper/main.tex), with the built PDF beside it. The [model card](docs/fewshot/MODEL_CARD.md) records the known losses, four errata, and holdout look counts.

## Footprint

The JSON is 582,069 bytes (568.4 KiB raw, 193.9 KiB gzip). The research box recorded 615.6 MB peak RSS, about 1.6 s for the first warm-start featurization and 4.5 ms median CPU for calibration at k = 20. On Windows, the checkout's 1,030-pair development example with 20 measured pairs and intervals used 1,333.3 MiB peak working set and 15.88 s CPU in the built-in-only configuration. See the [local footprint record](docs/replication/recorded_results/footprint.jsonl) for measurements from this checkout.

## Install and quickstart
Install from a checkout of the repository; no PyPI publication is implied.

```bash
python -m pip install -e .           # or only numpy and pandas, to run the model from the checkout
python main.py quickstart            # illustrative SHEN26 example, not a benchmark score
```

Download the separate 78 MB `depmap_24q4_features.npz` from the [Opal v2.0.0 GitHub release](https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0). Put it in `src/data/` or set `OPAL_DEPMAP_CACHE` to its path.

- **Expected sha256:** `c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463`. This is a rebuild from DepMap 24Q4 that reproduces the recorded development-only end-to-end values to about 1e-15.
- **The original build** had `d0dc217b4a6996c216f0ef1244a8a248ab819dbaeb5eb4a8c95d5ee2d3c80071`. All four arrays (`Zs`, `mu`, `genes` and `ce`) are byte-for-byte identical; only the zlib compression of the container differs.
- **To rebuild it yourself,** see [Getting the DepMap cache](README.md#getting-the-depmap-cache).

[Replication](docs/replication/REPLICATION.md) records what has and hasn't been reproduced outside the build machine.

Opal v2 is a research tool. It is not for clinical use, and predicted hits need experimental validation.

## Using v1.0.3 checkpoints

Opal v2 uses a different model and weight format. To run an existing v1.0.3 checkpoint, check out the `v1.0.3` tag and install it in a separate Python environment with `python -m pip install ".[data]"`. Both releases install as `opal-research` and import as `opal`.

Keep the downloaded bundle layout and manifest. Load a legacy growth bundle with `opal.trained_growth.TrainedGrowth.load` and a legacy expression checkpoint with `opal.load_model`, following the [v1.0.3 usage guide](https://github.com/TheTinyIntelLab/opal/blob/v1.0.3/docs/usage.md). For v2 predictions, use the v2 weights and the single-gene scores and measured pairs from the target screen.

## Licences
- **Code:** [GPL-3.0-only](LICENSE) (the repository LICENSE).
- **Weights:** GPL-3.0-only. 10 of the 16 training labs of Opal-FewShot come from the SLKB deposit, which is GPL-3.0+.
- The [feature attribution](src/data/ATTRIBUTION.md) records the research box's source and licence audit for all 84 features. The [third-party notices](THIRD_PARTY_NOTICES.md) cover training and example data.

See the [third-party notices](THIRD_PARTY_NOTICES.md) and [ATTRIBUTION.md](src/data/ATTRIBUTION.md). The full record, including what did not work, is in the [model card](docs/fewshot/MODEL_CARD.md) and the [preprint](docs/preprint.md).

Earlier releases (v0.1.x and v1.0.x) are in the git tags.
