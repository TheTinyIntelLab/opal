# Opal v2

> **Draft release notes.** Opal v2 · package version 2.0.0 · GPL-3.0-only code and weights.

Opal v2 predicts double-knockout growth in a new cell line. You give it single-gene growth scores for every gene pair, plus about 20 measured pairs from that line. It predicts the other pairs, with nominal 90% intervals and a strong-negative rank score.

The default weights are a 7-member tree ensemble (3 LightGBM L2, 2 histogram gradient boosting, 2 LightGBM Extra Trees) with pure NumPy tree evaluation. The per-line calibrator averages 9 Bayesian model blocks with different degrees of freedom over a bounded 5 × 8 prior-scale and noise grid. It uses 2 Huber steps, 1 Tukey step and a gene-propensity term with κ = 3.

The default weights use 84 features. The 17 built-in features come from single-gene scores, the bundled pair priors and the DepMap cache. The 67 optional external features default to 0.0 when absent. `tools/build_open_priors.py` builds 12 of the 67. The research-box evaluations used all 84 features. The out-of-the-box setting with only the built-in features was unscored.

With no measured pairs, Opal v2 returns MID (`lo + 0.5 * hi`) except on left-skewed depletion screens, where it adds a bounded epistasis correction. `technology="CRISPRi"` selects the CRISPRi prior centre.

The 9-feature baseline remains available in `src/weights/baseline.json`, with its trainer and calibration options. This repository can run the default weights and retrain the baseline. The training code for the default weights is outside this repository.

## Results

Recorded by the research box, not re-run here. All results used 84 features.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

See the [preprint](docs/preprint.md) for the Opal-Bench results and the research decisions. The [model card](docs/model_card.md) records the known losses, four errata, and holdout look counts.

## Footprint

The JSON is 582,069 bytes (568.4 KiB raw, 193.9 KiB gzip). The research box recorded 615.6 MB peak RSS, about 1.6 s for the first warm-start featurization and 4.5 ms median CPU for calibration at k = 20. On Windows, the checkout's 1,030-pair development example with 20 measured pairs and intervals used 1,333.3 MiB peak working set and 15.88 s CPU in the built-in-only configuration. See the [local footprint record](docs/replication/recorded_results/footprint.jsonl) for measurements from this checkout.

## Install and quickstart
Install from a checkout of the repository; no PyPI publication is implied.

```bash
python -m pip install -e .           # or only numpy and pandas, to run the model from the checkout
python main.py quickstart            # illustrative SHEN26 example, not a benchmark score
```

The 78 MB DepMap feature cache is not in git or in the package. Download `depmap_24q4_features.npz`, attached to the Opal v2 release, into `src/data/`, or set `OPAL_DEPMAP_CACHE` to its path.

- **Expected sha256:** `c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463`. This is a rebuild from DepMap 24Q4 that reproduces the recorded development-only end-to-end values to about 1e-15.
- **The original build** had `d0dc217b4a6996c216f0ef1244a8a248ab819dbaeb5eb4a8c95d5ee2d3c80071`. All four arrays (`Zs`, `mu`, `genes` and `ce`) are byte-for-byte identical; only the zlib compression of the container differs.
- **To rebuild it yourself,** see [Getting the DepMap cache](README.md#getting-the-depmap-cache).

[Replication](docs/replication/REPLICATION.md) records what has and hasn't been reproduced outside the build machine.

Opal v2 is a research tool. It is not for clinical use, and predicted hits need experimental validation.

## Licences
- **Code:** [GPL-3.0-only](LICENSE) (the repository LICENSE).
- **Weights:** GPL-3.0-only. 10 of the 16 training labs of the default weights come from the SLKB deposit, which is GPL-3.0+.
- The [feature attribution](src/data/ATTRIBUTION.md) records known source terms and unresolved provenance. The [third-party notices](THIRD_PARTY_NOTICES.md) cover training and example data.

See the [third-party notices](THIRD_PARTY_NOTICES.md) and [ATTRIBUTION.md](src/data/ATTRIBUTION.md). The full record, including what did not work, is in the [model card](docs/model_card.md) and [build history](docs/build_history.md).

Earlier releases (v0.1.x and v1.0.x) are in the git tags.
