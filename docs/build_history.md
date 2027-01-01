# Opal v2 build history

The [preprint](preprint.md) records the pilots, research cycles, failed promotion criteria, spent holdouts and Opal-Bench results. The published growth package is `2.0.0`. The [development checkout](usage.md#verify-the-development-checkout) builds as `2.1.0.dev0`.

The release includes the research box's [default trainer](../tools/train_c8.py) and [feature builder](../tools/build_c8_features.py). The [feature-availability ablation](preprint.md#feature-availability-ablation) records how the default model scored with different feature sets, and the [feature inventory](../src/data/ATTRIBUTION.md) records the research box's source and licence audit.

## Footprint

The JSON is 582,069 bytes (568.4 KiB raw, 193.9 KiB gzip). The research box recorded 615.6 MB peak RSS, about 1.6 s for the first warm-start featurization and 4.5 ms median CPU for calibration at k = 20. On Windows, the checkout's 1,030-pair development example with 20 measured pairs and intervals used 1,333.3 MiB peak working set and 15.88 s CPU in the built-in-only configuration. See the [local footprint record](replication/recorded_results/footprint.jsonl) and the [model card](model_card.md#the-default-weights-read-first) for details about the default weights.

The 9-feature baseline stores 496 learned parameters and 5 CRISPRi centre values in 18,635 bytes. The recorded baseline workflow used about 285 MiB peak RSS and about 1.5 s CPU. Its trainer uses scikit-learn, and runtime inference uses NumPy and pandas.
