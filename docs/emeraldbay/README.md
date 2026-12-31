# Opal v2 EmeraldBay

Opal v2 EmeraldBay predicts population-mean gene expression changes for two-drug combinations using matched single-drug effects, chemical features and vehicle controls. The installed package exposes `opal.emeraldbay.OpalV2EmeraldBay`.

## Fit and predict

```python
from opal.emeraldbay import OpalV2EmeraldBay

model = OpalV2EmeraldBay(dataset).fit(training_records)
zero_shot = model.predict(query_records)
few_shot = model.adapt(support_records).predict(query_records)
model.reset_adapt()
```

Use the same ordered gene panel for all vectors. Pass a dataset object with these attributes and method.

| Field | Contract |
|---|---|
| `n_genes` | Number of genes in the panel. |
| `controls[context]` | Basal matched vehicle expression, shape `(n_genes,)`. |
| `singles[context][(drug, dose)]` | Measured single-drug effect relative to the vehicle, shape `(n_genes,)`. |
| `drug_feats[drug]` | A finite feature vector of fixed width for every queried or fitted drug. |
| `estimate_single(context, drug, dose, *, mode, hill_n)` | Returns the single-drug effect vector if a record omits measured profiles. The model requests `mode="hill"` and defaults to `hill_n=0.75`. |

Each record supplies `context`, `drug_a`, `dose_a`, `drug_b`, and `dose_b`. Include both `y_a` and `y_b` for measured single-drug profiles, or omit both to use the dataset estimator. Fitting and adaptation also require the observed pair effect vector `y`. Keep support records specific to the target context and reset adaptation before switching contexts. A successful refit resets adaptation as well. Swap the drug, dose and single-drug vector together when reversing a pair. Predictions are exactly equal under this reversal, including when the training or support records are reversed.

## Verify the weights export

```python
from opal.emeraldbay import load_weights_export

arrays = load_weights_export("release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz")
```

The loader verifies SHA-256 `469f6cc13e48296cb382b1b756652e66533ee472184318881cb054bf1ee8ed2b` before opening the archive with pickle disabled. It returns the historical FP16 arrays for inspection. The archive omits fitted normalization statistics, lookup keys, the gating reference context, and adaptation state, so inference requires fitting from a dataset.

## Replay the historical benchmark

The handoff included the aggregate NPZ and group-count index but lacked both raw metadata Parquets. Obtain the metadata from the pinned public dataset and keep all four inputs outside this checkout. The aggregate pair of files must come from the historical benchmark handoff or an independent reconstruction that matches their recorded hashes. The command verifies all input digests before loading the data. [Provenance and input hashes](PROVENANCE_AND_LICENSES.md)

The replay tools use NumPy, pandas, PyArrow, RDKit (historical version 2026.09.3) and psutil. Install the dependencies with `pip install ".[reproduce]"` and pass the four paths from a checkout. Each evaluation runs in a single-threaded worker. The supervisor stops the worker at 600 seconds or when its sampled memory exceeds 8 GiB. It also checks the operating system's reported peak for completed workers. Memory sampling can lag short allocations.

```text
python tools/emeraldbay/REPRODUCE.py --data-npz /path/to/emeraldbay_full_2048.npz --group-counts /path/to/group_counts.parquet --drug-metadata /path/to/drug_metadata.parquet --cell-line-metadata /path/to/cell_line_metadata.parquet
```

The replay uses the original arithmetic order and SHA-256-seeded few-shot draws. It checks the sealed score to absolute tolerance `1e-10` and each track metric to `1e-6`, then reports the local prediction hashes and whether they match the historical receipt. On Windows, seeds 41 and 97 generated identical local prediction hashes. The historical Linux hashes differed on all seven arrays, and the largest absolute track metric difference was `9.15e-08`. Use `--strict-hashes` to require bit-for-bit historical prediction hashes. Exact replay requires matching the historical numerical environment, including its linear algebra stack.

To rerun DEV and SEALED on 1,024 genes, check the original promotion gates against the frozen baseline receipts, and rerun the secondary 2,048-gene panel, pass the same four arguments to `tools/emeraldbay/confirm_sealed.py` and add `--output-dir /path/to/new-directory`. It writes local receipts, refitted weights and a confirmation report there. The local footprint gates use the replay machine's measurements. The historical receipts, weights and spent-holdout ledger stay frozen.

The historical model source SHA-256 is `87b74bad4059f31c1d70cd9370967b8083f3a4129e18e55c617aa70c3dd54d3a`. Replay calculates the adapted source hash directly from `src/emeraldbay.py`. The frozen primary sealed receipt SHA-256 is `5bd8370479f744734d1f0ebcd8af4def555047a7f6647a51e387c950ab76ea1f`. The benchmark preregistration and split files retain their original bytes. The separate research preregistration is a portable transcription of the original, with a relative split path, and its historical digest is recorded in the ledger. [Track specification](../../tools/emeraldbay/TRACK_SPEC.md) · [Research record](RESEARCH_RECORD.md) · [Spent-holdout ledger](SPENT_HOLDOUT_LEDGER.json)
