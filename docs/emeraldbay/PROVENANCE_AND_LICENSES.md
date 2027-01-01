# Opal v2 EmeraldBay provenance and licences

Opal v2 EmeraldBay uses population-mean expression effects derived from Tahoe Therapeutics / Tahoe Bio’s `tahoebio/EmeraldBay` dataset, pinned to revision `f2a0be6b02f731553657f0115c345b20bb020ede`. The benchmark used all 116 shards, totaling 1,831,648 cells. The dataset card YAML declares `license: cc-by-4.0` and the same revision’s `LICENSE.md` reads `CC0 1.0 Universal`. We attribute Tahoe Therapeutics / Tahoe Bio under the stricter CC BY 4.0 terms. [Pinned dataset card](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/README.md) · [Pinned licence](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/LICENSE.md)

The Opal v2 EmeraldBay code and weights are GPL-3.0-only. The release contains the historical weights export, benchmark checksums and evaluation records. The aggregate expression NPZ, group-count index, upstream metadata, embeddings and raw upstream data are excluded. [GPL-3.0-only licence](../../LICENSE) · [Historical weights export](../../release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz)

## External replay inputs

The research handoff included the two aggregate files. Its raw drug and cell-line metadata Parquets were missing and were recovered separately from the pinned Tahoe Therapeutics / Tahoe Bio revision. Use the paths below to retrieve metadata and verify the exact inputs to the replay.

| File | SHA-256 |
|---|---|
| `emeraldbay_full_2048.npz` | `24bece9cf7de2dd70f9743c033f3e1607fbbd03c34531072e5ae5ed3c6191df4` |
| `group_counts.parquet` | `54a3deaee2a45363a94594d69d64e0cdac1044e6bc87def534528d032c6796b7` |
| `metadata/drug_metadata.parquet` | `0c2dde239e719e418db765f391cc64bc940bfee64cda128a26a5b2a64f34864d` |
| `metadata/cell_line_metadata.parquet` | `8cd0e9198b2ea94c2e11cc6a5fbe1e6fb9681905bf489566c18ee29373f40cd2` |

[Pinned drug metadata](https://huggingface.co/datasets/tahoebio/EmeraldBay/resolve/f2a0be6b02f731553657f0115c345b20bb020ede/metadata/drug_metadata.parquet) · [Pinned cell-line metadata](https://huggingface.co/datasets/tahoebio/EmeraldBay/resolve/f2a0be6b02f731553657f0115c345b20bb020ede/metadata/cell_line_metadata.parquet)
