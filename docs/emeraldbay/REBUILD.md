# Rebuilding the EmeraldBay aggregates

The sealed EmeraldBay replay reads two prepared files, `emeraldbay_full_2048.npz` and
`group_counts.parquet`, plus two upstream metadata Parquets. Their digests are the frozen record in
[provenance and licences](PROVENANCE_AND_LICENSES.md), and that file, not this one, is the
authority for them.

This file records how the aggregates are produced and what it actually costs, because the earlier
wording ("re-aggregating about 57.71 GB of upstream shards") was read as needing 58 GB of local
disk. It does not.

## What the replay needs

`emeraldbay_full_2048.npz` is 33,535,830 bytes (32.0 MiB) and carries SHA-256
`24bece9cf7de2dd70f9743c033f3e1607fbbd03c34531072e5ae5ed3c6191df4`, which is
`receipt_hashes.data_npz_sha256` in every sealed receipt under
[`receipts/`](receipts/). It is a derived aggregate: population-mean expression effects over
63,287 tokens, not cell-level data.

## Cost of a rebuild

**The builder now ships here** as
[`tools/emeraldbay/prepare_data.py`](../../tools/emeraldbay/prepare_data.py). No rebuild has been
run from this checkout — the figures below are still the original run's — but a third party no
longer needs anything beyond this repository and the upstream data.

It streams all 116 shards of `tahoebio/EmeraldBay` at revision
`f2a0be6b02f731553657f0115c345b20bb020ede`, totalling `57,710,195,953` bytes (53.75 GiB), over
`1,831,648` valid cells and `0` invalid cells. Each shard is folded in and deleted immediately, so
the download is 57.71 GB while the disk holds one shard at a time.

Each shard is checked against the SHA-256 the original build recorded for it, shipped as
[`provenance_shards.json`](../../tools/emeraldbay/provenance_shards.json) and pinned in the
[replication manifest](../replication/MANIFEST.sha256). That is a stricter check than the original
run's, which compared against the Hugging Face LFS OID: a shard that changed upstream together
with its published OID would have passed there and fails here. The 116 recorded sizes sum to the
`57,710,195,953` bytes above, which a test asserts.

The outputs are checked against the digests the sealed receipts carry, so a rebuild reports
success or failure rather than leaving the reader to compare by hand. Gene selection ranks tokens
on the vehicle controls alone, which is what keeps it free of leakage from the conditions the
benchmark scores, and the group order, the stable sort before accumulation and the `float32`
accumulator are all preserved from the original, because each one fixes the output bytes.

Six tests cover the builder without any download, including a five-cell synthetic shard folded end
to end and compared against hand-computed means. They do not establish that a real rebuild
reproduces the recorded digests; nothing in this checkout can, at 57.71 GB of transfer.

| Resource | Reported requirement |
|---|---|
| Scratch disk | about 2–3 GB, not 58 GB |
| Peak RAM | about 1.6 GB (a `float32` sum accumulator over 63,287 tokens) |
| Wall time | roughly 10–25 minutes at 50–100 MB/s |
| Network | 57.71 GB of transfer |

Environment for the recorded build: Python `3.13.5`, NumPy `2.6.0`, pandas `3.1.2`,
pyarrow `27.0.0`.

## Redistribution

Upstream is licensed `cc-by-4.0` in the pinned dataset card and `CC0 1.0 Universal` in the same
revision's `LICENSE.md`; we treat it under the stricter CC BY 4.0 with attribution to Tahoe
Therapeutics / Tahoe Bio. EmeraldBay is not one of the restricted-licence cohorts, so the 32 MiB
derived aggregate may be redistributed under CC BY 4.0 with that attribution.

Both files are needed, not just the aggregate: the replay verifies and loads `emeraldbay_full_2048.npz`, `group_counts.parquet` and the two upstream metadata Parquets, and checks them against `splits_locked.json` and the preregistration lock. Publishing the aggregate alone would leave a reader unable to run anything.

The aggregate itself is not committed to this repository. Binary aggregates are a forbidden suffix
in the release gate, and a 32 MiB file does not belong in git history; the builder that produces it
is committed, which is the part a reader needs. Publishing it as a release or archive asset
would reduce what a third party has to fetch, but it is **not sufficient on its own**: the replay
verifies and loads four files, so `group_counts.parquet` would have to be published with it, and
the two upstream metadata Parquets must still be retrievable at their pinned digests. Whether to
publish any of them is a packaging decision for the release owner, and this repository does not
assume it has happened.

## Status in this repository

The sealed replay was run here on 2 January 2027 against aggregates carrying the recorded digests.
It passed numerically: `emeraldbay_chem_score` `458.637` against the frozen receipt within `1e-10`,
largest absolute track metric difference `9.15e-08`, pair-order symmetry within the historical
tolerance. The per-track prediction digests did **not** match the historical receipt for any of
`A_k0`, `A_k2`, `A_k5`, `A_k10`, `B`, `C` or `D`. Numerical parity passed and bit-for-bit
historical replay did not, which is what `REPRODUCE.py` reports on its own final line. Treat the
score as reproduced and the byte-level history as not.
