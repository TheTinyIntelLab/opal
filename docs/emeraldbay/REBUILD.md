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

**The builder is not in this repository.** `build_emeraldbay_full.py` has been recovered and read, but it
is not shipped here, so nothing below runs from this checkout and no rebuild was attempted. The figures are
reported by that box and are recorded so the cost is not misread, not so a reader can follow them
as instructions. A third party wanting to rebuild needs the builder as well as the upstream data.

As reported, the builder streams all 116 shards of `tahoebio/EmeraldBay` at revision
`f2a0be6b02f731553657f0115c345b20bb020ede`, totalling `57,710,195,953` bytes (53.75 GiB), over
`1,831,648` valid cells and `0` invalid cells. It verifies each shard's SHA-256 against the
Hugging Face LFS OID and deletes each shard as soon as it has been folded in, so the download is
57.71 GB while the disk holds one shard at a time.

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

It is not committed to this repository. Binary aggregates are a forbidden suffix in the release
gate, and a 32 MiB file does not belong in git history. Publishing it as a release or archive asset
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
