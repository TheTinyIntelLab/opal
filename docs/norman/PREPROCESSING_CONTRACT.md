# The Norman preprocessing contract

`norman_log2.npz` is the preregistered input to the sealed Norman evaluation. The bench scorer
refuses any archive whose SHA-256 is not
`f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61`, so a rebuild that is
numerically correct but serialised differently still cannot replay the sealed result.

This file records the contract the research box reports as producing those exact bytes. It exists
because [`prepare_data.py`](../../tools/norman/prepare_data.py) recovers the same science from the
public GEO supplements without reproducing the digest: two runs gave
`6b41af6d1201e818cf820e7e721f042b34ede161944a35554baaecd6e1b17291`, and the canonical hashes for
`single_n_cells`, `targets` and `gene_symbols` matched while `singles`, `control` and `control_sd`
differed, so recompression alone cannot close the gap.

**What is and is not established here.** The archive itself was verified in this checkout: it
carries the preregistered digest, the sealed replay runs on it, and its fourteen members were read
back and confirmed to match the names, order and dtypes recorded in step 9 below. The steps
themselves come from the original builder, `build_norman_dataset.py`, which has been recovered and
read; no run in this repository has yet demonstrated that following them reproduces the digest,
because `prepare_data.py` has not been ported to them.

**The size of that port is now known.** `prepare_data.py` writes **nine** of the fourteen members.
It emits no `double_n_cells` and none of `singles_half0`, `singles_half1`, `doubles_half0` or
`doubles_half1`, because it never implements the split-half assignment in step 4, and it places
`single_n_cells` before `targets` where the archive places it after `gene_symbols`. Among the nine
it does write, `control_sd` is computed with sparse `.mean()` and `.power(2).mean()` reductions
rather than the `np.add.at` accumulation in step 8 — the same quantity in a different summation
order, which is why its bytes differ. Two further things will matter once the arrays are right, on
the evidence of the chemical archive, which was closed this way: the ZIP `create_system` field,
which Python takes from the running platform and which the chemical builder now pins to 3, and,
because this archive uses `np.savez_compressed` rather than an uncompressed write, the zlib build.

## Inputs

The four filtered supplements of GEO series `GSE133344`, hash-pinned in `prepare_data.py`:
`GSE133344_filtered_barcodes.tsv.gz`, `GSE133344_filtered_genes.tsv.gz`,
`GSE133344_filtered_cell_identities.csv.gz` and `GSE133344_filtered_matrix.mtx.gz`.

The condition map comes from `configs/datasets/norman-log2.json`, reported at SHA-256
`b8ad513dd531fb5bd4e51b0f24990df6bd5a56be25031ae5c79280273d107c18`, declaring 237 conditions and
the QC bounds `minimum_library=500`, `maximum_library=20000`, `minimum_cells=50`. That file is
**not in this repository** and the digest was not checked here; it is quoted as received. A reader
rebuilding from scratch needs it and must obtain it separately.

## The nine steps

1. **Guide mapping.** From the config's `condition_map`, skip any entry with `exclude == True`. Map
   both `gid` and `gid.replace(";", "__")` to `label`. Take
   `components = tuple(sorted(entry["components"]))`.

2. **Cell filter.** Keep cells with `(good_coverage == True) & (number_of_cells == 1)`, drop
   unmapped labels, then apply the library bound `500 <= totals_kept <= 20000`. Library totals are
   `int64` sums taken by streaming the matrix in `chunksize=5_000_000` through
   `pd.read_csv(..., sep=" ", comment="%", skiprows=3, dtype=int32, engine="c")`. This yields
   **80,576** valid cells and **8,019** control cells.

3. **Library normalisation.** `normalizer = float(np.median(totals[control_rows]))`, which is
   `14048.0`, then `cell_scale = normalizer / totals` in `float64`.

4. **Split-half assignment.** `rng = np.random.default_rng(31415)`. Iterate
   `for lab in sorted(set(labels))`, and within each, `for s in sorted(set(strata[labels == lab]))`,
   where `strata = gemgroup.astype(str)`. With `idx = np.flatnonzero((labels == lab) & (strata == s))`,
   assign `partitions[rng.permutation(idx)[::2]] = 1`. The iteration order is part of the contract:
   the generator is consumed once, in this order, so any other traversal changes every half.

5. **Accumulation order and dtype.** Stream the matrix in 5M-row chunks. Per chunk,
   `vals = chunk["val"].to_numpy()[m].astype(np.float64) * cell_scale[cidx]`, accumulated with
   `np.add.at` in `float64` into `sum_full` and `sum_h0`, keyed by `sorted(set(zip(labels, strata)))`.
   Then `sum_h1_k = sum_full_k - sum_h0_k` — the second half is a difference, never an independent
   sum, so it inherits the first half's rounding.

6. **Eligible genes.** Using controls and singles only (`len(components) <= 1`), keep a gene where
   `(mean_g >= 0.1) & (det_g >= 0.01)` holds for at least one reference label. This yields
   **10,623** genes.

7. **Matched-stratum equal-weight log2 effects.** Per stratum `s`,
   `ctrl_means[s] = sum(control_labels in s) / count`. Per label,
   `effect_log2(m, c) = np.log2(m + 1.0) - np.log2(c + 1.0)`, averaged with equal weight across
   the strata where `counts_vec > 0` — equal weight per stratum, not per cell. Keep labels with
   `cell_counts >= 50`, keep pairs whose singles are both eligible and whose `support` strata are
   identical, and average multiple pair labels per `(a, b)`. This yields **105** singles and
   **126** pairs.

8. **Control and `control_sd`.** `control = np.log2(ctrl_sum_norm[keep_genes] / n_ctrl + 1.0)` in
   `float64`. For the spread,
   `var_ctrl = ctrl_log_sq[keep_genes] / n_ctrl - (ctrl_log_sum[keep_genes] / n_ctrl) ** 2` and
   `control_sd = np.sqrt(np.maximum(var_ctrl, 0.0))` in `float64`, where `lv = np.log2(cv + 1.0)`
   was accumulated over the non-zero entries of control cells only. This is the definition the
   earlier record left open: it is a log-space moment accumulated on stored non-zeros, not a
   dense standard deviation.

9. **Archive.** `np.savez_compressed` with these fourteen members, written in this order:

   | Member | Shape | dtype |
   |---|---|---|
   | `singles` | `(105, 10623)` | `float64` |
   | `doubles` | `(126, 10623)` | `float64` |
   | `pairs` | `(126, 2)` | `int64` |
   | `control` | `(10623,)` | `float64` |
   | `control_sd` | `(10623,)` | `float64` |
   | `targets` | `(105,)` | `<U8` |
   | `genes` | `(10623,)` | `<U15` |
   | `gene_symbols` | `(10623,)` | `<U19` |
   | `single_n_cells` | `(105,)` | `int32` |
   | `double_n_cells` | `(126,)` | `int32` |
   | `singles_half0` | `(105, 10623)` | `float32` |
   | `singles_half1` | `(105, 10623)` | `float32` |
   | `doubles_half0` | `(126, 10623)` | `float32` |
   | `doubles_half1` | `(126, 10623)` | `float32` |

   The halves are `float32` while the pooled arrays are `float64`. Member order and these dtypes
   both affect the archive bytes.

## Environment

The research box reports that the archive was built, and rebuilt from raw GEO on 2 January 2027 in
132.5 s, under Python `3.13.5` (GCC 14.2.0) with NumPy `2.6.0`, pandas `3.1.2` and SciPy `1.18.1`,
both runs producing `37,386,798` bytes at the digest above. Neither build was run here, so this
environment is recorded as reported. What was checked in this checkout is the resulting file: its
size is `37,386,798` bytes and its SHA-256 is the preregistered digest.

## Status in this repository

The sealed replay was run here on 2 January 2027 against an archive carrying the preregistered
digest. The two headline scores matched their frozen receipts to `2.84e-14`, dev `127.581667` and
holdout `138.564468`; the remaining few-shot metrics are checked by the runner at `5e-4` absolute
tolerance, so that is the bound on them, not `2.84e-14`.

`prepare_data.py` has not been ported to the steps above, and its output still lands on
`6b41af6d...` while writing nine of the fourteen members. Whether these steps are sufficient to
reproduce the digest is untested, and testing it needs the four GEO supplements, about 1.1 GB.
The chemical track closed exactly this kind of gap during the same pass, so the approach is known:
match the members and their order, match the accumulation order, then pin the archive's platform
field. See the [replication report](../replication/REPLICATION.md).
