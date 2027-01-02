# The Norman preprocessing contract

`norman_log2.npz` is the preregistered input to the sealed Norman evaluation. The bench scorer
refuses any archive whose SHA-256 is not
`f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61`, so a rebuild that is
numerically correct but serialised differently still cannot replay the sealed result.

This file records the contract that produces those exact bytes, recovered from the original
builder, `build_norman_dataset.py`. [`prepare_data.py`](../../tools/norman/prepare_data.py) now
implements all nine steps below.

**What is and is not established here.** The archive itself was verified in this checkout: it
carries the preregistered digest, the sealed replay runs on it, and its fourteen members were read
back and confirmed to match the names, order and dtypes recorded in step 9. The arithmetic of the
rebuilder is covered by tests that need no download, including a sixteen-cell synthetic cohort run
through the whole builder against hand-computed profiles. The rebuild from the real supplements
has since been run on the research box, which holds the four `GSE133344_filtered_*` files, and after
the one correction recorded below it reproduced the preregistered digest byte for byte.

**What the port changed.** Until this pass `prepare_data.py` wrote **nine** of the fourteen members
and could not have matched the digest whatever its arithmetic did. It emitted no `double_n_cells`
and none of `singles_half0`, `singles_half1`, `doubles_half0` or `doubles_half1`, because it never
implemented the split-half assignment in step 4, and it placed `single_n_cells` before `targets`
where the archive places it after `gene_symbols`. Among the nine it did write, `control_sd` came
from sparse `.mean()` and `.power(2).mean()` reductions rather than the `np.add.at` accumulation in
step 8 — the same quantity in a different summation order, which is why its bytes differed. Those
runs landed on `6b41af6d1201e818cf820e7e721f042b34ede161944a35554baaecd6e1b17291`. All of that is
now fixed: fourteen members in archive order, float64 `np.add.at` accumulation, the seeded
split-half traversal, the log-space control spread, and two streaming passes over the matrix in
place of a whole-matrix CSR load, which is what the accumulation order in step 8 requires.

On the evidence of the chemical archive, closed this way during the same pass, the ZIP
`create_system` field decides reachability across platforms; `write_archive` pins it to 3, as the
chemical builder does. Because this archive is written compressed rather than stored, the zlib build
could also have differed where every array is identical. The rebuild below shows that it did not, on
the zlib the research box runs.

## The rebuild from the real supplements

The ported builder was run on the research box on 2 January 2027 against the four hash-pinned
supplements, under Python 3.13.5 with NumPy 2.6.0, pandas 3.1.2 and zlib 1.3.1. The first run took
137 s and wrote 37,389,622 bytes at
`aa58df1dadb96483b08e113be3510020b13caad9c3f6dd66175365da3cb95bc0`, not the preregistered digest.

Comparing the archives member by member found exactly one difference. Thirteen of the fourteen
members were byte-identical to the preregistered archive, and the member order, the ZIP platform
field and the compression settings all matched. The exception was `genes`: its 10,623 values were
identical, but it was stored as `<U19` where the archive stores `<U15`, which is also why the file
was 2,824 bytes larger. The cause was in how the gene table was read. The port stacked the Ensembl
ids and the symbols into one two-dimensional string array, which takes the width of the longest
symbol (19 characters), and a column sliced back out of that array keeps that width. The original
builder read the two columns as separate one-dimensional arrays, so `genes` was sized to the longest
Ensembl id (15 characters). The port now does the same, and a synthetic test whose symbols are longer
than its Ensembl ids checks both dtypes.

With that correction the builder ran in 135 s and wrote 37,386,798 bytes at
`f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61`, the preregistered digest, and
`cmp` found the rebuilt file byte-identical to the preregistered archive. The builder exited 0 and
printed that it matched. This was measured on Linux; the platform field is pinned, but the rebuild
has not been repeated on Windows.

## Inputs

The four filtered supplements of GEO series `GSE133344`, hash-pinned in `prepare_data.py`:
`GSE133344_filtered_barcodes.tsv.gz`, `GSE133344_filtered_genes.tsv.gz`,
`GSE133344_filtered_cell_identities.csv.gz` and `GSE133344_filtered_matrix.mtx.gz`.

The condition map now ships in the checkout as
[`tools/norman/dataset_config.json`](../../tools/norman/dataset_config.json), 81,146 bytes at
SHA-256 `b8ad513dd531fb5bd4e51b0f24990df6bd5a56be25031ae5c79280273d107c18`, verified here and
pinned in the [replication manifest](../replication/MANIFEST.sha256). It declares 237 conditions and
the QC bounds `minimum_library=500`, `maximum_library=20000`, `minimum_cells=50`. A reader
rebuilding from scratch no longer has to obtain it separately.

It also carries `split_seed = 1729`, which governs bench fold assignment and **not** the split
halves of step 4: those are drawn from `default_rng(31415)`, as the original builder does. Using
the config's seed there would change all four half arrays and the digest, so the builder pins 31415
and says why next to the constant.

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

`prepare_data.py` implements every step above, and its tests pass here: the synthetic cohort
reproduces hand-computed profiles, the writer produces the fourteen members in archive order with
the platform field pinned, and the cohort guard refuses a run that drifts from 80,576 cells, 8,019
controls and a median control library of 14,048. Following these steps **does** reproduce the
preregistered digest: the rebuild from the real supplements on the research box matched it byte for
byte, after the `genes` dtype was corrected as recorded above. See the
[replication report](../replication/REPLICATION.md).
