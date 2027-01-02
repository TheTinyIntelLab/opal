# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild the EmeraldBay aggregates from the pinned upstream shards.

The sealed replay reads two prepared files, emeraldbay_full_2048.npz and
group_counts.parquet, and until now this repository described how they were made without
shipping the builder. This is that builder.

It streams all 116 shards of the pinned revision one at a time, folding each into a
float32 accumulator and deleting it immediately, so a rebuild transfers about 57.71 GB
over the network while never holding more than a shard or two on disk. Each shard is
checked against the digest recorded in provenance_shards.json during the original build,
not merely against whatever the Hugging Face API reports today, so a silently changed
shard is caught even if the upstream record moves with it.

Group order, the float32 accumulation order and the gene ranking all fix the bytes of the
outputs, so none of them is free to change. docs/emeraldbay/REBUILD.md records the cost.
"""

import argparse
import ast
import concurrent.futures
import hashlib
import json
import queue
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
SHARD_MANIFEST = TOOLS / "provenance_shards.json"
BENCH_LOCK = TOOLS / "PREREGISTRATION_BENCH.json"
REPOSITORY = "tahoebio/EmeraldBay"
REVISION = "f2a0be6b02f731553657f0115c345b20bb020ede"
BASE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
GROUP_COUNTS_SHA256 = "54a3deaee2a45363a94594d69d64e0cdac1044e6bc87def534528d032c6796b7"
# Gene selection keeps the top 2,048 tokens by vehicle-control expression and marks the
# top 1,024 of those. Both are part of the sealed protocol, not tuning knobs.
SELECTED_TOKENS = 2048
MARKED_TOKENS = 1024
LIBRARY_TARGET = 10_000.0
BATCH_ROWS = 1024
GROUP_GROWTH = 512
SHARD_COLUMNS = ["genes", "expressions", "cell_line", "drugname_drugconc"]
ARCHIVE_MEMBERS = ("means", "counts", "tokens", "genes_ensembl", "genes_symbol",
                   "top1024_mask", "control_score_2048")
VEHICLE_CONTROL = (("DMSO_TF", 0.0, "uM"),)
BASELINE_CONTROL = "DMSO_T0"


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def canonical_condition(value: str) -> str:
    """Normalize a treatment list so the same cocktail always reads the same.

    Upstream writes the drug list in whatever order it was applied; sorting on
    (name, concentration, unit) makes the group key independent of that order.
    """
    rows = ast.literal_eval(value)
    return json.dumps(tuple(sorted((str(r[0]), float(r[1]), str(r[2])) for r in rows)))


def write_archive(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write the aggregates as np.savez_compressed would, with the platform byte pinned.

    ZIP entries record the writing platform and Python takes that byte from sys.platform,
    0 on Windows against 3 everywhere else, which alone can put a correct rebuild on the
    wrong digest. The Norman and chemical builders pin it the same way.
    """
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in ARCHIVE_MEMBERS:
            entry = zipfile.ZipInfo(name + ".npy")
            entry.create_system = 3
            entry.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(arrays[name]), allow_pickle=False)


def shard_records() -> list[dict]:
    """Return the recorded shards in the order the original build folded them."""
    manifest = json.loads(SHARD_MANIFEST.read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION or manifest["repository"] != REPOSITORY:
        raise ValueError(f"{SHARD_MANIFEST.name} pins a different dataset revision")
    records = sorted(manifest["shards"], key=lambda record: record["path"])
    if len(records) != manifest["total_shards"]:
        raise ValueError(f"{SHARD_MANIFEST.name} lists {len(records)} of "
                         f"{manifest['total_shards']} shards")
    return records


def fetch_shard(record: dict, directory: Path, attempts: int = 4) -> Path:
    """Download one shard and check it against its recorded size and digest."""
    destination = directory / Path(record["path"]).name
    if not destination.exists() or destination.stat().st_size != record["bytes"]:
        for attempt in range(attempts):
            try:
                urllib.request.urlretrieve(BASE_URL + record["path"], destination)
                if destination.stat().st_size == record["bytes"]:
                    break
            except OSError as error:
                if attempt == attempts - 1:
                    raise RuntimeError(f"Could not download {record['path']}: {error}") from error
    actual = sha256_file(destination)
    if actual != record["sha256"]:
        raise ValueError(f"Shard SHA-256 mismatch for {record['path']}: "
                         f"{actual} != {record['sha256']}")
    return destination


class Aggregator:
    """Accumulate per-group expression sums over the shards, one shard at a time.

    Groups are (cell line, canonical condition) pairs. They are seeded from the upstream
    summary statistics and then extended in the order the shards first present them, which
    is what fixes the row order of both outputs.
    """

    def __init__(self, token_count: int, seed_keys: list[tuple[str, str]]):
        self.token_count = token_count
        self.keys = list(seed_keys)
        self.index = {key: position for position, key in enumerate(self.keys)}
        capacity = len(self.keys) + GROUP_GROWTH
        # float32 over every token: about 1.35 GB at the full 63,287-token vocabulary.
        self.sums = np.zeros((capacity, token_count), dtype=np.float32)
        self.counts = np.zeros(capacity, dtype=np.int64)
        self.valid_cells = 0
        self.invalid_cells = 0
        self._conditions: dict[str, str] = {}

    def _group_of(self, cell_line: str, condition: str) -> int:
        canonical = self._conditions.get(condition)
        if canonical is None:
            canonical = canonical_condition(condition)
            self._conditions[condition] = canonical
        key = (cell_line, canonical)
        position = self.index.get(key)
        if position is not None:
            return position
        position = len(self.keys)
        if position >= self.sums.shape[0]:
            self.sums = np.pad(self.sums, ((0, GROUP_GROWTH), (0, 0)))
            self.counts = np.pad(self.counts, (0, GROUP_GROWTH))
        self.index[key] = position
        self.keys.append(key)
        return position

    def fold(self, path: Path) -> None:
        """Fold one shard's cells into the accumulator."""
        import pyarrow.parquet as pq

        shard = pq.ParquetFile(path)
        for batch in shard.iter_batches(batch_size=BATCH_ROWS, columns=SHARD_COLUMNS):
            rows = batch.num_rows
            if rows == 0:
                continue
            cell_lines = batch.column(2).to_pylist()
            conditions = batch.column(3).to_pylist()
            groups = np.array([self._group_of(line, condition)
                               for line, condition in zip(cell_lines, conditions)], dtype=np.int64)

            gene_column, expression_column = batch.column(0), batch.column(1)
            lengths = np.diff(gene_column.offsets.to_numpy(zero_copy_only=False))
            flat_genes = gene_column.values.to_numpy(zero_copy_only=False)
            flat_expression = expression_column.values.to_numpy(
                zero_copy_only=False).astype(np.float64, copy=False)
            cell_of_entry = np.repeat(np.arange(rows, dtype=np.int64), lengths)

            libraries = np.bincount(cell_of_entry, weights=flat_expression, minlength=rows)
            # A cell with nothing sequenced carries no information and is counted as
            # invalid rather than dropped silently; its entries scale to zero below.
            valid = libraries > 0
            self.invalid_cells += int((~valid).sum())
            self.valid_cells += int(valid.sum())
            np.add.at(self.counts, groups[valid], 1)

            scale = np.where(valid, LIBRARY_TARGET / np.where(valid, libraries, 1.0), 0.0)
            values = np.log2(1.0 + flat_expression * scale[cell_of_entry]).astype(np.float32)

            # Grouping the entries before accumulating keeps the float32 summation order
            # fixed: a stable sort, then one bincount per group, exactly as recorded.
            entry_group = groups[cell_of_entry]
            order = np.argsort(entry_group, kind="mergesort")
            sorted_group, sorted_gene, sorted_value = entry_group[order], flat_genes[order], values[order]
            present, starts = np.unique(sorted_group, return_index=True)
            starts = np.append(starts, len(sorted_group))
            for position, group in enumerate(present):
                span = slice(starts[position], starts[position + 1])
                self.sums[group] += np.bincount(
                    sorted_gene[span], weights=sorted_value[span],
                    minlength=self.token_count).astype(np.float32)

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """Trim the accumulator to the groups that were actually seen."""
        seen = len(self.keys)
        return self.sums[:seen], self.counts[:seen]


def load_metadata(metadata_dir: Path):
    """Read the gene vocabulary and the group seed order from the upstream metadata."""
    import pandas as pd

    genes = pd.read_parquet(metadata_dir / "gene_metadata.parquet")
    token_count = int(genes["token_id"].max()) + 1
    # A token without an Ensembl id cannot be reported as a gene, so it is never selectable.
    eligible = genes.loc[genes["ensembl_id"].notna(),
                         ["token_id", "ensembl_id", "gene_symbol"]].drop_duplicates("token_id")

    summary = pd.read_parquet(metadata_dir / "summary_statistics.parquet")
    seed_keys: list[tuple[str, str]] = []
    seen = set()
    for cell_line, condition in zip(summary["cell_line"], summary["condition"]):
        key = (str(cell_line), canonical_condition(condition))
        if key not in seen:
            seen.add(key)
            seed_keys.append(key)
    return token_count, eligible, seed_keys


def group_table(keys: list[tuple[str, str]], counts: np.ndarray):
    """Describe every group, flagging the two control kinds the protocol relies on."""
    import pandas as pd

    vehicle = json.dumps(VEHICLE_CONTROL)
    rows = []
    for position, (cell_line, condition) in enumerate(keys):
        treatments = json.loads(condition)
        rows.append({
            "gid": position,
            "cell_line": cell_line,
            "condition_json": condition,
            "arity": len(treatments),
            "is_dmso_tf": condition == vehicle,
            "is_dmso_t0": len(treatments) == 1 and treatments[0][0] == BASELINE_CONTROL,
            "n_cells": int(counts[position]),
        })
    return pd.DataFrame(rows)


def select_genes(sums: np.ndarray, groups, eligible) -> dict[str, np.ndarray]:
    """Rank tokens by vehicle-control expression and build the selected gene block.

    Ranking on the vehicle controls alone is what keeps gene selection free of leakage
    from the treated conditions the benchmark scores.
    """
    control_rows = groups["is_dmso_tf"].to_numpy()
    if not control_rows.any():
        raise ValueError("No vehicle-control group was found, so genes cannot be ranked")
    eligible_tokens = eligible["token_id"].to_numpy(dtype=np.int64)
    control_score = sums[control_rows].astype(np.float64).sum(axis=0)
    # Stable on ties, so the ranking does not depend on the sort implementation.
    ranked = eligible_tokens[np.argsort(-control_score[eligible_tokens], kind="stable")]

    selected = np.sort(ranked[:SELECTED_TOKENS])
    marked = np.sort(ranked[:MARKED_TOKENS])
    to_ensembl = dict(zip(eligible["token_id"], eligible["ensembl_id"]))
    to_symbol = dict(zip(eligible["token_id"], eligible["gene_symbol"]))
    return {
        "tokens": selected,
        "top1024_mask": np.isin(selected, marked),
        "control_score_2048": control_score[selected],
        "genes_ensembl": np.array([str(to_ensembl[token]) for token in selected]),
        "genes_symbol": np.array([str(to_symbol[token]) for token in selected]),
    }


def aggregate(metadata_dir: Path, scratch: Path, limit: int | None = None,
              local_shards: list[Path] | None = None):
    """Fold every shard into per-group means and the group table."""
    token_count, eligible, seed_keys = load_metadata(metadata_dir)
    aggregator = Aggregator(token_count, seed_keys)
    print(f"Gene vocabulary {token_count} tokens, {len(eligible)} with an Ensembl id, "
          f"{len(seed_keys)} seeded groups", flush=True)

    if local_shards is not None:
        for number, path in enumerate(local_shards, start=1):
            aggregator.fold(path)
            print(f"Folded shard {number} of {len(local_shards)}", flush=True)
    else:
        for number, path in stream_shards(shard_records()[:limit], scratch):
            aggregator.fold(path)
            path.unlink(missing_ok=True)
            print(f"Folded shard {number}, {aggregator.valid_cells:,} valid cells, "
                  f"{len(aggregator.keys)} groups", flush=True)

    sums, counts = aggregator.finish()
    print(f"Aggregated {aggregator.valid_cells:,} valid cells and "
          f"{aggregator.invalid_cells} invalid across {len(aggregator.keys)} groups", flush=True)
    groups = group_table(aggregator.keys, counts)
    selection = select_genes(sums, groups, eligible)
    # A group with no cells would divide by zero; its mean row stays all zeros instead.
    divisor = np.maximum(counts, 1)[:, None]
    arrays = dict(selection, counts=counts)
    arrays["means"] = (sums[:, selection["tokens"]].astype(np.float64) / divisor).astype(np.float32)
    return {name: arrays[name] for name in ARCHIVE_MEMBERS}, groups, aggregator


def stream_shards(records: list[dict], scratch: Path):
    """Yield shards in recorded order, never holding more than three on disk.

    Downloads run up to three ahead of the fold so the network is not idle, but a shard is
    only handed over once every earlier one has been folded and deleted: the accumulation
    is float32 and order-dependent, so out-of-order folding would change the result.
    """
    scratch.mkdir(parents=True, exist_ok=True)
    handoff: queue.Queue = queue.Queue(maxsize=2)
    permits = threading.Semaphore(3)
    failures: list[BaseException] = []

    def produce():
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                pending: list[concurrent.futures.Future] = []
                for record in records:
                    permits.acquire()
                    pending.append(pool.submit(fetch_shard, record, scratch))
                    if len(pending) >= 3:
                        handoff.put(pending.pop(0).result())
                for future in pending:
                    handoff.put(future.result())
        except BaseException as error:  # reported on the consumer side
            failures.append(error)
        finally:
            handoff.put(None)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    number = 0
    while True:
        path = handoff.get()
        if path is None:
            break
        number += 1
        try:
            yield number, path
        finally:
            permits.release()
    producer.join()
    if failures:
        raise failures[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild emeraldbay_full_2048.npz and group_counts.parquet.",
        epilog=f"Shards are fetched from {REPOSITORY} at revision {REVISION} and deleted as "
               "they are folded in, so a full rebuild transfers about 57.71 GB but needs only "
               "a few GB of scratch disk and about 1.6 GB of RAM. The two upstream metadata "
               "Parquets must already be present. Keep every path outside this checkout.",
    )
    parser.add_argument("--metadata-dir", type=Path, required=True,
                        help="directory with gene_metadata.parquet and summary_statistics.parquet")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for the two outputs")
    parser.add_argument("--scratch-dir", type=Path, default=None,
                        help="where shards land while they are folded (default: inside --output-dir)")
    parser.add_argument("--shards", type=int, default=None,
                        help="fold only the first N shards; the outputs will not match the pins")
    args = parser.parse_args()
    for name, path in (("--metadata-dir", args.metadata_dir), ("--output-dir", args.output_dir)):
        if path.resolve().is_relative_to(ROOT):
            parser.error(f"{name} must be outside the checkout")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch_dir or (args.output_dir / "shards")
    archive_path = args.output_dir / "emeraldbay_full_2048.npz"
    table_path = args.output_dir / "group_counts.parquet"
    for path in (archive_path, table_path):
        if path.exists():
            parser.error(f"Output already exists: {path}")

    arrays, groups, _ = aggregate(args.metadata_dir, scratch, limit=args.shards)
    groups.to_parquet(table_path, index=False)
    write_archive(archive_path, arrays)

    expected = {
        archive_path: json.loads(BENCH_LOCK.read_text(encoding="utf-8"))["data_npz_sha256"],
        table_path: GROUP_COUNTS_SHA256,
    }
    status = 0
    for path, digest in expected.items():
        actual = sha256_file(path)
        print(f"Prepared {path} ({path.stat().st_size} bytes, SHA-256 {actual})", flush=True)
        if actual != digest:
            print(f"{path.name} differs from the recorded SHA-256 {digest}.", file=sys.stderr)
            status = 1
    if args.shards is not None:
        print("A partial rebuild cannot match the recorded digests.", file=sys.stderr)
        return 1
    if status == 0:
        print("Matched both recorded SHA-256 digests.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
