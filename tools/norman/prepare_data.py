# SPDX-License-Identifier: GPL-3.0-only
"""Prepare the Norman expression arrays from the four filtered GEO supplements.

This follows the builder that produced the preregistered archive step for step, because
that archive is hash-locked and the bench scorer accepts no other digest. The order of
accumulation, the split-half traversal, the member order and the archive's recorded
platform all affect the bytes, so none of them is free to change. The reasoning behind
each step is written out in docs/norman/PREPROCESSING_CONTRACT.md.

The matrix is read in two streaming passes rather than loaded whole, which keeps peak
memory in the hundreds of megabytes: pass one totals each cell's library so the QC bounds
can be applied, pass two accumulates the normalized sums the profiles are built from.
"""

import argparse
import gzip
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = ROOT / "release-assets" / "norman"
LOCK_PATH = Path(__file__).with_name("bench") / "PREREGISTRATION.sha256.json"
SPLITS_PATH = LOCK_PATH.with_name("splits.json")
CONFIG_PATH = Path(__file__).with_name("dataset_config.json")
FULL_CHECKPOINT = "opal_v2_norman_full126.npz"
DEV_CHECKPOINT = "opal_v2_norman_dev86.npz"
GEO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/"
GEO_SHA256 = {
    "barcodes.tsv.gz": "49529cff274aada5757e0b5ce320133437282398a22af14afc314e16eecade66",
    "cell_identities.csv.gz": "daf30337e7f6f07096d57e0d81db784bef00c87bd1fc927f018792c2f7af81e4",
    "genes.tsv.gz": "0dcba3cf4f3095b3fc1fa31b402c562bca7eea8d7d9ffd753e7b446dc37b9e3d",
    "matrix.mtx.gz": "7af10888c29be7e5be0466af100dfd6c5f1bc87f6d7cbfcb48270248d3639120",
}
# The figures the original run reported, checked rather than assumed: if a rebuild lands
# somewhere else the archive cannot match, and the mismatch is worth seeing early.
EXPECTED_COHORT = {"cells": 80_576, "controls": 8_019, "normalizer": 14_048.0}
# The builder that produced the locked archive seeds the split halves with 31415. The
# dataset config also carries a split_seed of 1729, which governs bench fold assignment
# rather than these halves; using it here would change all four half arrays and the digest.
SPLIT_HALF_SEED = 31415
CHUNK_ROWS = 5_000_000
GENE_MEAN_FLOOR = 0.1
GENE_DETECTION_FLOOR = 0.01
# Member order is part of the locked bytes, as is the four half arrays being float32 where
# the pooled arrays are float64.
ARCHIVE_MEMBERS = (
    "singles", "doubles", "pairs", "control", "control_sd", "targets", "genes",
    "gene_symbols", "single_n_cells", "double_n_cells",
    "singles_half0", "singles_half1", "doubles_half0", "doubles_half1",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_archive(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write the prepared arrays exactly as the historical builder did.

    This is np.savez_compressed's own layout, with one addition: ZIP entries record the
    writing platform, and Python's zipfile takes that byte from sys.platform, 0 on Windows
    against 3 everywhere else. The locked archive was written on Linux, so pinning the
    field to 3 is what makes its digest reachable from any platform; it changes nothing on
    the platform that produced it. The chemical builder closes the same gap the same way.

    Deflate output can still differ between zlib builds. That is not worked around here,
    only recorded: a digest mismatch with every array identical points at the compressor.
    """
    with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in ARCHIVE_MEMBERS:
            entry = zipfile.ZipInfo(name + ".npy")
            entry.create_system = 3
            entry.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(arrays[name]), allow_pickle=False)


def load_config() -> dict:
    """Read the condition map that pools guide identities into named conditions."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    guide_to_label: dict[str, str] = {}
    label_to_components: dict[str, tuple[str, ...]] = {}
    for label, entry in config["condition_map"].items():
        if entry.get("exclude", False):
            continue
        label_to_components[label] = tuple(sorted(entry["components"]))
        for gid in entry["guide_ids"]:
            # Both spellings are accepted because the supplement writes the separator one
            # way and parts of the config the other.
            guide_to_label[gid] = label
            guide_to_label[gid.replace(";", "__")] = label
    return {
        "guide_to_label": guide_to_label,
        "label_to_components": label_to_components,
        "qc": config["qc"],
        "cell_filters": config["cell_filters"],
        "stratum_columns": config["stratum_columns"],
    }


def guide_condition(label: str) -> tuple[str, ...]:
    """Classify a raw guide identity without the condition map, ignoring its controls."""
    guides = label.split("__", 1)[0].split("_")
    return tuple(sorted({guide for guide in guides if not guide.startswith("NegCtrl")}))


def matrix_header(path: Path) -> tuple[int, int, int]:
    """Read the Matrix Market dimensions line: rows (genes), columns (cells), entries."""
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.startswith("%"):
                continue
            rows, columns, entries = (int(field) for field in line.split())
            return rows, columns, entries
    raise ValueError(f"{path.name} ends before its Matrix Market dimensions line")


def load_geo(geo_dir: Path):
    """Verify the four supplements and read everything except the count matrix."""
    paths = {}
    for suffix in GEO_SHA256:
        path = (geo_dir / ("GSE133344_filtered_" + suffix)).resolve()
        if path.is_relative_to(ROOT):
            raise ValueError(f"GEO input must resolve outside the checkout: {path}")
        paths[suffix] = path
    for suffix, path in paths.items():
        actual = sha256_file(path)
        if actual != GEO_SHA256[suffix]:
            raise ValueError(f"GEO input SHA-256 mismatch for {path}: {actual} != {GEO_SHA256[suffix]}")
        print(f"Verified {path.name} ({path.stat().st_size} bytes, SHA-256 {actual})", flush=True)

    with gzip.open(paths["barcodes.tsv.gz"], "rt", encoding="utf-8") as source:
        barcodes = np.array([line.strip() for line in source if line.strip()])
    with gzip.open(paths["genes.tsv.gz"], "rt", encoding="utf-8") as source:
        rows = [line.strip().split("\t") for line in source if line.strip()]
    # The two columns are kept as separate one-dimensional arrays, as the original builder
    # did. Stacking them into one two-dimensional array would give both the width of the
    # longest symbol, and a column sliced back out keeps that width: genes would be written
    # as <U19 where the locked archive stores <U15, with every value identical.
    ensembl = np.array([row[0] for row in rows])
    symbols = np.array([row[1] if len(row) > 1 else row[0] for row in rows])
    annotations = (ensembl, symbols)
    identities = pd.read_csv(paths["cell_identities.csv.gz"])

    n_genes, n_cells, _ = matrix_header(paths["matrix.mtx.gz"])
    if (n_genes, n_cells) != (len(annotations[0]), len(barcodes)):
        raise ValueError(
            f"Matrix is {n_genes} x {n_cells} but the supplements carry "
            f"{len(annotations[0])} genes and {len(barcodes)} barcodes")
    return paths, barcodes, annotations, identities


def stream_matrix(path: Path):
    """Iterate the matrix entries in file order, in the chunks the original builder used.

    The accumulation downstream is float64 and therefore order-dependent, so both the file
    order and the chunk size are part of what fixes the archive's bytes. The three skipped
    lines are the Matrix Market banner, its comment line and the dimensions line.
    """
    return pd.read_csv(
        path, sep=" ", comment="%", skiprows=3, names=["row", "col", "val"],
        dtype={"row": np.int32, "col": np.int32, "val": np.int32},
        chunksize=CHUNK_ROWS, engine="c",
    )


def select_cells(identities: pd.DataFrame, barcodes: np.ndarray, config: dict):
    """Apply the identity filters and the guide map, returning kept columns and labels."""
    column_of = {barcode: index for index, barcode in enumerate(barcodes)}
    frame = identities.copy()
    frame["col_idx"] = frame["cell_barcode"].map(column_of)
    frame = frame.dropna(subset=["col_idx"]).copy()
    frame["col_idx"] = frame["col_idx"].astype(int)
    for column, rule in config["cell_filters"].items():
        frame = frame[frame[column] == rule["equals"]].copy()
    frame["label"] = frame["guide_identity"].map(config["guide_to_label"])
    unmapped = int(frame["label"].isna().sum())
    frame = frame.dropna(subset=["label"]).copy()
    print(f"Identity filters kept {len(frame)} cells ({unmapped} guide identities unmapped)", flush=True)

    # MTX columns are 1-based, so the lookup carries one extra leading slot.
    columns = frame["col_idx"].to_numpy() + 1
    labels = frame["label"].to_numpy(dtype=str)
    strata = frame[config["stratum_columns"][0]].astype(str).to_numpy(dtype=str)
    return columns, labels, strata


def library_totals(matrix_path: Path, columns: np.ndarray, n_barcodes: int) -> np.ndarray:
    """Pass one: total each kept cell's library over the whole matrix."""
    lookup = np.full(n_barcodes + 1, -1, dtype=np.int32)
    lookup[columns] = np.arange(len(columns), dtype=np.int32)
    totals = np.zeros(len(columns), dtype=np.int64)
    for chunk in stream_matrix(matrix_path):
        cell = lookup[chunk["col"].to_numpy()]
        kept = cell >= 0
        if kept.any():
            np.add.at(totals, cell[kept], chunk["val"].to_numpy()[kept])
    return totals


def assign_split_halves(labels: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Assign each cell to half 0 or half 1, drawing in the locked order.

    One generator is drawn from once per (condition, stratum) group, walked in sorted order
    of condition and then stratum. Any other traversal reorders the draws and changes every
    half array, so the ordering is itself part of the locked bytes.
    """
    rng = np.random.default_rng(SPLIT_HALF_SEED)
    halves = np.zeros(len(labels), dtype=np.int8)
    for label in sorted(set(labels)):
        for stratum in sorted(set(strata[labels == label])):
            group = np.flatnonzero((labels == label) & (strata == stratum))
            halves[rng.permutation(group)[::2]] = 1
    return halves


def accumulate(matrix_path: Path, columns: np.ndarray, n_barcodes: int, n_genes: int,
               cell_group: np.ndarray, n_groups: int, halves: np.ndarray,
               cell_reference: np.ndarray, n_references: int, controls: np.ndarray,
               cell_scale: np.ndarray):
    """Pass two: accumulate normalized sums, detection counts and control moments.

    Only the pooled and half-zero sums are accumulated; half one is their difference, which
    halves the memory this needs and is exact in float64 for sums of the same terms.
    """
    lookup = np.full(n_barcodes + 1, -1, dtype=np.int32)
    lookup[columns] = np.arange(len(columns), dtype=np.int32)
    sum_full = np.zeros((n_groups, n_genes), dtype=np.float64)
    sum_half0 = np.zeros((n_groups, n_genes), dtype=np.float64)
    detected = np.zeros((n_references, n_genes), dtype=np.int32)
    control_sum = np.zeros(n_genes, dtype=np.float64)
    control_log_sum = np.zeros(n_genes, dtype=np.float64)
    control_log_square = np.zeros(n_genes, dtype=np.float64)

    for chunk in stream_matrix(matrix_path):
        cell = lookup[chunk["col"].to_numpy()]
        kept = cell >= 0
        if not kept.any():
            continue
        cell = cell[kept]
        gene = chunk["row"].to_numpy()[kept] - 1
        values = chunk["val"].to_numpy()[kept].astype(np.float64) * cell_scale[cell]

        group = cell_group[cell]
        np.add.at(sum_full, (group, gene), values)

        first = halves[cell] == 0
        if first.any():
            np.add.at(sum_half0, (group[first], gene[first]), values[first])

        reference = cell_reference[cell]
        is_reference = reference >= 0
        if is_reference.any():
            np.add.at(detected, (reference[is_reference], gene[is_reference]), 1)

        is_control = controls[cell]
        if is_control.any():
            control_gene = gene[is_control]
            control_value = values[is_control]
            logged = np.log2(control_value + 1.0)
            np.add.at(control_sum, control_gene, control_value)
            np.add.at(control_log_sum, control_gene, logged)
            np.add.at(control_log_square, control_gene, logged * logged)

    return sum_full, sum_half0, detected, control_sum, control_log_sum, control_log_square


def eligible_genes(sum_full, detected, group_keys, reference_index, reference_counts):
    """Keep a gene if any control or single-target condition clears both floors."""
    reference_sum = np.zeros_like(detected, dtype=np.float64)
    for row, (label, _stratum) in enumerate(group_keys):
        reference = reference_index.get(label, -1)
        if reference >= 0:
            reference_sum[reference] += sum_full[row]
    keep = np.zeros(sum_full.shape[1], dtype=bool)
    for reference in range(len(reference_counts)):
        mean = reference_sum[reference] / reference_counts[reference]
        detection = detected[reference] / reference_counts[reference]
        keep |= (mean >= GENE_MEAN_FLOOR) & (detection >= GENE_DETECTION_FLOOR)
    return keep


def condition_profiles(sums, counts, labels, strata, group_index, control_labels):
    """Average matched-stratum log2 effects equally across the strata a condition spans.

    Equal weighting per stratum, not per cell, is what the preregistration calls
    equal-condition aggregation: a condition seen in two lanes contributes each lane once.
    """
    control_means = {}
    for stratum in sorted(set(strata)):
        total = np.zeros(sums.shape[1], dtype=np.float64)
        cells = 0
        for label in control_labels:
            row = group_index.get((label, stratum), -1)
            if row >= 0:
                total += sums[row]
                cells += counts[row]
        if cells > 0:
            control_means[stratum] = total / cells

    profiles, support, cell_counts = {}, {}, {}
    for label in sorted(set(labels)):
        effects, spanned, cells = [], [], 0
        for stratum in sorted(set(strata)):
            row = group_index.get((label, stratum), -1)
            if row >= 0 and counts[row] > 0:
                mean = sums[row] / counts[row]
                effects.append(np.log2(mean + 1.0) - np.log2(control_means[stratum] + 1.0))
                spanned.append(stratum)
                cells += int(counts[row])
        if effects:
            profiles[label] = np.mean(effects, axis=0)
            support[label] = spanned
            cell_counts[label] = cells
    return profiles, support, cell_counts


def prepare_data(geo_dir: Path) -> dict[str, np.ndarray]:
    """Rebuild the fourteen archive members from the verified GEO supplements."""
    config = load_config()
    paths, barcodes, annotations, identities = load_geo(geo_dir)
    matrix_path = paths["matrix.mtx.gz"]
    n_genes = len(annotations[0])
    label_to_components = config["label_to_components"]

    columns, labels, strata = select_cells(identities, barcodes, config)
    print("Pass 1 of 2: totalling cell libraries", flush=True)
    totals = library_totals(matrix_path, columns, len(barcodes))

    qc = config["qc"]
    passing = (totals >= qc["minimum_library"]) & (totals <= qc["maximum_library"])
    columns, labels, strata = columns[passing], labels[passing], strata[passing]
    totals = totals[passing].astype(np.float64)
    print(f"Library QC [{qc['minimum_library']}, {qc['maximum_library']}] kept "
          f"{len(labels)} of {len(passing)} cells", flush=True)

    control_labels = {label for label, comp in label_to_components.items() if not comp}
    controls = np.array([label in control_labels for label in labels])
    normalizer = float(np.median(totals[controls]))
    cell_scale = normalizer / totals
    n_controls = int(controls.sum())
    print(f"Controls: {n_controls} cells, median control library {normalizer:.2f}", flush=True)
    observed = {"cells": len(labels), "controls": n_controls, "normalizer": normalizer}
    if observed != EXPECTED_COHORT:
        raise ValueError(f"Cohort differs from the recorded run: {observed} != {EXPECTED_COHORT}")

    halves = assign_split_halves(labels, strata)

    group_keys = sorted(set(zip(labels, strata)))
    group_index = {key: row for row, key in enumerate(group_keys)}
    cell_group = np.array([group_index[key] for key in zip(labels, strata)], dtype=np.int32)
    counts_full = np.bincount(cell_group, minlength=len(group_keys))
    counts_half0 = np.bincount(cell_group[halves == 0], minlength=len(group_keys))
    counts_half1 = counts_full - counts_half0

    # Gene eligibility is judged on controls and single-target conditions only.
    reference_labels = [l for l in sorted(set(labels)) if len(label_to_components[l]) <= 1]
    reference_index = {label: row for row, label in enumerate(reference_labels)}
    cell_reference = np.array([reference_index.get(l, -1) for l in labels], dtype=np.int32)
    reference_counts = np.array([int((labels == l).sum()) for l in reference_labels], dtype=np.int64)

    print(f"Pass 2 of 2: accumulating {len(group_keys)} condition-stratum groups", flush=True)
    sum_full, sum_half0, detected, control_sum, control_log_sum, control_log_square = accumulate(
        matrix_path, columns, len(barcodes), n_genes, cell_group, len(group_keys), halves,
        cell_reference, len(reference_labels), controls, cell_scale)

    keep = eligible_genes(sum_full, detected, group_keys, reference_index, reference_counts)
    print(f"Eligible genes: {int(keep.sum())}", flush=True)
    kept_full = sum_full[:, keep]
    kept_half0 = sum_half0[:, keep]
    kept_half1 = kept_full - kept_half0
    del sum_full, sum_half0, detected

    profiles, support, cell_counts = condition_profiles(
        kept_full, counts_full, labels, strata, group_index, control_labels)
    half0, _, _ = condition_profiles(
        kept_half0, counts_half0, labels, strata, group_index, control_labels)
    half1, _, _ = condition_profiles(
        kept_half1, counts_half1, labels, strata, group_index, control_labels)

    eligible = {l for l in profiles if cell_counts[l] >= qc["minimum_cells"]}
    single_of = {label_to_components[l][0]: l for l in sorted(eligible)
                 if len(label_to_components[l]) == 1}
    targets = sorted(single_of)
    target_index = {target: i for i, target in enumerate(targets)}

    # A pair is only usable where it and both of its singles were measured in the same
    # strata; otherwise its effect and the additive baseline rest on different lanes.
    grouped: dict[tuple[str, str], list[str]] = {}
    for label in sorted(eligible):
        comp = label_to_components[label]
        if len(comp) != 2:
            continue
        first, second = comp
        if first not in target_index or second not in target_index:
            continue
        if support[label] != support[single_of[first]] or support[label] != support[single_of[second]]:
            continue
        grouped.setdefault((first, second), []).append(label)
    pair_keys = sorted(grouped)
    pair_groups = [grouped[key] for key in pair_keys]

    print(f"Built {len(targets)} singles, {len(pair_keys)} pairs, {int(keep.sum())} genes", flush=True)
    return {
        "singles": np.stack([profiles[single_of[t]] for t in targets]).astype(np.float64),
        "doubles": np.stack([np.mean([profiles[l] for l in g], axis=0)
                             for g in pair_groups]).astype(np.float64),
        "pairs": np.array([[target_index[a], target_index[b]] for a, b in pair_keys], dtype=np.int64),
        "control": np.log2(control_sum[keep] / n_controls + 1.0).astype(np.float64),
        # The control spread is a moment of the logged per-cell values, not the log of a
        # moment: taking it in linear space would report a different quantity.
        "control_sd": np.sqrt(np.maximum(
            control_log_square[keep] / n_controls
            - (control_log_sum[keep] / n_controls) ** 2, 0.0)).astype(np.float64),
        "targets": np.array(targets),
        "genes": annotations[0][keep],
        "gene_symbols": annotations[1][keep],
        "single_n_cells": np.array([cell_counts[single_of[t]] for t in targets], dtype=np.int32),
        "double_n_cells": np.array([sum(cell_counts[l] for l in g) for g in pair_groups],
                                   dtype=np.int32),
        "singles_half0": np.stack([half0[single_of[t]] for t in targets]).astype(np.float32),
        "singles_half1": np.stack([half1[single_of[t]] for t in targets]).astype(np.float32),
        "doubles_half0": np.stack([np.mean([half0[l] for l in g], axis=0)
                                   for g in pair_groups]).astype(np.float32),
        "doubles_half1": np.stack([np.mean([half1[l] for l in g], axis=0)
                                   for g in pair_groups]).astype(np.float32),
    }


def verify_pair_order(pairs: np.ndarray, release_dir: Path, manifest: dict) -> np.ndarray:
    """Check ordered target indices and return the frozen DEV row selection."""
    checkpoints = manifest["checkpoints"]
    full_shape = (checkpoints[FULL_CHECKPOINT]["n_train_pairs"], 2)
    if pairs.shape != full_shape or pairs.dtype.kind not in "iu":
        raise ValueError(f"Full-126 pair order requires an integer array of shape {full_shape}")
    dev_idx = np.array(json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["dev_idx"])
    matches = []
    for name, selected in ((FULL_CHECKPOINT, pairs), (DEV_CHECKPOINT, pairs[dev_idx])):
        payload = (release_dir / name).read_bytes()
        entry = checkpoints[name]
        if len(payload) != entry["file_bytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"Norman checkpoint hash or file size mismatch for {name}")
        with np.load(io.BytesIO(payload), allow_pickle=False) as state:
            matches.append(np.array_equal(selected, state["train_pairs"]))
        status = "match" if matches[-1] else "mismatch"
        print(f"Pair order {status} against {name} train_pairs ({len(selected)} rows)", flush=True)
    if not all(matches):
        raise ValueError("Computed Norman pair identities or order differ from checkpoint train_pairs")
    return dev_idx


def verify_release_order(arrays: dict[str, np.ndarray]) -> None:
    """Cross-check gene, target and pair order against the published Norman manifest.

    The manifest records the two label orders as digests rather than as lists, so this
    catches a reordering as well as a changed membership.
    """
    manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
    for field, labels in (("gene", arrays["genes"]), ("target", arrays["targets"])):
        joined = "\n".join(labels.tolist()).encode("utf-8")
        actual = hashlib.sha256(joined).hexdigest()
        if actual != manifest[f"{field}_order_sha256"]:
            raise ValueError(f"Computed {field} order ({len(labels)} labels, SHA-256 {actual}) "
                             "differs from the Norman release")
    print(f"Verified release order of {len(arrays['genes'])} eligible Ensembl genes "
          f"and {len(arrays['targets'])} targets", flush=True)
    verify_pair_order(arrays["pairs"], RELEASE_DIR, manifest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild norman_log2.npz from the filtered GSE133344 supplements.",
        epilog=f"Download the four GSE133344_filtered_* files from {GEO_URL} into a "
               "directory outside this checkout; the matrix alone is about 1.1 GB. All "
               "four are hash-pinned, and the rebuild is checked against the "
               "preregistered archive digest.",
    )
    parser.add_argument("--geo-dir", type=Path, required=True, help="directory with the four GEO .gz files")
    parser.add_argument("--output", type=Path, required=True, help="new path for norman_log2.npz")
    args = parser.parse_args()
    if args.geo_dir.resolve().is_relative_to(ROOT) or args.output.resolve().is_relative_to(ROOT):
        parser.error("GEO inputs and prepared outputs must be outside the checkout")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    arrays = prepare_data(args.geo_dir)
    verify_release_order(arrays)
    write_archive(args.output, arrays)

    actual = sha256_file(args.output)
    print(f"Prepared {args.output} ({args.output.stat().st_size} bytes, SHA-256 {actual})", flush=True)
    expected = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["files"]["norman_log2.npz"]
    if actual != expected:
        print(f"The prepared file differs from the preregistered SHA-256 {expected}.", file=sys.stderr)
        return 1
    print("Matched the preregistered SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
