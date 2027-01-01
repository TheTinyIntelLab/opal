# SPDX-License-Identifier: GPL-3.0-only
"""Prepare the Norman expression arrays from the four filtered GEO supplements."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix


ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = ROOT / "release-assets" / "norman"
LOCK_PATH = Path(__file__).with_name("bench") / "PREREGISTRATION.sha256.json"
SPLITS_PATH = LOCK_PATH.with_name("splits.json")
FULL_CHECKPOINT = "opal_v2_norman_full126.npz"
DEV_CHECKPOINT = "opal_v2_norman_dev86.npz"
GEO_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/"
GEO_SHA256 = {
    "barcodes.tsv.gz": "49529cff274aada5757e0b5ce320133437282398a22af14afc314e16eecade66",
    "cell_identities.csv.gz": "daf30337e7f6f07096d57e0d81db784bef00c87bd1fc927f018792c2f7af81e4",
    "genes.tsv.gz": "0dcba3cf4f3095b3fc1fa31b402c562bca7eea8d7d9ffd753e7b446dc37b9e3d",
    "matrix.mtx.gz": "7af10888c29be7e5be0466af100dfd6c5f1bc87f6d7cbfcb48270248d3639120",
}
CONTROL_LIBRARY_SIZE = 14_048.0


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_geo(geo_dir: Path):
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
        barcodes = [line.rstrip("\n") for line in source]
    with gzip.open(paths["genes.tsv.gz"], "rt", encoding="utf-8") as source:
        annotations = np.array(list(csv.reader(source, delimiter="\t")))
    with gzip.open(paths["cell_identities.csv.gz"], "rt", encoding="utf-8", newline="") as source:
        identities = {row["cell_barcode"]: row for row in csv.DictReader(source)}

    # GEO's matrix lists features by cell, already grouped by cell column.
    # Reuse its indices as CSR rows of the transposed (cells-by-genes) matrix.
    print("Reading the GEO count matrix", flush=True)
    matrix = mmread(paths["matrix.mtx.gz"])
    n_genes, n_cells = matrix.shape
    if (n_genes, n_cells) != (len(annotations), len(barcodes)):
        raise ValueError("GEO matrix axes do not match the gene and barcode files")
    if np.any(matrix.col[1:] < matrix.col[:-1]):
        raise ValueError("GEO matrix coordinates must be sorted by cell column to build CSR rows")
    indptr = np.searchsorted(matrix.col, np.arange(n_cells + 1))
    counts = csr_matrix((matrix.data, matrix.row, indptr), shape=(n_cells, n_genes))
    return counts, annotations, [identities.get(barcode) for barcode in barcodes]


def guide_condition(label: str) -> tuple[str, ...]:
    # The first half describes the guide construct. Suffixes in the second
    # half distinguish guide versions, which are pooled by target condition.
    guides = label.split("__", 1)[0].split("_")
    return tuple(sorted({guide for guide in guides if not guide.startswith("NegCtrl")}))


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


def prepare_data(geo_dir: Path) -> dict[str, np.ndarray]:
    counts, annotations, identities = load_geo(geo_dir)
    libraries = np.asarray(counts.sum(axis=1)).ravel()
    conditions = defaultdict(list)
    strata = np.zeros(len(identities), dtype=np.int64)
    for i, row in enumerate(identities):
        if (
            row is not None
            and row["good_coverage"] == "True"
            and row["number_of_cells"] == "1"
            and 500 <= libraries[i] <= 20_000
        ):
            conditions[guide_condition(row["guide_identity"])].append(i)
            strata[i] = int(row["gemgroup"])

    n_cells = sum(map(len, conditions.values()))
    control_rows = conditions[()]
    n_controls = len(control_rows)
    median = np.median(libraries[control_rows])
    if (n_cells, n_controls, median) != (80_576, 8_019, CONTROL_LIBRARY_SIZE):
        raise ValueError(f"Unexpected GEO cohort: {n_cells} cells, {n_controls} controls, median {median}")

    singles = sorted(condition for condition in conditions if len(condition) == 1)
    doubles = sorted(
        condition for condition, rows in conditions.items() if len(condition) == 2 and len(rows) >= 50
    )
    if (len(singles), len(doubles)) != (105, 126):
        raise ValueError(f"Unexpected GEO conditions: {len(singles)} singles and {len(doubles)} pairs")
    targets = np.array([target for (target,) in singles])
    target_index = {target: i for i, target in enumerate(targets)}
    pairs = np.array([(target_index[a], target_index[b]) for a, b in doubles], dtype="<i8")
    manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
    verify_pair_order(pairs, RELEASE_DIR, manifest)
    single_n_cells = np.array([len(conditions[condition]) for condition in singles], dtype="<i8")
    print(f"Kept {n_cells} QC-passing cells, {n_controls} controls, {len(singles)} singles, "
          f"and {len(doubles)} pairs", flush=True)

    # The v1 preparation uses controls and singles for the output gene mask.
    # https://github.com/TheTinyIntelLab/opal/blob/055fe4c10582bf40b965dcbae15ee216753bf68f/src/data/prepare.py
    # A gene must meet both thresholds in the same condition. Keep GEO feature order.
    n_genes = counts.shape[1]
    eligible = np.zeros(n_genes, dtype=bool)
    effects = {}
    for condition in [(), *singles, *doubles]:
        rows = np.array(conditions[condition])
        normalized = counts[rows].multiply((CONTROL_LIBRARY_SIZE / libraries[rows])[:, None]).tocsr()
        if len(condition) < 2:
            mean = np.asarray(normalized.mean(axis=0)).ravel()
            detected = np.bincount(normalized.indices, minlength=n_genes)
            eligible |= (mean >= 0.1) & (detected / len(rows) >= 0.01)
        # Subtract the matched control within each GEO GEM group. Average the
        # effects equally across the groups in which the condition was observed.
        group_ids = strata[rows]
        group_profiles = {}
        for group_id in np.unique(group_ids):
            group_mean = np.asarray(normalized[group_ids == group_id].mean(axis=0)).ravel()
            group_profiles[group_id] = np.log2(group_mean + 1.0)
        if condition:
            effects[condition] = np.mean(
                [profile - control_by_group[group_id] for group_id, profile in group_profiles.items()],
                axis=0,
            )
        else:
            control_by_group = group_profiles
            control = np.log2(mean + 1.0)
            # The empirical Bayes models use the population standard
            # deviation of individual controls on the log2 expression scale.
            normalized.data = np.log2(normalized.data + 1.0)
            log_mean = np.asarray(normalized.mean(axis=0)).ravel()
            log_mean_square = np.asarray(normalized.power(2).mean(axis=0)).ravel()
            control_sd = np.sqrt(np.maximum(log_mean_square - log_mean**2, 0.0))

    genes, gene_symbols = (np.array(labels.tolist()) for labels in annotations[eligible].T)
    for labels, field in [(genes, "gene"), (targets, "target")]:
        actual = hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()
        if actual != manifest[f"{field}_order_sha256"]:
            raise ValueError(f"Computed {field} order ({len(labels)} labels, SHA-256 {actual}) "
                             "differs from the Norman release")
    print(f"Verified release order of {len(genes)} eligible Ensembl genes and {len(targets)} targets",
          flush=True)

    return {
        "singles": np.array([effects[c][eligible] for c in singles], dtype="<f8"),
        "doubles": np.array([effects[c][eligible] for c in doubles], dtype="<f8"),
        "pairs": pairs,
        "control": control[eligible].astype("<f8", copy=False),
        "control_sd": control_sd[eligible].astype("<f8", copy=False),
        "single_n_cells": single_n_cells,
        "targets": targets,
        "genes": genes,
        "gene_symbols": gene_symbols,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Download the four GSE133344_filtered_* files from {GEO_URL}. "
               "Keep the GEO files and generated NPZ outside the checkout. "
               "The command keeps the output and exits with status 1 if its digest differs from the lock.",
    )
    parser.add_argument("--geo-dir", type=Path, required=True, help="directory with the four GEO .gz files")
    parser.add_argument("--output", type=Path, required=True, help="new path for norman_log2.npz")
    args = parser.parse_args()
    if args.geo_dir.resolve().is_relative_to(ROOT) or args.output.resolve().is_relative_to(ROOT):
        parser.error("GEO inputs and prepared outputs must be outside the checkout")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    arrays = prepare_data(args.geo_dir)
    with args.output.open("xb") as output:
        np.savez_compressed(output, **arrays)
    actual = sha256_file(args.output)
    expected = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["files"]["norman_log2.npz"]
    print(f"Prepared {args.output} ({args.output.stat().st_size} bytes, SHA-256 {actual})", flush=True)
    if actual != expected:
        print(f"The prepared file differs from the preregistered SHA-256 {expected}.", file=sys.stderr)
        return 1
    print("Matched the preregistered SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
