# SPDX-License-Identifier: GPL-3.0-only
"""Recover the Ahlmann-Eltze Panel B comparison inputs from the study's public source data.

The locked Norman preregistration names exact_5splits.json as the Bench B split
definition, but that file was never shipped. It is derived here from the study's own
source data, source_data/perturbation_prediction.xlsx in the MIT-licensed repository
https://github.com/const-ae/linear_perturbation_prediction-Paper (commit 57898b8d,
"Export source data for figures"). The same sheet, Panel A, holds the per-pair L2 of
every comparator the study evaluated on the Norman double perturbations, so the quoted
comparison values can be recomputed rather than transcribed.
"""

import argparse
import hashlib
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SHIPPED_SPLITS = Path(__file__).resolve().parent / "exact_5splits.json"
SOURCE_URL = ("https://github.com/const-ae/linear_perturbation_prediction-Paper/raw/main/"
              "source_data/perturbation_prediction.xlsx")
SOURCE_SHA256 = "e097df99adf72d983c63c4e9293c1abf8d10bff2a06c752a1a20644e95b9d591"
SHIPPED_SPLITS_SHA256 = "268c221208ace15b32159866454b11b6f7d6068d5a04db62e2a0a43d67f8a694"
PANEL = "Panel A"
COLUMNS = ("dataset_name", "seed", "method", "perturbation", "train", "r2", "r2_delta", "l2")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# Quoted rows of Table 3 in the paper and of the quoted Panel B table in the Norman
# research record, as mean L2 over the 310 published pair-evaluations.
QUOTED_L2 = {
    "additive_model": 2.7658,
    "geneformer": 3.4785,
    "gears": 4.0956,
    "scbert": 4.2793,
    "uce": 4.2794,
    "scgpt": 4.6159,
    "scfoundation": 4.7216,
    "cpa": 12.2047,
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def outside_checkout(path: Path, what: str) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT):
        raise ValueError(f"{what} must resolve outside the checkout: {resolved}")
    return resolved


def column_index(ref: str) -> int:
    index = 0
    for char in ref:
        if not char.isalpha():
            break
        index = index * 26 + (ord(char.upper()) - ord("A") + 1)
    return index - 1


def read_sheet(path: Path, sheet: str) -> list[list[str]]:
    """Read one worksheet, placing each cell by its reference so blank cells stay blank."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in item.iter(f"{{{NS['m']}}}t")))
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        for entry in workbook.find("m:sheets", NS):
            if entry.attrib["name"] != sheet:
                continue
            target = targets[entry.attrib[REL]].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            rows = []
            for row in ET.fromstring(archive.read(target)).iter(f"{{{NS['m']}}}row"):
                cells = {}
                for cell in row.findall("m:c", NS):
                    value = cell.find("m:v", NS)
                    kind = cell.attrib.get("t")
                    if value is None:
                        inline = cell.find("m:is", NS)
                        text = "" if inline is None else "".join(
                            t.text or "" for t in inline.iter(f"{{{NS['m']}}}t"))
                    elif kind == "s":
                        text = shared[int(value.text)]
                    else:
                        text = value.text or ""
                    cells[column_index(cell.attrib["r"])] = text
                rows.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
            return rows
    raise ValueError(f"{path} has no worksheet named {sheet}")


def panel_a(path: Path) -> list[dict[str, str]]:
    rows = read_sheet(path, PANEL)
    header = rows[0]
    missing = [name for name in COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{PANEL} lacks columns {missing}")
    index = {name: header.index(name) for name in COLUMNS}
    return [{name: row[i] if i < len(row) else "" for name, i in index.items()} for row in rows[1:]]


def recover_splits(records: list[dict[str, str]]) -> dict:
    """Group the held-out doubles by seed and by test/val, as the research run did."""
    splits: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for record in records:
        splits[int(record["seed"])][record["train"]].add(record["perturbation"])
    return {str(seed): {part: sorted(names) for part, names in parts.items()}
            for seed, parts in splits.items()}


def splits_bytes(splits: dict) -> bytes:
    return json.dumps(splits, indent=2).encode("utf-8")


def quoted_means(records: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    values: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
    for record in records:
        r2_delta = None
        try:
            r2_delta = float(record["r2_delta"])
        except ValueError:
            pass
        values[record["method"]].append((float(record["l2"]), r2_delta))
    summary = {}
    for method, rows in values.items():
        deltas = [d for _, d in rows if d is not None]
        summary[method] = {
            "n": len(rows),
            "l2_mean": float(np.mean([v for v, _ in rows])),
            "r2_delta_mean": float(np.mean(deltas)) if deltas else None,
        }
    return summary


def pair_lookup(data: Path) -> dict[str, int]:
    """Map both orientations of every prepared pair name to its pair index."""
    with np.load(data, allow_pickle=False) as archive:
        targets = [str(t) for t in archive["targets"]]
        pairs = archive["pairs"]
    lookup = {}
    for i, (a, b) in enumerate(pairs):
        lookup[f"{targets[a]}+{targets[b]}"] = i
        lookup[f"{targets[b]}+{targets[a]}"] = i
    return lookup


def matched_means(records: list[dict[str, str]], splits: dict, data: Path) -> dict:
    """Average each method's L2 over the rows the matched evaluation scores.

    The evaluation selects, in each split, the distinct prepared pairs named by
    the held-out test and val entries, so a pair listed in both orientations
    counts once. Rows are keyed by split and pair index to follow that rule.
    """
    lookup = pair_lookup(data)
    selected = []
    for seed in sorted(splits, key=int):
        held = set(splits[seed].get("test", [])) | set(splits[seed].get("val", []))
        selected.extend((int(seed), i) for i in sorted({lookup[p] for p in held if p in lookup}))
    rows: dict[tuple[int, int], dict[str, float]] = defaultdict(dict)
    for record in records:
        if record["perturbation"] in lookup:
            rows[(int(record["seed"]), lookup[record["perturbation"]])][record["method"]] = float(record["l2"])
    methods = sorted({record["method"] for record in records})
    missing = [key for key in selected if any(m not in rows.get(key, {}) for m in methods)]
    if missing:
        raise ValueError(f"{len(missing)} evaluated pair rows are absent from {PANEL}")
    return {
        "n": len(selected),
        "means": {m: float(np.mean([rows[key][m] for key in selected])) for m in methods},
    }


def matched_pairs(splits: dict, data: Path) -> dict:
    known = pair_lookup(data)
    report = {"per_split": {}, "held_total": 0, "matched_total": 0}
    for seed in sorted(splits, key=int):
        held = sorted(set(splits[seed].get("test", [])) | set(splits[seed].get("val", [])))
        unmatched = [name for name in held if name not in known]
        report["per_split"][seed] = {
            "held": len(held),
            "matched": len(held) - len(unmatched),
            "unmatched": unmatched,
        }
        report["held_total"] += len(held)
        report["matched_total"] += len(held) - len(unmatched)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Download {SOURCE_URL} into a directory outside the checkout.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source-data", type=Path, required=True,
                        help="perturbation_prediction.xlsx from the study's source data")
    parser.add_argument("--data", type=Path,
                        help="optional prepared norman_log2.npz, to list the matched pairs")
    parser.add_argument("--write-splits", type=Path,
                        help="optional path outside the checkout for the recovered splits")
    args = parser.parse_args()

    source = outside_checkout(args.source_data, "source data")
    actual = sha256_file(source)
    if actual != SOURCE_SHA256:
        raise ValueError(f"source data SHA-256 mismatch for {source}: {actual} != {SOURCE_SHA256}")
    print(f"Verified {source.name} ({source.stat().st_size} bytes, SHA-256 {actual})")

    records = panel_a(source)
    splits = recover_splits(records)
    payload = splits_bytes(splits)
    digest = hashlib.sha256(payload).hexdigest()
    failures = []

    shipped = sha256_file(SHIPPED_SPLITS)
    status = "matches" if digest == shipped == SHIPPED_SPLITS_SHA256 else "DIFFERS from"
    print(f"Recovered exact_5splits.json SHA-256 {digest}, {status} the shipped "
          f"{SHIPPED_SPLITS.relative_to(ROOT)} ({shipped})")
    if status != "matches":
        failures.append("recovered splits differ from the shipped exact_5splits.json")
    for seed in sorted(splits, key=int):
        print(f"  split {seed}: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(splits[seed].items())))

    if args.write_splits is not None:
        out = outside_checkout(args.write_splits, "split output")
        with out.open("xb") as target:
            target.write(payload)
        print(f"Wrote {out}")

    print(f"{PANEL}: mean over the held-out double perturbations (test and val, five splits)")
    means = quoted_means(records)
    for method, row in sorted(means.items(), key=lambda item: item[1]["l2_mean"]):
        r2d = "n/a" if row["r2_delta_mean"] is None else f"{row['r2_delta_mean']:.4f}"
        note = ""
        if method in QUOTED_L2:
            quoted = QUOTED_L2[method]
            ok = f"{row['l2_mean']:.4f}" == f"{quoted:.4f}"
            note = f"  quoted {quoted:.4f} {'matches' if ok else 'DIFFERS'}"
            if not ok:
                failures.append(f"{method}: recomputed {row['l2_mean']:.4f} != quoted {quoted:.4f}")
        print(f"  {method:16s} n={row['n']:3d} mean L2={row['l2_mean']:.4f} r2_delta={r2d}{note}")
    for method in QUOTED_L2:
        if method not in means:
            failures.append(f"{method} is absent from {PANEL}")

    if args.data is not None:
        data = outside_checkout(args.data, "prepared data")
        report = matched_pairs(splits, data)
        print(f"Matched pairs against {data.name} (SHA-256 {sha256_file(data)}): "
              f"{report['matched_total']} of {report['held_total']}")
        for seed, row in report["per_split"].items():
            print(f"  split {seed}: {row['matched']} of {row['held']} matched; "
                  f"unmatched {', '.join(row['unmatched']) or 'none'}")

        matched = matched_means(records, splits, data)
        print(f"{PANEL}: mean over the {matched['n']} matched pair-evaluations the evaluation scores")
        for method, value in sorted(matched["means"].items(), key=lambda item: item[1]):
            print(f"  {method:16s} n={matched['n']:3d} mean L2={value:.4f}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("All recovered values agree with the shipped splits and the quoted comparison.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
