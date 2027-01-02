# SPDX-License-Identifier: GPL-3.0-only
"""Prepare the Opal-Chem benchmark arrays from the public NCI-ALMANAC archive."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import zipfile
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RELEASE_DIR = ROOT / "release-assets" / "chem"
NCI_URL = "https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/338237347/NCI-ALMANAC"
NCI_ARCHIVE = "ComboDrugGrowth_Nov2017.zip"
NCI_CSV = "ComboDrugGrowth_Nov2017.csv"
NCI_SHA256 = {
    NCI_ARCHIVE: "69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100",
}
DOSE_KEY = ["CELLNAME", "NSC1", "CONC1", "NSC2", "CONC2"]


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_nci(nci_dir: Path) -> pd.DataFrame:
    for name, expected in NCI_SHA256.items():
        # Resolve before hashing: a link in an external directory can still point inside.
        path = (nci_dir / name).resolve()
        if path.is_relative_to(ROOT):
            raise ValueError(f"NCI input must resolve outside the checkout: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"NCI input SHA-256 mismatch for {path}: {actual} != {expected}")
        print(f"Verified {name} ({path.stat().st_size} bytes, SHA-256 {actual})", flush=True)

    columns = [*DOSE_KEY, "SCREENER", "STUDY", "VALID", "CONCUNIT1", "CONCUNIT2",
               "PERCENTGROWTH", "EXPECTEDGROWTH"]
    with ZipFile(nci_dir / NCI_ARCHIVE) as archive, archive.open(NCI_CSV) as source:
        raw = pd.read_csv(source, usecols=columns, low_memory=False)
    if len(raw) != 3_686_475:
        raise ValueError(f"Unexpected NCI-ALMANAC row count: {len(raw)}")
    return raw


def prepare_data(raw: pd.DataFrame, fitted_on: dict) -> dict[str, np.ndarray]:
    measured = raw["VALID"].eq("Y")
    pair_row = raw["NSC2"].notna()
    is_molar = raw["CONCUNIT1"].eq("M") & raw["CONC1"].gt(0)
    is_combination = (measured & pair_row & is_molar & raw["CONCUNIT2"].eq("M")
                      & raw["CONC2"].gt(0) & raw["EXPECTEDGROWTH"].notna())
    combinations = raw.loc[is_combination].copy()
    if len(combinations) != 2_871_444:
        raise ValueError(f"Unexpected NCI-ALMANAC combination count: {len(combinations)}")
    combinations["NSC2"] = combinations["NSC2"].astype("int64")

    # Rank drug IDs by their participation in raw combination rows. Build the
    # cache indices in numeric NSC order, then rank pairs by distinct dose rows.
    # Each ranking breaks equal counts by ascending NSC or ordered NSC pair.
    n_drugs, n_cells = fitted_on["drugs"], fitted_on["cells"]
    counts = pd.concat([combinations["NSC1"], combinations["NSC2"]]).value_counts(sort=False)
    drugs = np.sort(counts.sort_index().nlargest(n_drugs).index.to_numpy())
    combinations = combinations[combinations["NSC1"].isin(drugs)
                                & combinations["NSC2"].isin(drugs)].copy()
    swap = combinations["NSC1"] > combinations["NSC2"]
    for a, b in (("NSC1", "NSC2"), ("CONC1", "CONC2")):
        combinations.loc[swap, [a, b]] = combinations.loc[swap, [b, a]].to_numpy()

    pair_key = ["NSC1", "NSC2"]
    pair_counts = combinations.drop_duplicates(DOSE_KEY).groupby(pair_key, sort=True).size()
    pairs = pair_counts.nlargest(fitted_on["observed_pairs"]).index.to_frame(index=False)
    selected = combinations.merge(pairs, on=pair_key, validate="many_to_one")
    if len(selected) != 378_774:
        raise ValueError(f"Unexpected selected combination count: {len(selected)}")

    # Match each arm to its own monotherapy well before pooling replicates.
    # A study's monotherapy wells can be on a different plate from the pair.
    study_key = ["SCREENER", "STUDY", "CELLNAME"]
    mono_key = [*study_key, "NSC1", "CONC1"]
    singles = raw.loc[measured & ~pair_row & is_molar & raw["NSC1"].isin(drugs)]
    if len(singles) != 285_715:
        raise ValueError(f"Unexpected selected monotherapy count: {len(singles)}")
    single_growth = singles.set_index(mono_key, verify_integrity=True)["PERCENTGROWTH"]
    for arm, name in ((1, "gA"), (2, "gB")):
        lookup = pd.MultiIndex.from_frame(selected[[*study_key, f"NSC{arm}", f"CONC{arm}"]])
        selected[name] = single_growth.reindex(lookup).to_numpy()

    # Pool the assay's original expected growth and measured percent growth.
    # Grouping sorts the shared row axis lexicographically by DOSE_KEY.
    growth = ["gA", "gB", "EXPECTEDGROWTH", "PERCENTGROWTH"]
    groups = selected.groupby(DOSE_KEY, sort=True)
    replicate_counts = groups.size().value_counts().to_dict()
    if replicate_counts != {1: 346_734, 2: 16_020} or not np.isfinite(selected[growth]).all().all():
        raise ValueError(f"Unexpected replicate counts or missing growth values: {replicate_counts}")
    rows = groups[growth].mean().reset_index()
    cells, cell_index = np.unique(rows["CELLNAME"], return_inverse=True)
    drug_a = np.searchsorted(drugs, rows["NSC1"])
    drug_b = np.searchsorted(drugs, rows["NSC2"])
    pair_index = drug_a * n_drugs + drug_b
    observed = (len(rows), len(np.unique(np.concatenate([drug_a, drug_b]))), len(cells),
                len(np.unique(pair_index)), len(np.unique(pair_index * n_cells + cell_index)))
    expected = (fitted_on["rows"], n_drugs, n_cells, fitted_on["observed_pairs"], 36_632)
    if observed != expected:
        raise ValueError(f"Unexpected cohort (rows, drugs, cells, pairs, matrices): {observed} != {expected}")
    print(f"Kept {observed[0]} dose rows, {n_drugs} drugs, {n_cells} cells, "
          f"{observed[3]} pairs and {observed[4]} matrices", flush=True)

    # The historical archive stored the index columns as int32 and carried the two label
    # vectors last. Member order, these dtypes and the absence of compression are all part
    # of the bytes the locked digest covers, so none of them is free to change.
    return {
        "dA": drug_a.astype("<i4", copy=False),
        "dB": drug_b.astype("<i4", copy=False),
        "cIdx": cell_index.astype("<i4", copy=False),
        "gA": rows["gA"].to_numpy(dtype="<f8"),
        "gB": rows["gB"].to_numpy(dtype="<f8"),
        "cA": np.log10(rows["CONC1"].to_numpy(dtype="<f8")),
        "cB": np.log10(rows["CONC2"].to_numpy(dtype="<f8")),
        "exp_g": rows["EXPECTEDGROWTH"].to_numpy(dtype="<f8"),
        "y": rows["PERCENTGROWTH"].to_numpy(dtype="<f8"),
        "drugs": drugs.astype("<i8", copy=False),
        "cells": np.array(cells.tolist(), dtype=object),
    }


def write_archive(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write the prepared arrays exactly as the historical builder did.

    This is np.savez's own layout (uncompressed, one .npy member per array, written with
    force_zip64), with one addition: ZIP entries record the writer's operating system, and
    Python's zipfile takes that from sys.platform, 0 on Windows against 3 everywhere else.
    The locked archive was written on Linux, so an unpatched Windows run cannot reproduce
    its digest however correct the arrays are. Pinning the field to 3 makes the recorded
    digest reachable on every platform and changes nothing on the one that produced it.
    """
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, value in arrays.items():
            entry = zipfile.ZipInfo(name + ".npy")
            entry.create_system = 3
            with archive.open(entry, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=True)


def verify_cohort(arrays: dict[str, np.ndarray], manifest: dict) -> None:
    # The Chem manifest has no label hashes. The checkpoint gives the ordered
    # pair lookup, and its in-sample RMSE checks the features and cell indices.
    runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
    from opal.chem import OpalChemSpline, load_weights_export

    fitted_on = manifest["fitted_on"]
    n_drugs, n_cells = fitted_on["drugs"], fitted_on["cells"]
    state = load_weights_export(RELEASE_DIR / "opal_v2_chem_weights.npz")
    observed = np.unique(arrays["dA"] * n_drugs + arrays["dB"])
    pair_lut = np.full(n_drugs * n_drugs, -1, dtype="<i4")
    pair_lut[observed] = np.arange(len(observed))
    if not np.array_equal(pair_lut, state["pair_lut"]):
        raise ValueError("The recovered drug pair order differs from the Chem release")

    model = OpalChemSpline(n_drugs, n_cells).load_state_dict(state)
    pred = model.predict(
        np.column_stack([arrays["dA"], arrays["dB"]]), arrays["cIdx"],
        np.column_stack([arrays["gA"], arrays["gB"]]),
        np.column_stack([arrays["cA"], arrays["cB"]]), arrays["exp_g"],
    )
    rmse = np.sqrt(np.mean((pred - arrays["y"]) ** 2))
    if not np.isclose(rmse, manifest["in_sample_rmse"], rtol=0.0, atol=1e-10):
        raise ValueError(f"Chem release in-sample RMSE differs: {rmse} != {manifest['in_sample_rmse']}")
    print(f"Verified release pair order and in-sample RMSE ({rmse:.16g})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=f"Download {NCI_ARCHIVE} from {NCI_URL}. "
               "Keep the NCI archive and generated NPZ outside the checkout. "
               "The command keeps the output and exits with status 1 if its digest differs from the lock.",
    )
    parser.add_argument("--nci-dir", type=Path, required=True, help=f"directory with {NCI_ARCHIVE}")
    parser.add_argument("--output", type=Path, required=True, help="new path for nci_almanac_top50_617.npz")
    args = parser.parse_args()
    if args.nci_dir.resolve().is_relative_to(ROOT) or args.output.resolve().is_relative_to(ROOT):
        parser.error("NCI inputs and prepared outputs must be outside the checkout")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    raw = load_nci(args.nci_dir)
    manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
    arrays = prepare_data(raw, manifest["fitted_on"])
    verify_cohort(arrays, manifest)
    write_archive(args.output, arrays)
    actual = sha256_file(args.output)
    expected = manifest["cache_sha256"]
    print(f"Prepared {args.output} ({args.output.stat().st_size} bytes, SHA-256 {actual})", flush=True)
    if actual != expected:
        print(f"The prepared file differs from the locked SHA-256 {expected}.", file=sys.stderr)
        return 1
    print("Matched the locked SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
