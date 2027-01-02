# SPDX-License-Identifier: GPL-3.0-only
"""Fit Opal-Chem on the full NCI-ALMANAC benchmark and export the release checkpoint.

The upstream cache is not redistributed, so this reads it from a path you supply.
NCI-ALMANAC is US Government public domain and the exported file holds fitted
parameters only, which is what the repository ships for every other track.

    python tools/chem/build_release.py --cache /path/to/nci_almanac_top50_617.npz

Run it single-threaded (`OMP_NUM_THREADS=1`) to reproduce the recorded digest: a
threaded matrix product sums its partial results in completion order, which moves
the last bits of the fitted weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.chem import OpalChemSpline  # noqa: E402

N_DRUGS, N_CELLS = 50, 60
OUT_DIR = ROOT / "release-assets" / "chem"
WEIGHTS_NAME = "opal_v2_chem_weights.npz"
CACHE_SHA256 = "f6347c809be32daeb07bf2c094f6727d763fa6045328d8e07df1723f0650eed8"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True,
                        help="the preprocessed NCI-ALMANAC npz, not redistributed here")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="directory for the release export")
    args = parser.parse_args()

    if sha256_file(args.cache) != CACHE_SHA256:
        raise ValueError("NCI-ALMANAC cache SHA-256 does not match the release input")
    with np.load(args.cache, allow_pickle=False) as data:
        pairs = np.column_stack([data["dA"], data["dB"]])
        cells = data["cIdx"]
        singles = np.column_stack([data["gA"], data["gB"]])
        doses = np.column_stack([data["cA"], data["cB"]])
        expected, outcomes = data["exp_g"], data["y"]

    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(
        pairs, cells, singles, doses, expected, outcomes)
    state = model.state_dict()
    footprint = model.footprint()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    weights = args.out_dir / WEIGHTS_NAME
    with weights.open("wb") as handle:
        np.savez(handle, **state)

    # The fast path is what ships; record that it still matches the reference path.
    fast = model.predict(pairs, cells, singles, doses, expected)
    reference = model.predict(pairs, cells, singles, doses, expected, reference=True)
    manifest = {
        "model_name": "Opal-Chem",
        "sealed_entrant_id": "OpalV2PlusChem-Spline-Fast",
        "track": "chemical-combinations (external NCI-ALMANAC / comboFM, not an Opal-Bench track)",
        "license": "GPL-3.0-only",
        "upstream_data_redistributed": False,
        "cache_sha256": CACHE_SHA256,
        "fitted_on": {
            "rows": int(len(outcomes)),
            "drugs": N_DRUGS,
            "cells": N_CELLS,
            "observed_pairs": int(model.W_pair.shape[0]),
            "note": ("Every row of the benchmark, so this checkpoint is the released "
                     "predictor and not an evaluation artefact. The RMSE figures on the "
                     "model card come from the pre-registered cross-validated splits, "
                     "which hold out rows this fit has seen."),
        },
        "hyperparameters": {
            "lam_stage1": model.lam_stage1, "rank_svd": model.rank_svd,
            "rank_dd": model.rank_dd, "lam_dd": model.lam_dd, "tau_pair": model.tau_pair,
        },
        "deployment_footprint": footprint,
        "deployment_footprint_note": (
            "footprint() measures a float16 archive, which is the deployment size the "
            "model card and the sealed receipts quote. The file shipped here stores "
            "float64 so that a loaded model predicts bit-identically to the fit it came "
            "from; file_bytes is its real size. n_params, raw_bytes and index_bytes are "
            "fixed by the array layout and reproduce anywhere. gzip_bytes is whatever "
            "this machine's zlib produced and moves by a few bytes on another build, so "
            "it is a record rather than a guarantee."),
        "file_bytes": int(weights.stat().st_size),
        "in_sample_rmse": float(np.sqrt(np.mean((fast - outcomes) ** 2))),
        "fast_vs_reference_max_abs_diff": float(np.abs(fast - reference).max()),
        "arrays": {name: [str(value.dtype), list(value.shape)] for name, value in state.items()},
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sums = args.out_dir / "SHA256SUMS.txt"
    lines = [f"{sha256_file(args.out_dir / name)}  {name}" for name in sorted(("manifest.json", WEIGHTS_NAME))]
    # newline="\n" keeps the file readable by sha256sum --check when built on Windows.
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({"weights": WEIGHTS_NAME, "sha256": sha256_file(weights),
                      "file_bytes": int(weights.stat().st_size),
                      "deployment_footprint": footprint,
                      "fast_vs_reference": manifest["fast_vs_reference_max_abs_diff"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
