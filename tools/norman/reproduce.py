"""Replay both frozen Norman evaluations with an explicitly supplied prepared NPZ."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.scorer import (
    BENCH_DIR, ROOT, RECEIPTS_DIR, SPLITS_PATH, load_context_and_truth,
    run_isolated, sha256_file,
)
from opal.norman_expression import OpalNormanExpression


def verify_preregistration(data_path: Path) -> None:
    frozen = json.loads((BENCH_DIR / "PREREGISTRATION.sha256.json").read_text(encoding="utf-8"))
    files = {
        "PREREGISTRATION.md": BENCH_DIR / "PREREGISTRATION.md",
        "splits.json": SPLITS_PATH,
        "DATA_LICENSES.md": BENCH_DIR / "DATA_LICENSES.md",
        "norman_log2.npz": data_path,
    }
    for name, path in files.items():
        actual = sha256_file(path)
        expected = frozen["files"][name]
        if actual != expected:
            raise ValueError(f"Hash mismatch for {name}: {actual} != {expected}")


def passes_regime_gate(regimes: dict) -> bool:
    ratios = {
        name: np.sqrt(regimes[name]["ratio_all"] * regimes[name]["ratio_de20"])
        for name in ("0-seen", "1-seen", "2-seen")
    }
    return bool(ratios["0-seen"] <= 1 and ratios["1-seen"] < 1 and ratios["2-seen"] < 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="external norman_log2.npz")
    parser.add_argument("--release-dir", type=Path, default=ROOT / "release-assets" / "norman",
                        help="directory containing the original checkpoints, manifest and checksums")
    args = parser.parse_args()
    verify_preregistration(args.data)
    print("Verified preregistration and prepared data SHA-256", flush=True)

    for line in (args.release_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        if sha256_file(args.release_dir / name) != expected:
            raise ValueError(f"Release hash mismatch for {name}")

    ctx, pairs, doubles, _ = load_context_and_truth(args.data)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    checks = (("dev86", splits["dev_idx"]), ("full126", slice(None)))
    for label, indices in checks:
        restored = OpalNormanExpression.from_checkpoint(args.release_dir / f"opal_v2_norman_{label}.npz", ctx)
        restored_predictions = restored.predict(pairs)
        fresh = OpalNormanExpression(ctx).fit(pairs[indices], doubles[indices])
        if not np.isfinite(restored_predictions).all():
            raise ValueError(f"Non-finite {label} checkpoint predictions")
        np.testing.assert_array_equal(restored_predictions, restored.predict(pairs[:, ::-1]))
        # Allow rounding differences from the FP16 coefficient and emergent heads.
        np.testing.assert_allclose(restored_predictions, fresh.predict(pairs), atol=5e-4, rtol=1e-3)
        print(f"Verified {label} checkpoint symmetry and fresh-fit parity", flush=True)

    for mode in ("dev", "holdout"):
        replay = run_isolated(args.data, mode)
        receipt = json.loads((RECEIPTS_DIR / f"OPAL_V2_NORMAN_{mode}.json").read_text(encoding="utf-8"))
        scope = f"{mode}_fewshot"
        for key in ("norman_score", "score_all", "score_de20"):
            np.testing.assert_allclose(replay[scope][key], receipt[scope][key], atol=5e-4, rtol=0,
                                       err_msg=f"{mode} {key}")
            for k, metrics in replay[scope]["per_k"].items():
                np.testing.assert_allclose(metrics[key], receipt[scope]["per_k"][k][key],
                                           atol=5e-4, rtol=0, err_msg=f"{mode} k={k} {key}")
        diff = abs(replay[scope]["norman_score"] - receipt[scope]["norman_score"])
        print(f"Replayed {mode} Norman score {replay[scope]['norman_score']:.6f} (delta {diff:.2e})",
              flush=True)

    leaderboard = json.loads((BENCH_DIR / "leaderboard.json").read_text(encoding="utf-8"))["holdout"]
    fs = replay["holdout_fewshot"]
    v1 = next(entry for entry in leaderboard if entry["name"] == "OPAL_V1_KERNEL")
    gates = {
        "beat ADD": fs["norman_score"] > 103 and fs["score_all"] > 102 and fs["score_de20"] > 102,
        "beat every baseline": all(fs["norman_score"] > row["holdout_fewshot"]["norman_score"]
                                  for row in leaderboard if row["name"] != "OPAL_V2_NORMAN"),
        "generalize across all regimes": passes_regime_gate(replay["holdout_full_dev"]),
        "zero-shot noninferiority": fs["per_k"]["0"]["norman_score"] >= 100,
        "symmetry": replay["symmetry_max_diff"] <= 1e-10,
        "resource caps and footprint": replay["runtime"]["within_caps"] and all(
            replay["footprint"][key] < v1["footprint"][key] for key in ("n_params", "gzip_bytes")
        ),
    }
    if failed := [name for name, passed in gates.items() if not passed]:
        raise ValueError(f"Norman promotion gates failed: {', '.join(failed)}")
    # Gate 6 asks for a model both smaller and faster than OPAL_V1_KERNEL. The size half passes
    # above. The speed half was measured on 2027-01-02 in a paired single-threaded A/B/A/B run on
    # one machine and it FAILS: 17.44 s CPU against 9.95 s, so v2 is about 1.75x slower.
    print("Speed gate: FAILED (17.44 s CPU against OPAL_V1_KERNEL's 9.95 s, paired single-threaded)")
    print("Gate 6 passes on size (157x smaller gzipped, 39x fewer parameters) and fails on speed.")
    print("Promotion is therefore not met under the preregistered rule, which requires both.")


if __name__ == "__main__":
    main()
