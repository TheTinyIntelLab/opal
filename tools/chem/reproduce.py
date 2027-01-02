# SPDX-License-Identifier: GPL-3.0-only
"""Replay the sealed chemical three-split evaluation from a prepared NCI-ALMANAC cache.

This replays the promoted model, OpalChemSpline, which is the one shipped in src/chem.py.
The receipt also records two Surface variants that were rejected and are not shipped, and a
corruption audit; neither is replayed here.
"""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[2]
CHEM_TOOLS_DIR = Path(__file__).resolve().parent
RECEIPT_PATH = ROOT / "docs" / "chem" / "receipts" / "results_chem_v5_surface.json"
PREREG_LOCK_PATH = CHEM_TOOLS_DIR / "PREREGISTRATION_CHEM_V5_SURFACE.sha256.json"
PREREG_MD_PATH = CHEM_TOOLS_DIR / "PREREGISTRATION_CHEM_V5_SURFACE.md"
BALANCED_SPLIT_LABEL = "nci_scenB_balanced_5fold"
SEALED_MODEL_KEY = "opal_v4_spline_fast"


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def sha_seed(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "little")


def build_three_splits(
    drug_a: np.ndarray,
    drug_b: np.ndarray,
    cell_index: np.ndarray,
    outcomes: np.ndarray,
    n_drugs: int,
    n_cells: int,
) -> list[tuple[str, list[tuple[np.ndarray, np.ndarray]], np.ndarray]]:
    """Construct the exact three pre-registered five-fold splits with leakage checks."""
    # Imported here, not at module scope: the package's inference path must stay free of
    # scikit-learn, and a test asserts that nothing has pulled it into sys.modules.
    from sklearn.model_selection import GroupKFold

    n_rows = len(outcomes)
    pair_id = drug_a * n_drugs + drug_b
    mat_id = pair_id * n_cells + cell_index

    splits_primary = list(GroupKFold(5).split(np.arange(n_rows), outcomes, groups=mat_id))

    unique_mats = np.unique(mat_id)
    permuted_mats = np.random.default_rng(sha_seed(BALANCED_SPLIT_LABEL)).permutation(unique_mats)
    mat_folds = np.array_split(permuted_mats, 5)
    splits_balanced = []
    for fold_mats in mat_folds:
        test_mask = np.isin(mat_id, fold_mats)
        splits_balanced.append((np.where(~test_mask)[0], np.where(test_mask)[0]))

    splits_unseen_pair = list(GroupKFold(5).split(np.arange(n_rows), outcomes, groups=pair_id))

    bundle = [
        ("scenario_B_primary_GroupKFold_mat_id", splits_primary, mat_id),
        ("scenario_B_secondary_balanced_unseen_matrix", splits_balanced, mat_id),
        ("scenario_C_unseen_pair", splits_unseen_pair, pair_id),
    ]
    for name, folds, groups in bundle:
        for fold_idx, (tr, te) in enumerate(folds):
            if set(groups[tr].tolist()) & set(groups[te].tolist()):
                raise ValueError(f"Group leakage detected in {name} fold {fold_idx}")
    return bundle


def verify_preregistration_and_release(data_path: Path, release_dir: Path) -> dict:
    lock = json.loads(PREREG_LOCK_PATH.read_text(encoding="utf-8"))
    actual_prereg = sha256_file(PREREG_MD_PATH)
    if actual_prereg != lock["sha256"]:
        raise ValueError(f"Preregistration SHA-256 mismatch: {actual_prereg} != {lock['sha256']}")

    for line in (release_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        actual = sha256_file(release_dir / name)
        if actual != expected:
            raise ValueError(f"Release hash mismatch for {name}: {actual} != {expected}")

    manifest = json.loads((release_dir / "manifest.json").read_text(encoding="utf-8"))
    actual_cache = sha256_file(data_path)
    if actual_cache != manifest["cache_sha256"]:
        raise ValueError(
            f"Prepared cache SHA-256 mismatch: {actual_cache} != {manifest['cache_sha256']}"
        )
    return manifest


def verify_checkpoint(data: dict[str, np.ndarray], release_dir: Path, manifest: dict) -> None:
    from opal.chem import OpalChemSpline, load_weights_export

    n_drugs = len(data["drugs"])
    n_cells = len(data["cells"])
    pairs = np.column_stack([data["dA"], data["dB"]])
    singles = np.column_stack([data["gA"], data["gB"]])
    doses = np.column_stack([data["cA"], data["cB"]])
    expected = data["exp_g"]
    outcomes = data["y"]

    state = load_weights_export(release_dir / "opal_v2_chem_weights.npz")
    restored = OpalChemSpline(n_drugs, n_cells).load_state_dict(state)
    pred = restored.predict(pairs, data["cIdx"], singles, doses, expected)
    pred_swapped = restored.predict(pairs[:, ::-1], data["cIdx"], singles[:, ::-1], doses[:, ::-1], expected)
    pred_ref = restored.predict(pairs, data["cIdx"], singles, doses, expected, reference=True)

    sym_err = float(np.max(np.abs(pred - pred_swapped)))
    ref_err = float(np.max(np.abs(pred - pred_ref)))
    if sym_err > 1e-12:
        raise ValueError(f"Checkpoint symmetry error too large: {sym_err}")
    if ref_err > 1e-12:
        raise ValueError(f"Checkpoint fast vs reference diff too large: {ref_err}")

    rmse = float(np.sqrt(np.mean((pred - outcomes) ** 2)))
    if not np.isclose(rmse, manifest["in_sample_rmse"], rtol=0.0, atol=1e-10):
        raise ValueError(f"Checkpoint in-sample RMSE mismatch: {rmse} != {manifest['in_sample_rmse']}")
    print(
        f"Verified release checkpoint (in-sample RMSE {rmse:.6f}, "
        f"symmetry {sym_err:.2e}, fast-vs-ref {ref_err:.2e})",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="external nci_almanac_top50_617.npz")
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=ROOT / "release-assets" / "chem",
        help="directory containing the shipped chemical checkpoint, manifest and checksums",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-9,
        help="absolute tolerance for fold metric parity against the sealed receipt",
    )
    args = parser.parse_args()

    runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
    from opal.chem import OpalChemSpline

    manifest = verify_preregistration_and_release(args.data, args.release_dir)
    print("Verified preregistration, release checksums, and prepared cache SHA-256", flush=True)

    with np.load(args.data, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}

    verify_checkpoint(data, args.release_dir, manifest)

    n_drugs = len(data["drugs"])
    n_cells = len(data["cells"])
    pairs = np.column_stack([data["dA"], data["dB"]])
    singles = np.column_stack([data["gA"], data["gB"]])
    doses = np.column_stack([data["cA"], data["cB"]])
    cells = data["cIdx"]
    expected = data["exp_g"]
    outcomes = data["y"]

    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    if receipt["preregistration_sha256"] != sha256_file(PREREG_MD_PATH):
        raise ValueError("Receipt preregistration SHA-256 does not match locked preregistration")

    split_bundle = build_three_splits(data["dA"], data["dB"], cells, outcomes, n_drugs, n_cells)
    print("Verified zero group leakage across all 3 splits x 5 folds", flush=True)

    for split_name, folds, _ in split_bundle:
        recorded = receipt[split_name][SEALED_MODEL_KEY]
        fold_metrics = []
        max_sym = 0.0
        max_deltas = {"rmse": 0.0, "pearson_r": 0.0, "spearman_r": 0.0, "synergy_pearson_r": 0.0}
        for fold_idx, (tr, te) in enumerate(folds):
            model = OpalChemSpline(n_drugs, n_cells).fit(
                pairs[tr], cells[tr], singles[tr], doses[tr], expected[tr], outcomes[tr]
            )
            pred = model.predict(pairs[te], cells[te], singles[te], doses[te], expected[te])
            pred_sw = model.predict(
                pairs[te, ::-1], cells[te], singles[te, ::-1], doses[te, ::-1], expected[te]
            )
            max_sym = max(max_sym, float(np.max(np.abs(pred - pred_sw))))
            yt, et = outcomes[te], expected[te]
            metrics = {
                "rmse": float(np.sqrt(np.mean((yt - pred) ** 2))),
                "pearson_r": float(pearsonr(yt, pred)[0]),
                "spearman_r": float(spearmanr(yt, pred)[0]),
                "synergy_pearson_r": float(pearsonr(et - yt, et - pred)[0]),
            }
            fold_metrics.append(metrics)
            ref_fold = recorded["folds"][fold_idx]
            for metric_name, value in metrics.items():
                delta = abs(value - ref_fold[metric_name])
                max_deltas[metric_name] = max(max_deltas[metric_name], delta)
                if delta > args.atol:
                    raise ValueError(
                        f"{split_name} fold {fold_idx} {metric_name} mismatch: "
                        f"{value} != {ref_fold[metric_name]} (delta {delta:.2e} > {args.atol:.2e})"
                    )
        if max_sym > 1e-12:
            raise ValueError(f"{split_name} symmetry error too large: {max_sym}")
        mean_rmse = float(np.mean([m["rmse"] for m in fold_metrics]))
        mean_r = float(np.mean([m["pearson_r"] for m in fold_metrics]))
        mean_rho = float(np.mean([m["spearman_r"] for m in fold_metrics]))
        mean_sr = float(np.mean([m["synergy_pearson_r"] for m in fold_metrics]))
        print(
            f"Replayed {split_name}: RMSE={mean_rmse:.6f} (max delta {max_deltas['rmse']:.2e}), "
            f"r={mean_r:.6f}, rho={mean_rho:.6f}, syn_r={mean_sr:.6f}, sym={max_sym:.2e}",
            flush=True,
        )

    print("All 3 splits x 5 folds matched the sealed receipt within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
