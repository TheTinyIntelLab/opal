# SPDX-License-Identifier: GPL-3.0-only
"""Replay the sealed growth folds and fit G2-A deployment checkpoints."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.growth import OpalGrowthCoComplex, OpalGrowthColdStartPPI, growth_ppi_features  # noqa: E402

SOURCE = "https://github.com/ma-compbio/DANGO/blob/8104e37f8d5566b830f463b667271612ad39743a/data/AdditionalDataS1.tsv"
SCREEN_SHA256 = "c82b60f98590071fcb07b74b672958a5863b58e03b78631e6235cb664ee82afb"
PPI_SHA256 = {
    "yeast_string_genes.txt": "05e4968043601583ecad502bb95fcc46a1ec3bf89f4cba333a051302b759cab7",
    "yeast_string_experimental_adjacency.txt": "158179b4ea657d4a980ee01ba097db8fe4f087a901161d7ad2aad6d846461b10",
    "yeast_string_database_adjacency.txt": "352ddec5efb901decdfb05be676c80fede17b2c51429d026b6919382ff109004",
    "yeast_string_coexpression_adjacency.txt": "124cee77928139b31f0dce33be064967f91bbf6bfe6651adcad0f8a9ff6d6538",
    "yeast_string_neighborhood_adjacency.txt": "89b37352e7c3ed151f9536a46966d6b1d4274d25bb846f5f482cc63e299d2019",
    "yeast_string_fusion_adjacency.txt": "7dd7772713b8968f39cbf9e157ec450e26be16cd966ad010f81cddfde5d4f6e1",
    "yeast_string_cooccurence_adjacency.txt": "19f0da3786ee83d18b32bf03123721e6c6604e015e0e239fd67b86f7cfa7d472",
}
RECEIPT = ROOT / "docs/growth/receipts/results_growth_v3_frontier.json"
VARIANTS = {
    "full": ("opal-growth-full.npz", "opal_v3_cocomplex_full"),
    "compact-r64": ("opal-growth-compact-r64.npz", "opal_v3_compact_r64"),
    "tiny-r32": ("opal-growth-tiny-r32.npz", "opal_v3_tiny_r32"),
}


def load_screen(path):
    """Load the exact DANGO input and derive its lexically sorted strain axes."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCREEN_SHA256:
        raise ValueError("Kuzmin input SHA-256 does not match the pinned DANGO file")
    strain_cols = ["Query strain ID", "Array strain ID"]
    singles_cols = ["Query single/double mutant fitness", "Array single mutant fitness"]
    outcome_col = "Combined mutant fitness"
    numeric_cols = [*singles_cols, outcome_col, "Raw genetic interaction score (epsilon)", "P-value"]
    table = pd.read_csv(path, sep="\t", usecols=[*strain_cols, *numeric_cols, "Combined mutant type"])
    digenic = table[table["Combined mutant type"] == "digenic"].dropna(subset=numeric_cols)
    if len(digenic) != 407_046 or digenic.duplicated(strain_cols).any():
        raise ValueError("unexpected Kuzmin digenic row count or repeated strain pair")
    strains = [pd.Categorical(digenic[column]) for column in strain_cols]
    pairs = np.column_stack([axis.codes for axis in strains])
    return pairs, digenic[singles_cols].to_numpy(), digenic[outcome_col].to_numpy(), tuple(
        axis.categories for axis in strains
    )


def replay_cold_start(directory, pairs, singles, outcomes, axes, sealed_rmse):
    for filename, digest in PPI_SHA256.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"STRING input SHA-256 mismatch: {filename}")
    gene_list = (directory / "yeast_string_genes.txt").read_text(encoding="utf-8").splitlines()
    genes = {line.split()[0]: i for i, line in enumerate(gene_list)}
    query_genes = np.array([genes.get(s.split("_")[0].replace("+YDL227C", "").replace("YDL227C+", ""), -1)
                            for s in axes[0]])
    array_genes = np.array([genes.get(s.split("_")[0], -1) for s in axes[1]])
    networks = []
    for filename in PPI_SHA256:
        if filename.endswith("_adjacency.txt"):
            edges = np.loadtxt(directory / filename)
            u, v = edges[:, :2].astype(np.intp).T - 1
            # DANGO already includes both directions for each edge.
            networks.append(csr_matrix((edges[:, 2], (u, v)), shape=(len(genes), len(genes))))
    features, similarity = growth_ppi_features(networks, query_genes, array_genes)
    seed = int.from_bytes(hashlib.sha256(b"kuzmin_g2b_5fold").digest()[:4], "little")
    rmse = []
    for holdout in np.array_split(np.random.default_rng(seed).permutation(len(query_genes)), 5):
        test = np.isin(pairs[:, 0], holdout)
        train = ~test
        model = OpalGrowthColdStartPPI(features, similarity).fit(pairs[train], singles[train], outcomes[train])
        prediction = model.predict(pairs[test], singles[test])
        rmse.append(np.sqrt(np.mean((prediction - outcomes[test]) ** 2)))
    delta = float(np.max(np.abs(np.subtract(rmse, sealed_rmse))))
    if delta > 1e-12:
        raise ValueError("cold-start model did not reproduce the sealed G2-B fold RMSE")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True, help="the pinned DANGO AdditionalDataS1.tsv")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the new release exports")
    parser.add_argument("--ppi-dir", type=Path, help="pinned DANGO yeast_network directory for the optional G2-B replay")
    args = parser.parse_args()

    pairs, singles, outcomes, axes = load_screen(args.screen)
    n_query, n_array = map(len, axes)
    sealed = json.loads(RECEIPT.read_text(encoding="utf-8"))
    seed = int.from_bytes(hashlib.sha256(b"kuzmin_g2a_5fold").digest()[:4], "little")
    folds = np.array_split(np.random.default_rng(seed).permutation(len(pairs)), 5)
    max_delta = {}
    for variant, (_, entrant) in VARIANTS.items():
        rmse = []
        for index, test in enumerate(folds):
            train = np.concatenate([fold for i, fold in enumerate(folds) if i != index])
            model = OpalGrowthCoComplex(n_query, n_array, variant=variant).fit(
                pairs[train], singles[train], outcomes[train]
            )
            prediction = model.predict(pairs[test], singles[test])
            rmse.append(np.sqrt(np.mean((prediction - outcomes[test]) ** 2)))
        expected = sealed["G2A_unseen_pair"][entrant]["per_fold_rmse"]
        max_delta[variant] = float(np.max(np.abs(np.subtract(rmse, expected))))
        if max_delta[variant] > 1e-12:
            raise ValueError(f"{variant} did not reproduce the sealed G2-A fold RMSE")

    if args.ppi_dir is not None:
        expected = sealed["G2B_coldstart_ppi"]["opal_v3_coldstart_ppi"]["per_fold_rmse"]
        cold_start_delta = replay_cold_start(args.ppi_dir, pairs, singles, outcomes, axes, expected)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    variants = {}
    for variant, (filename, _) in VARIANTS.items():
        model = OpalGrowthCoComplex(n_query, n_array, variant=variant).fit(pairs, singles, outcomes)
        path = args.out_dir / filename
        np.savez_compressed(path, **model.state_dict())
        with np.load(path, allow_pickle=False) as state:
            restored = OpalGrowthCoComplex(n_query, n_array, variant=variant).load_state_dict(state)
        np.testing.assert_array_equal(restored.predict(pairs, singles), model.predict(pairs, singles))
        variants[variant] = {
            "file": filename,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "file_bytes": path.stat().st_size,
            "n_params": model.footprint()["n_params"],
            "sealed_fold_rmse_max_abs_delta": max_delta[variant],
        }
    manifest = {
        "model_name": "Opal-Growth",
        "license": "GPL-3.0-only",
        "source": SOURCE,
        "screen_sha256": SCREEN_SHA256,
        "training_rows": len(pairs),
        "fit_scope": "All clean digenic rows. Use for inference, never as held-out evaluation weights.",
        "strain_index": {
            label: {"count": len(axis), "order_sha256": hashlib.sha256("\n".join(axis).encode()).hexdigest()}
            for label, axis in zip(("query", "array"), axes)
        },
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "variants": variants,
    }
    if args.ppi_dir is not None:
        manifest["cold_start_replay"] = {
            "network_sha256": PPI_SHA256,
            "sealed_fold_rmse_max_abs_delta": cold_start_delta,
        }
    (args.out_dir / "manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    )

    # Checksums beside the assets, so a download can be verified without this checkout.
    names = sorted(["manifest.json"] + [entry["file"] for entry in variants.values()])
    sums = [f"{hashlib.sha256((args.out_dir / name).read_bytes()).hexdigest()}  {name}" for name in names]
    (args.out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sums) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps(variants, indent=2))


if __name__ == "__main__":
    main()
