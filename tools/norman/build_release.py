"""Build final unified leaderboard (12 entrants) and frozen Opal v2 Norman release artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.scorer import HistoricalNorman, RECEIPTS_DIR, SPLITS_PATH, load_context_and_truth, sha256_file
from reproduce import verify_preregistration


def build_leaderboard(out_dir: Path):
    entrants = [
        "ADD", "MID", "ZERO", "TRAIN_MEAN", "MAX_ABS",
        "SINGLES_RIDGE", "PCA_LINEAR_RIDGE", "OPAL_V1_KERNEL",
        "SCLAMBDA_LATENT_CPU", "GEARS_LITE_CPU", "CPA_BIOLORD_CPU",
        "OPAL_V2_NORMAN",
    ]
    hold_rows = []
    dev_rows = []
    for name in entrants:
        rh = json.loads((RECEIPTS_DIR / f"{name}_holdout.json").read_text(encoding="utf-8"))
        rd = json.loads((RECEIPTS_DIR / f"{name}_dev.json").read_text(encoding="utf-8"))
        rh["receipt_sha256"] = sha256_file(RECEIPTS_DIR / f"{name}_holdout.json")
        rd["receipt_sha256"] = sha256_file(RECEIPTS_DIR / f"{name}_dev.json")
        hold_rows.append(rh)
        dev_rows.append(rd)

    hold_rows.sort(key=lambda r: -r["holdout_fewshot"]["norman_score"])
    dev_rows.sort(key=lambda r: -r["dev_fewshot"]["norman_score"])

    lines = [
        "# norman-expression Benchmark Track — Final Sealed Leaderboard",
        "",
        "Anchor: ADD (s_a + s_b) = 100.000. Higher is better. Norman_Score = 100 / sqrt(Ratio_all * Ratio_de20) over k in {0, 5, 10, 20, 50}.",
        "All entrants scored in isolated single-thread subprocesses (CAP_CPU=600s, CAP_RAM=8GB).",
        "",
        "## Sealed Holdout Leaderboard (40 pairs: 8 0-seen, 20 1-seen, 12 2-seen)",
        "",
        "| Rank | Entrant | Sealed Norman | Score All | Score DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | r_all | r_de20 | 0-seen (all/de20) | 1-seen (all/de20) | 2-seen (all/de20) | Full LOCO (all/de20) | Params | Gzip (KB) | CPU (s) | RAM (MB) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(hold_rows, 1):
        fs = r["holdout_fewshot"]
        pk = fs["per_k"]
        h0 = r["holdout_full_dev"]["0-seen"]
        h1 = r["holdout_full_dev"]["1-seen"]
        h2 = r["holdout_full_dev"]["2-seen"]
        lo = r["full_loco"]
        fp = r["footprint"]
        rt = r["runtime"]
        nm = f"**{r['name']}**" if r["name"] == "OPAL_V2_NORMAN" else r["name"]
        lines.append(
            f"| {rank} | {nm} | **{fs['norman_score']:.3f}** | {fs['score_all']:.3f} | {fs['score_de20']:.3f} | "
            f"{pk['0']['norman_score']:.2f} | {pk['5']['norman_score']:.2f} | {pk['10']['norman_score']:.2f} | "
            f"{pk['20']['norman_score']:.2f} | {pk['50']['norman_score']:.2f} | "
            f"{fs['pearson_delta_all']:.4f} | {fs['pearson_delta_de20']:.4f} | "
            f"{h0['ratio_all']:.3f}/{h0['ratio_de20']:.3f} | {h1['ratio_all']:.3f}/{h1['ratio_de20']:.3f} | "
            f"{h2['ratio_all']:.3f}/{h2['ratio_de20']:.3f} | {lo['ratio_all']:.3f}/{lo['ratio_de20']:.3f} | "
            f"{fp['n_params']:,} | {fp['gzip_bytes']/1024:.1f} | {rt['cpu_time_s']:.2f} | {rt['peak_ram_mb']:.1f} |"
        )

    (out_dir / "leaderboard.md").write_text("\n".join(lines) + "\n")
    (out_dir / "leaderboard.json").write_text(json.dumps({"holdout": hold_rows, "dev": dev_rows}, indent=2) + "\n")
    print(f"Wrote leaderboard.md and leaderboard.json to {out_dir}")


def build_checkpoints(data_path: Path, out_dir: Path):
    ctx, pairs, doubles, _ = load_context_and_truth(data_path)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    dev_idx = np.array(splits["dev_idx"], dtype=int)

    # 1. DEV-86 checkpoint (exact model confirmed on sealed holdout)
    m_dev = HistoricalNorman(ctx).fit(pairs[dev_idx], doubles[dev_idx])
    p_dev = out_dir / "opal_v2_norman_dev86.npz"
    m_dev._orient_checkpoint_basis()
    np.savez_compressed(p_dev, **m_dev.state_dict())

    # 2. Full-126 checkpoint (fitted on all 126 pairs for downstream inference)
    m_full = HistoricalNorman(ctx).fit(pairs, doubles)
    p_full = out_dir / "opal_v2_norman_full126.npz"
    m_full._orient_checkpoint_basis()
    np.savez_compressed(p_full, **m_full.state_dict())

    # Verify exact symmetry on both
    sym_dev = float(np.max(np.abs(m_dev.predict(pairs[:10]) - m_dev.predict(pairs[:10, ::-1]))))
    sym_full = float(np.max(np.abs(m_full.predict(pairs[:10]) - m_full.predict(pairs[:10, ::-1]))))
    assert sym_dev <= 1e-10 and sym_full <= 1e-10

    manifest = {
        "model_name": "Opal v2",
        "track": "norman-expression",
        "context": "K562/CRISPRa/Norman2019",
        "scale": "log2",
        "license": "GPL-3.0-only",
        "upstream_data_redistributed": False,
        "n_genes": len(ctx["genes"]),
        "n_targets": len(ctx["targets"]),
        "gene_order_sha256": hashlib.sha256("\n".join(ctx["genes"]).encode()).hexdigest(),
        "target_order_sha256": hashlib.sha256("\n".join(ctx["targets"]).encode()).hexdigest(),
        "hyperparameters": {
            "eb_c": 1.5, "gamma": 0.30, "lam_epi": 15.0,
            "w_mu": 0.15, "w_id": 2.0, "w_cos": 1.0, "w_prd": 2.0, "w_ic": 1.5,
            "w_rbf": 0.5, "w_rbf05": 0.5, "alpha_base": 0.25, "alpha_k": 1.5,
            "subspace_rank": 105, "emergent_m": 600, "emergent_rank": 20, "dtype": "float16",
        },
        "checkpoints": {
            "opal_v2_norman_dev86.npz": {
                "n_train_pairs": int(len(dev_idx)),
                "n_params": m_dev.footprint()["n_params"],
                "file_bytes": p_dev.stat().st_size,
                "sha256": sha256_file(p_dev),
                "symmetry_max_diff": sym_dev,
            },
            "opal_v2_norman_full126.npz": {
                "n_train_pairs": int(len(pairs)),
                "n_params": m_full.footprint()["n_params"],
                "file_bytes": p_full.stat().st_size,
                "sha256": sha256_file(p_full),
                "symmetry_max_diff": sym_full,
            },
        },
    }
    p_man = out_dir / "manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2) + "\n")

    sums = []
    for p in (p_man, p_dev, p_full):
        sums.append(f"{sha256_file(p)}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print("Wrote release checkpoints & manifest:")
    print(json.dumps(manifest["checkpoints"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="external norman_log2.npz")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for reconstructed artifacts")
    args = parser.parse_args()
    verify_preregistration(args.data)
    args.out_dir.mkdir(parents=True)
    build_leaderboard(args.out_dir)
    build_checkpoints(args.data, args.out_dir)
