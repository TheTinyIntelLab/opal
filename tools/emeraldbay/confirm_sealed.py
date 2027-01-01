"""Re-run the historical EmeraldBay confirmation in a fresh output directory."""
from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from replay_inputs import (
    CODE_PATH, HISTORICAL_CODE_SHA256, RECEIPTS, SEALED_RECEIPT_SHA256,
    _LegacyEmeraldBay, evaluate_replay, load_dataset, replay_parser, verify_inputs,
)
from harness import run_capped, save_receipt, sha256_file

import numpy as np


def export_refitted_weights(args: Namespace, path: Path) -> dict:
    ds = load_dataset(args)
    model = _LegacyEmeraldBay(ds)
    model.fit([r for r in ds.matched if r["is_dev"]])
    with path.open("xb") as stream:
        np.savez_compressed(stream, **model.weight_arrays_fp16())
    return {"sha256": sha256_file(path)}


def main() -> None:
    parser = replay_parser(__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for replay artifacts")
    args = parser.parse_args()
    verify_inputs(parser, args)
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f"output directory already exists: {output_dir}")
    output_dir.mkdir(exist_ok=False, parents=True)

    res_dev = run_capped(evaluate_replay, args, "dev")
    save_receipt(res_dev, output_dir)
    res_sealed = run_capped(evaluate_replay, args, "sealed")
    p_sealed = save_receipt(res_sealed, output_dir)

    # Publish the local export only after the capped refit completes.
    w_path = output_dir / "refitted_weights.npz"
    with TemporaryDirectory(dir=output_dir) as temp:
        staged = Path(temp) / w_path.name
        refit = run_capped(export_refitted_weights, args, staged)
        staged.rename(w_path)

    bl = {name: json.loads((RECEIPTS / f"{name}__sealed.json").read_text(encoding="utf-8")) for name in [
        "ZERO", "ADD", "MID", "MAX_ABS", "BLISS_EXPR", "LOEWE_EXPR",
        "SINGLES_RIDGE", "OPAL_V1_EMERALDBAY",
        "CPA_STYLE", "CHEMCPA_STYLE", "DEEPCE_MULTIDCP_STYLE", "COMBOSC_STYLE",
    ]}

    ta = res_sealed["track_A_unseen_context"]
    ta0 = ta["k=0"]
    tb = res_sealed["track_B_unseen_combination"]
    tc = res_sealed["track_C_unseen_drug"]
    td = res_sealed["track_D_unseen_dose"]
    fp = res_sealed["footprint"]

    g1 = (
        ta0["mse_ratio_vs_ADD"] <= 0.900
        and ta0["ratio_ci95"][1] < 1.000
        and all(ta0["all_gene_mse"] < bl[b]["track_A_unseen_context"]["k=0"]["all_gene_mse"]
                for b in ["MID", "BLISS_EXPR", "LOEWE_EXPR", "SINGLES_RIDGE", "OPAL_V1_EMERALDBAY"])
    )
    g2 = (
        ta0["top50_ratio_vs_ADD"] < 0.950
        and ta0["top50_de_mse"] < bl["MID"]["track_A_unseen_context"]["k=0"]["top50_de_mse"]
        and all(ta0["pearson_delta"] > bl[b]["track_A_unseen_context"]["k=0"]["pearson_delta"]
                for b in ["ADD", "MID", "OPAL_V1_EMERALDBAY"])
    )
    g3 = (
        tb["mse_ratio_vs_ADD"] < 1.000 and tb["all_gene_mse"] < bl["OPAL_V1_EMERALDBAY"]["track_B_unseen_combination"]["all_gene_mse"]
        and tc["mse_ratio_vs_ADD"] < 1.000 and tc["all_gene_mse"] < bl["OPAL_V1_EMERALDBAY"]["track_C_unseen_drug"]["all_gene_mse"]
        and td["mse_ratio_vs_ADD"] < 1.000 and td["all_gene_mse"] < bl["OPAL_V1_EMERALDBAY"]["track_D_unseen_dose"]["all_gene_mse"]
        and all(ta[f"k={k}"]["mse_ratio_vs_ADD"] < 1.000 for k in [0, 2, 5, 10])
    )
    g4 = (
        fp["symmetry_max_abs_diff"] <= 1e-10
        and fp["n_params"] < 250000
        and fp["gzip_bytes"] < 2 * 1024 * 1024
        and fp["peak_ram_mb"] < 500.0
        and fp["infer_ms_per_pair"] < 50.0
    )
    beats_all_frontier_score = all(
        res_sealed["emeraldbay_chem_score"] > bl[b]["emeraldbay_chem_score"]
        for b in ["CPA_STYLE", "CHEMCPA_STYLE", "DEEPCE_MULTIDCP_STYLE", "COMBOSC_STYLE"]
    )
    verdict = "PROMOTE" if (g1 and g2 and g3 and g4 and fp["within_caps"]) else "REJECT"

    res_2048 = run_capped(evaluate_replay, args, "sealed", True)
    with (output_dir / "secondary_2048_check.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(res_2048, indent=2, sort_keys=True) + "\n")

    confirmation = {
        "historical_model_code_sha256": HISTORICAL_CODE_SHA256,
        "historical_sealed_receipt_sha256": SEALED_RECEIPT_SHA256,
        "adapted_model_code_sha256": sha256_file(CODE_PATH),
        "local_sealed_receipt_sha256": sha256_file(p_sealed),
        "local_refitted_weights_sha256": refit["sha256"],
        "gates": {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "within_caps": fp["within_caps"],
                  "beats_all_frontier": beats_all_frontier_score},
        "verdict": verdict,
    }
    with (output_dir / "confirmation.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(confirmation, indent=2, sort_keys=True) + "\n")

    print(f"Local verdict {verdict}. G1={g1}, G2={g2}, G3={g3}, G4={g4}, within caps={fp['within_caps']}.")
    print(f"Opal v2 EmeraldBay {res_sealed['emeraldbay_chem_score']:.2f}, "
          f"ZERO {bl['ZERO']['emeraldbay_chem_score']:.2f}, "
          f"CPA_STYLE {bl['CPA_STYLE']['emeraldbay_chem_score']:.2f}. ADD is a weak anchor.")
    print(f"DEV {res_dev['emeraldbay_chem_score']:.2f}, secondary 2,048-gene SEALED {res_2048['emeraldbay_chem_score']:.2f}.")
    print(f"Replay artifacts: {output_dir}")


if __name__ == "__main__":
    main()
