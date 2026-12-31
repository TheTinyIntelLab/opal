"""Compare the historical SEALED benchmark against the frozen receipt."""
from __future__ import annotations

import json
import math

from replay_inputs import (
    CODE_PATH, ENTRANT, HISTORICAL_CODE_SHA256, RECEIPTS, _LegacyEmeraldBay,
    load_dataset, replay_parser, verify_inputs,
)
from harness import evaluate_entrant


def main() -> None:
    parser = replay_parser(__doc__)
    parser.add_argument("--strict-hashes", action="store_true", help="require all prediction digests to match the historical receipt")
    args = parser.parse_args()
    receipt = verify_inputs(parser, args)
    replay = evaluate_entrant(
        ENTRANT, _LegacyEmeraldBay, load_dataset(args), split="sealed", code_path=CODE_PATH,
    )

    if not math.isclose(replay["emeraldbay_chem_score"], receipt["emeraldbay_chem_score"], rel_tol=0, abs_tol=1e-10):
        raise SystemExit("Replay score differs from the frozen receipt by more than 1e-10")
    sections = [f"track_{suffix}" for suffix in (
        "A_unseen_context", "B_unseen_combination", "C_unseen_drug", "D_unseen_dose",
    )]
    metrics = [(f"A/{budget}", values, replay[sections[0]][budget])
               for budget, values in receipt[sections[0]].items()]
    metrics.extend((section, receipt[section], replay[section]) for section in sections[1:])
    max_delta = 0.0
    for label, expected, actual in metrics:
        for key, target in expected.items():
            values = target if isinstance(target, list) else [target]
            observed = actual[key] if isinstance(target, list) else [actual[key]]
            for a, b in zip(values, observed, strict=True):
                if not math.isclose(a, b, rel_tol=0, abs_tol=1e-6):
                    raise SystemExit(f"Replay metric {label}/{key} differs from the frozen receipt by more than 1e-6")
                max_delta = max(max_delta, abs(a - b))
    if replay["footprint"]["symmetry_max_abs_diff"] > 1e-10:
        raise SystemExit("Replay pair-order symmetry exceeds the historical tolerance")

    local = replay["receipt_hashes"]
    recorded = receipt["receipt_hashes"]["predictions_sha256"]
    differing = [key for key, value in local["predictions_sha256"].items() if value != recorded[key]]
    zero, cpa = (
        json.loads((RECEIPTS / f"{name}__sealed.json").read_text(encoding="utf-8"))["emeraldbay_chem_score"]
        for name in ("ZERO", "CPA_STYLE")
    )
    print(f"Numerical replay passed. Opal v2 EmeraldBay {replay['emeraldbay_chem_score']:.3f}, "
          f"ZERO {zero:.2f}, CPA_STYLE {cpa:.2f}. ADD is a weak anchor.")
    print(f"Largest absolute track metric difference: {max_delta:.3g}")
    print(f"Historical model source SHA-256: {HISTORICAL_CODE_SHA256}")
    print(f"Adapted model source SHA-256: {local['code_sha256']}")
    print("Local prediction SHA-256: " + json.dumps(local["predictions_sha256"], sort_keys=True))
    if differing:
        print(f"Historical prediction digest mismatch on {', '.join(differing)}. "
              "Numerical parity passed, and bit-for-bit historical replay did not.")
        if args.strict_hashes:
            raise SystemExit(1)
    else:
        print("All historical prediction digests matched.")


if __name__ == "__main__":
    main()
