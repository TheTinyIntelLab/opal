# SPDX-License-Identifier: GPL-3.0-only
"""Report how a rebuilt Norman archive compares with the published releases."""

import argparse
import hashlib
import io
import json
import runpy
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile

import numpy as np

from prepare_data import (
    DEV_CHECKPOINT, FULL_CHECKPOINT, LOCK_PATH, RELEASE_DIR, ROOT, verify_pair_order,
)

runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
from opal.norman import _CHECKPOINT_CONTEXT_FIELDS, _checkpoint_context_hashes
from opal.norman_expression import OpalNormanExpression


V1_REFERENCES_URL = "https://huggingface.co/TheTinyIntelLab/opal-norman/resolve/v1.0.0/references.npz"
# files["references.npz"] in the v1.0.0 manifest pinned by bench/DATA_LICENSES.md.
V1_REFERENCES_SHA256 = "251984b36e2ef675df89327d03d947599f7b294faeac53094b8172493e0fe9ea"


def compare_v1_references(ctx: dict, path: Path | None) -> dict[str, float]:
    if path is None:
        with urlopen(V1_REFERENCES_URL, timeout=30) as source:
            payload = source.read()
    else:
        payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != V1_REFERENCES_SHA256:
        raise ValueError(f"Opal v1 references.npz SHA-256 mismatch: {actual} != {V1_REFERENCES_SHA256}")

    differences = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as reference:
        for field in ("genes", "targets"):
            if not np.array_equal(ctx[field], reference[field]):
                raise ValueError(f"Rebuilt {field} order differs from the Opal v1 references")
        for field in ("singles", "control"):
            expected = reference[field]
            array = ctx[field]
            if array.shape != expected.shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError(f"Rebuilt {field} must be finite floating-point data of shape {expected.shape}")
            differences[field] = float(np.max(np.abs(array.astype(np.float64, copy=False) - expected)))
    return differences


def verify_checkpoint_parity(
    checkpoint: Path, ctx: dict, pairs: np.ndarray, doubles: np.ndarray, indices: np.ndarray | slice,
) -> None:
    restored = OpalNormanExpression.from_checkpoint(checkpoint, ctx)
    actual = restored.predict(pairs)
    if not np.isfinite(actual).all():
        raise ValueError("Checkpoint predictions contain non-finite values")
    np.testing.assert_array_equal(actual, restored.predict(pairs[:, ::-1]), err_msg="Pair symmetry")
    fresh = OpalNormanExpression(ctx).fit(pairs[indices], doubles[indices])
    # Match the original checkpoint tests' tolerance for the FP16 heads.
    np.testing.assert_allclose(actual, fresh.predict(pairs), rtol=1e-3, atol=5e-4, err_msg="Fresh-fit parity")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Keep the rebuilt NPZ and any local v1 references outside the checkout. "
               "The command reports all applicable checks before returning status 1 for a preregistration "
               "digest mismatch.",
    )
    parser.add_argument("--data", required=True, type=Path, help="rebuilt norman_log2.npz")
    parser.add_argument("--references", type=Path, help=f"local v1 references.npz (default: fetch {V1_REFERENCES_URL})")
    args = parser.parse_args(argv)
    data_path = args.data.resolve()
    references = args.references.resolve() if args.references is not None else None
    if data_path.is_relative_to(ROOT) or (references is not None and references.is_relative_to(ROOT)):
        parser.error("Rebuilt data and v1 references must be outside the checkout")

    try:
        with data_path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
            locked = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["files"]["norman_log2.npz"]
            print(f"Archive SHA-256: {actual} (unverified against an expected rebuild digest)")
            print(f"Preregistered SHA-256: {locked}")
            verified = actual == locked
            print("Archive matches the preregistered SHA-256." if verified
                  else "Archive does not match the preregistered SHA-256.", flush=True)
            source.seek(0)
            with np.load(source, allow_pickle=False) as data:
                ctx = {key: data[key] for key in (*_CHECKPOINT_CONTEXT_FIELDS, "genes")}
                pairs, doubles = data["pairs"], data["doubles"]

        balanced = json.loads((RELEASE_DIR / "opal-norman-balanced-full126.json").read_text(encoding="utf-8"))
        for field, digest in _checkpoint_context_hashes(ctx).items():
            expected = balanced["context_sha256"].get(field)
            if expected is None:
                print(f"Canonical {field} SHA-256: {digest} (unverified: no shipped hash)")
                continue
            match = digest == expected
            status = "match" if match else "differ"
            print(f"Canonical {field} SHA-256: {digest} ({status}; shipped SHA-256: {expected})")
            verified &= match

        manifest = json.loads((RELEASE_DIR / "manifest.json").read_text(encoding="utf-8"))
        dev_idx = verify_pair_order(pairs, RELEASE_DIR, manifest)
        for field, difference in compare_v1_references(ctx, references).items():
            label = "pooled control" if field == "control" else field
            print(f"Maximum absolute difference against v1 {label}: {difference:.15g} "
                  "(unverified against an expected maximum)")

        for label, name, indices in (("DEV-86", DEV_CHECKPOINT, dev_idx), ("full-126", FULL_CHECKPOINT, slice(None))):
            try:
                verify_checkpoint_parity(RELEASE_DIR / name, ctx, pairs, doubles, indices)
            except (AssertionError, ValueError) as error:
                print(f"{label} checkpoint parity: FAIL ({error})", file=sys.stderr, flush=True)
                verified = False
            else:
                print(f"{label} checkpoint parity: PASS (finite, symmetric predictions within fresh-fit tolerance)",
                      flush=True)
    except (BadZipFile, KeyError, OSError, ValueError) as error:
        print(f"Verification failed: {error}", file=sys.stderr, flush=True)
        return 1
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
