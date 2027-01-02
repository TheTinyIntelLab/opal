# SPDX-License-Identifier: GPL-3.0-only
"""Refit Opal-Norman Balanced on the 126 prepared log2 pairs for release inference."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
from opal.norman import (
    OpalNorman,
    _BALANCED_CHECKPOINT_FORMAT,
    _CHECKPOINT_CONTEXT_FIELDS,
    _checkpoint_context_hashes,
    make_opal_norman_balanced,
)

DATA_SHA256 = "f67eee81f4cbc58b5f1f7cde68e24e6616c6b54e1b064315ab47ed378ba44c61"
CHECKPOINT_NAME = "opal-norman-balanced-full126.npz"
CHECKSUM_NAME = "SHA256SUMS_balanced.txt"


def load_release_data(data_path: Path):
    with data_path.open("rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()
        if digest != DATA_SHA256:
            raise ValueError(f"Prepared Norman dataset SHA-256 mismatch: {digest} != {DATA_SHA256}")
        source.seek(0)
        with np.load(source, allow_pickle=False) as data:
            ctx = {key: data[key] for key in _CHECKPOINT_CONTEXT_FIELDS}
            return ctx, data["pairs"], data["doubles"]


def build_checkpoint(data_path: Path, out_dir: Path):
    ctx, pairs, doubles = load_release_data(data_path)
    if ctx["singles"].shape != (105, 10623) or pairs.shape != (126, 2):
        raise ValueError("Expected the full 126-pair Norman release dataset")
    model = make_opal_norman_balanced(ctx).fit(pairs, doubles)
    expected = model.predict(pairs)
    model._orient_checkpoint_bases()
    state = {key: value.astype(value.dtype.newbyteorder("<"), copy=False)
             for key, value in model.state_dict().items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / CHECKPOINT_NAME
    manifest_path = checkpoint.with_suffix(".json")
    np.savez_compressed(checkpoint, **state)
    manifest = {
        "format": _BALANCED_CHECKPOINT_FORMAT,
        "model_name": "Opal-Norman Balanced",
        "variant": "C9_lam20_oddeven_m400",
        "track": "norman-expression",
        "context": "K562/CRISPRa/Norman2019",
        "scale": "log2",
        "license": "GPL-3.0-only",
        "fit_scope": "Full 126-pair refit for inference",
        "data_sha256": DATA_SHA256,
        "context_sha256": _checkpoint_context_hashes(ctx),
        "n_targets": model.n_t,
        "n_genes": model.n_genes,
        "n_train_pairs": len(pairs),
        "n_params": sum(value.size for key, value in state.items() if key != "train_pairs"),
        "file_bytes": checkpoint.stat().st_size,
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    restored = OpalNorman.from_checkpoint(checkpoint, ctx)
    prediction = restored.predict(pairs)
    np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(prediction, restored.predict(pairs[:, ::-1]))

    sums = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in (manifest_path, checkpoint)
    )
    (out_dir / CHECKSUM_NAME).write_text(sums, encoding="ascii", newline="\n")
    print(sums, end="")
    print(f"Maximum round-trip prediction difference: {np.max(np.abs(prediction - expected)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="external prepared norman_log2.npz")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the Balanced artifacts")
    args = parser.parse_args()
    build_checkpoint(args.data, args.out_dir)
