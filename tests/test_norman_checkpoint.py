# SPDX-License-Identifier: GPL-3.0-only
"""Balanced release checkpoint integrity and prediction regressions."""

import hashlib
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "release-assets" / "norman"
CHECKPOINT = ASSETS / "opal-norman-balanced-full126.npz"
MANIFEST = CHECKPOINT.with_suffix(".json")
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
from opal import norman


def test_balanced_release_contains_only_prediction_state(release_asset):
    checkpoint = release_asset(CHECKPOINT)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    sums = (ASSETS / "SHA256SUMS_balanced.txt").read_text(encoding="ascii")
    assert dict(line.split()[::-1] for line in sums.splitlines()) == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (MANIFEST, checkpoint)
    }
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == manifest["sha256"]
    assert checkpoint.stat().st_size == manifest["file_bytes"]
    assert (manifest["n_train_pairs"], manifest["n_targets"], manifest["n_genes"]) == (126, 105, 10623)
    with np.load(checkpoint, allow_pickle=False) as state:
        assert set(state.files) == {"da", "sa", "train_pairs", "coef_s", "U_nl", "Vt_nl_c", "em_idx", "U_e", "Vt_e"}
        assert state["train_pairs"].shape == (126, 2)
        assert sum(state[key].size for key in state.files if key != "train_pairs") == manifest["n_params"]


def test_balanced_checkpoint_round_trip_with_flipped_svd_signs(tmp_path, monkeypatch):
    rng = np.random.default_rng(840)
    ctx = {
        "singles": rng.normal(size=(10, 64)),
        "control": np.full(64, 4.0),
        "control_sd": rng.uniform(0.1, 2, size=64),
        "single_n_cells": rng.integers(4, 150, size=10),
        "targets": [f"gene{i}" for i in range(10)],
        "gene_symbols": [f"gene{i}" for i in range(64)],
    }
    pairs = np.array([(i, j) for i in range(10) for j in range(i + 1, 10)])
    outcomes = ctx["singles"][pairs].sum(axis=1) + rng.normal(scale=0.2, size=(len(pairs), 64))
    fresh = norman.make_opal_norman_balanced(ctx).fit(pairs[:-5], outcomes[:-5])
    expected = fresh.predict(pairs)
    fresh._orient_checkpoint_bases()
    checkpoint = tmp_path / "synthetic.npz"
    np.savez_compressed(checkpoint, **fresh.state_dict())
    payload = checkpoint.read_bytes()
    manifest = {
        "format": norman._BALANCED_CHECKPOINT_FORMAT,
        "scale": "log2",
        "file_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "context_sha256": norman._checkpoint_context_hashes(ctx),
        "n_train_pairs": len(pairs) - 5,
    }
    checkpoint.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")

    svd = norman.svd

    def flipped_svd(*args, **kwargs):
        left, values, right = svd(*args, **kwargs)
        left[:, ::2] *= -1
        right[::2] *= -1
        return left, values, right

    monkeypatch.setattr(norman, "svd", flipped_svd)
    restored = norman.OpalNorman.from_checkpoint(checkpoint, {**ctx, "singles": np.asfortranarray(ctx["singles"])})
    np.testing.assert_allclose(restored.predict(pairs), expected, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(restored.predict(pairs), restored.predict(pairs[:, ::-1]))

    for key, value in ctx.items():
        with pytest.raises(ValueError, match=f"context mismatch: {key}"):
            changed = np.array(value, copy=True)
            if changed.dtype.kind == "U":
                changed = changed[::-1]
            else:
                changed.flat[0] += 1
            norman.OpalNorman.from_checkpoint(checkpoint, {**ctx, key: changed})
    checkpoint.write_bytes(payload + b"x")
    with pytest.raises(ValueError, match="hash or file size mismatch"):
        norman.OpalNorman.from_checkpoint(checkpoint, ctx)


@pytest.mark.skipif(not os.environ.get("OPAL_NORMAN_TEST_DATA"), reason="requires external norman_log2.npz")
def test_balanced_release_matches_fresh_full_fit(release_asset):
    path = release_asset(CHECKPOINT)
    builder = runpy.run_path(str(ROOT / "tools" / "norman" / "build_balanced_checkpoint.py"))
    ctx, pairs, doubles = builder["load_release_data"](Path(os.environ["OPAL_NORMAN_TEST_DATA"]))
    fresh = norman.make_opal_norman_balanced(ctx).fit(pairs, doubles)
    restored = norman.OpalNorman.from_checkpoint(path, ctx)
    actual = restored.predict(pairs)
    np.testing.assert_allclose(actual, fresh.predict(pairs), rtol=1e-5, atol=2e-6)
    np.testing.assert_array_equal(actual, restored.predict(pairs[:, ::-1]))
