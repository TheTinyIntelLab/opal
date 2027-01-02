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
TOOLS = ROOT / "tools" / "norman"
CHECKPOINT = ASSETS / "opal-norman-balanced-full126.npz"
MANIFEST = CHECKPOINT.with_suffix(".json")
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
from opal import norman
from opal.norman_expression import OpalNormanExpression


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


def test_rebuild_pair_order_checks_both_shipped_checkpoints(tmp_path, monkeypatch, capsys, release_asset):
    monkeypatch.syspath_prepend(str(TOOLS))
    import prepare_data

    full = release_asset(ASSETS / prepare_data.FULL_CHECKPOINT)
    release_asset(ASSETS / prepare_data.DEV_CHECKPOINT)
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    with np.load(full, allow_pickle=False) as state:
        pairs = state["train_pairs"].astype("<i8")
    dev_idx = prepare_data.verify_pair_order(pairs, ASSETS, manifest)
    output = capsys.readouterr().out
    assert f"match against {prepare_data.FULL_CHECKPOINT}" in output
    assert f"match against {prepare_data.DEV_CHECKPOINT}" in output

    with pytest.raises(ValueError, match="pair identities or order"):
        prepare_data.verify_pair_order(pairs[::-1], ASSETS, manifest)
    assert f"mismatch against {prepare_data.FULL_CHECKPOINT}" in capsys.readouterr().out

    split = tmp_path / "splits.json"
    split.write_text(json.dumps({"dev_idx": dev_idx[::-1].tolist()}), encoding="utf-8", newline="")
    monkeypatch.setattr(prepare_data, "SPLITS_PATH", split)
    with pytest.raises(ValueError, match="pair identities or order"):
        prepare_data.verify_pair_order(pairs, ASSETS, manifest)
    output = capsys.readouterr().out
    assert f"match against {prepare_data.FULL_CHECKPOINT}" in output
    assert f"mismatch against {prepare_data.DEV_CHECKPOINT}" in output


def test_verify_rebuild_reports_synthetic_archive_and_both_parity_cases(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(TOOLS))
    import verify_rebuild

    rng = np.random.default_rng(840)
    ctx = {
        "singles": rng.normal(size=(105, 610)),
        "control": np.full(610, 2.0),
        "control_sd": rng.uniform(0.1, 2, size=610),
        "single_n_cells": rng.integers(4, 150, size=105),
        "targets": np.array([f"target{i}" for i in range(105)]),
        "genes": np.array([f"gene{i}" for i in range(610)]),
        "gene_symbols": np.array([f"symbol{i}" for i in range(610)]),
    }
    ctx["singles"][0, 0] = 0.25
    pairs = rng.choice(np.array([(i, j) for i in range(105) for j in range(i + 1, 105)]), 126, replace=False)
    doubles = ctx["singles"][pairs].sum(axis=1) + rng.normal(scale=0.2, size=(126, 610))
    data_path = tmp_path / "norman_log2.npz"
    np.savez_compressed(data_path, **ctx, pairs=pairs, doubles=doubles)

    refs = tmp_path / "references.npz"
    v1_singles = ctx["singles"].copy()
    v1_singles[0, 0] = 0.125
    v1_control = np.full(610, 1.75)
    np.savez_compressed(refs, singles=v1_singles, control=v1_control, genes=ctx["genes"], targets=ctx["targets"])
    monkeypatch.setattr(verify_rebuild, "V1_REFERENCES_SHA256", hashlib.sha256(refs.read_bytes()).hexdigest())
    monkeypatch.setattr(verify_rebuild, "RELEASE_DIR", tmp_path)

    balanced_ctx = {**ctx, "singles": v1_singles, "control": v1_control, "control_sd": ctx["control_sd"] + 0.1}
    balanced = {"context_sha256": norman._checkpoint_context_hashes(balanced_ctx)}
    (tmp_path / MANIFEST.name).write_text(json.dumps(balanced), encoding="utf-8", newline="")
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    manifest["n_genes"] = len(ctx["genes"])
    for key in ("genes", "targets"):
        manifest[f"{key[:-1]}_order_sha256"] = hashlib.sha256("\n".join(ctx[key]).encode()).hexdigest()
    dev_idx = json.loads((TOOLS / "bench" / "splits.json").read_text(encoding="utf-8"))["dev_idx"]
    for name, idx in ((verify_rebuild.DEV_CHECKPOINT, dev_idx), (verify_rebuild.FULL_CHECKPOINT, slice(None))):
        model = OpalNormanExpression(ctx).fit(pairs[idx], doubles[idx])
        model._orient_checkpoint_basis()
        path = tmp_path / name
        np.savez_compressed(path, **model.state_dict())
        manifest["checkpoints"][name].update(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            file_bytes=path.stat().st_size,
        )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8", newline="")

    assert verify_rebuild.main(["--data", str(data_path), "--references", str(refs)]) == 1
    result = capsys.readouterr()
    locked = json.loads(verify_rebuild.LOCK_PATH.read_text(encoding="utf-8"))["files"]["norman_log2.npz"]
    assert f"Archive SHA-256: {hashlib.sha256(data_path.read_bytes()).hexdigest()}" in result.out
    assert f"Preregistered SHA-256: {locked}" in result.out
    assert "Archive does not match the preregistered SHA-256." in result.out
    for key, digest in norman._checkpoint_context_hashes(ctx).items():
        status = "match" if key in ("single_n_cells", "targets", "gene_symbols") else "differ"
        assert f"Canonical {key} SHA-256: {digest} ({status}" in result.out
    assert "Maximum absolute difference against v1 singles: 0.125 (unverified" in result.out
    assert "Maximum absolute difference against v1 pooled control: 0.25 (unverified" in result.out
    assert f"Pair order match against {verify_rebuild.FULL_CHECKPOINT}" in result.out
    assert f"Pair order match against {verify_rebuild.DEV_CHECKPOINT}" in result.out
    assert "DEV-86 checkpoint parity: PASS" in result.out
    assert "full-126 checkpoint parity: PASS" in result.out
    assert not result.err

    changed_row = next(i for i in range(len(pairs)) if i not in dev_idx)
    doubles[changed_row] += 10
    np.savez_compressed(data_path, **ctx, pairs=pairs, doubles=doubles)
    assert verify_rebuild.main(["--data", str(data_path), "--references", str(refs)]) == 1
    result = capsys.readouterr()
    assert "DEV-86 checkpoint parity: PASS" in result.out
    assert "full-126 checkpoint parity: FAIL" in result.err

    refs.write_bytes(refs.read_bytes() + b"x")
    with pytest.raises(ValueError, match="references.npz SHA-256 mismatch"):
        verify_rebuild.compare_v1_references(ctx, refs)


@pytest.mark.parametrize("flag", ["--data", "--references"])
def test_verify_rebuild_refuses_checkout_input(flag, tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(TOOLS))
    import verify_rebuild

    args = ["--data", str(MANIFEST if flag == "--data" else tmp_path / "data.npz")]
    if flag == "--references":
        args.extend((flag, str(MANIFEST)))
    with pytest.raises(SystemExit, match="2"):
        verify_rebuild.main(args)
    assert "must be outside the checkout" in capsys.readouterr().err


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
