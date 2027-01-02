"""Norman inference and frozen release integrity checks with no dataset downloads."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "release-assets" / "norman"
BENCH = ROOT / "tools" / "norman" / "bench"
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))
from opal.norman_expression import OpalNormanExpression

CHECKSUMS = {
    "manifest.json": "e29cde84a390e6c99ae4f933b24c69349c2c83e84a88a48e5a38a292740e353c",
    "opal_v2_norman_dev86.npz": "9254793f29130f44b2f237d8d07d8a20b5697c3d7ed24c5738b7842a627b25c9",
    "opal_v2_norman_full126.npz": "04a6f0b8e42ff397390455a519d300b02ed6c1671c8d00a95fda96a33c201762",
}


def test_frozen_release_checksum_list():
    sums = (ASSETS / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert {name: digest for digest, name in (line.split() for line in sums.splitlines())} == CHECKSUMS
    assert hashlib.sha256((ASSETS / "manifest.json").read_bytes()).hexdigest() == CHECKSUMS["manifest.json"]


@pytest.mark.parametrize("name", [name for name in CHECKSUMS if name.endswith(".npz")])
def test_frozen_release_checksums(release_asset, name):
    assert hashlib.sha256(release_asset(ASSETS / name).read_bytes()).hexdigest() == CHECKSUMS[name]


@pytest.mark.parametrize(("regime", "passes"), [("0-seen", True), ("1-seen", False), ("2-seen", False)])
def test_regime_gate_only_allows_zero_seen_tie(monkeypatch, regime, passes):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    from reproduce import passes_regime_gate

    regimes = {name: {"ratio_all": 0.8, "ratio_de20": 0.9} for name in ("0-seen", "1-seen", "2-seen")}
    regimes[regime] = {"ratio_all": 0.8, "ratio_de20": 1.25}
    assert passes_regime_gate(regimes) is passes


def test_standalone_scorer_rejects_unlocked_dataset(tmp_path):
    path = tmp_path / "norman_log2.npz"
    np.savez(path, singles=np.zeros((2, 3)))
    result = subprocess.run([
        sys.executable, str(BENCH / "scorer.py"), "--data", str(path), "--mode", "dev",
    ], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "SHA-256 mismatch" in result.stderr
    assert hashlib.sha256(path.read_bytes()).hexdigest() in result.stderr
    assert "__RESULT_JSON__" not in result.stdout


def test_geo_input_symlink_resolving_inside_checkout_is_rejected(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    geo_dir = tmp_path / "geo"
    geo_dir.mkdir()
    protected = checkout / "matrix.mtx.gz"
    protected.touch()
    try:
        (geo_dir / "GSE133344_filtered_matrix.mtx.gz").symlink_to(protected)
    except NotImplementedError:
        pytest.skip("File symlinks are unavailable")
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        pytest.skip("Creating a file symlink requires privileges on this Windows runner")
    monkeypatch.setattr(prepare_data, "ROOT", checkout)
    monkeypatch.setattr(prepare_data, "sha256_file", lambda path: pytest.fail(f"Hashed {path} before validation"))
    with pytest.raises(ValueError, match="must resolve outside the checkout"):
        prepare_data.load_geo(geo_dir)


# A four-gene, sixteen-cell stand-in for GSE133344. Every library totals 10 counts except
# the two cells the QC bounds are meant to drop, so the control normalizer is exactly 10
# and the scale factor is exactly 1: that makes the expected profiles hand-computable.
SYNTHETIC_CONFIG = {
    "condition_map": {
        "ctrl": {"components": [], "guide_ids": ["NegCtrl0;NegCtrl0"]},
        "A": {"components": ["A"], "guide_ids": ["A;NegCtrl0"]},
        "B": {"components": ["B"], "guide_ids": ["B;NegCtrl0"]},
        "A_B": {"components": ["A", "B"], "guide_ids": ["A;B"]},
        "X": {"components": ["X"], "guide_ids": ["X;NegCtrl0"], "exclude": True},
    },
    "qc": {"minimum_library": 5, "maximum_library": 1000, "minimum_cells": 2},
    "cell_filters": {"good_coverage": {"equals": True}, "number_of_cells": {"equals": 1}},
    "stratum_columns": ["gemgroup"],
}
# gene counts per cell, then the identity row each cell gets. Gene 4 appears only in the
# double condition, which is not a reference, so it must fall out of gene eligibility.
SYNTHETIC_CELLS = [
    ("ctrl_0", "NegCtrl0;NegCtrl0", True, 1, {1: 4, 2: 3, 3: 3}),
    ("ctrl_1", "NegCtrl0;NegCtrl0", True, 1, {1: 4, 2: 3, 3: 3}),
    ("ctrl_2", "NegCtrl0;NegCtrl0", True, 1, {1: 4, 2: 3, 3: 3}),
    ("a_0", "A;NegCtrl0", True, 1, {1: 8, 2: 1, 3: 1}),
    ("a_1", "A;NegCtrl0", True, 1, {1: 8, 2: 1, 3: 1}),
    ("a_2", "A;NegCtrl0", True, 1, {1: 8, 2: 1, 3: 1}),
    ("b_0", "B;NegCtrl0", True, 1, {1: 2, 2: 7, 3: 1}),
    ("b_1", "B;NegCtrl0", True, 1, {1: 2, 2: 7, 3: 1}),
    ("b_2", "B;NegCtrl0", True, 1, {1: 2, 2: 7, 3: 1}),
    ("ab_0", "A;B", True, 1, {1: 3, 2: 3, 3: 2, 4: 2}),
    ("ab_1", "A;B", True, 1, {1: 3, 2: 3, 3: 2, 4: 2}),
    ("ab_2", "A;B", True, 1, {1: 3, 2: 3, 3: 2, 4: 2}),
    ("drop_coverage", "NegCtrl0;NegCtrl0", False, 1, {1: 4, 2: 3, 3: 3}),
    ("drop_doublet", "NegCtrl0;NegCtrl0", True, 2, {1: 4, 2: 3, 3: 3}),
    ("drop_unmapped", "ZZZ;ZZZ", True, 1, {1: 4, 2: 3, 3: 3}),
    ("drop_excluded", "X;NegCtrl0", True, 1, {1: 4, 2: 3, 3: 3}),
    ("drop_oversized", "NegCtrl0;NegCtrl0", True, 1, {1: 5000}),
    ("drop_undersized", "NegCtrl0;NegCtrl0", True, 1, {1: 2}),
]


def write_synthetic_geo(directory, monkeypatch, prepare_data, header=None):
    """Lay down the four supplements, hash-pin them and point the builder at the config."""
    barcodes = [name for name, *_ in SYNTHETIC_CELLS]
    entries = []
    for column, (_name, _guide, _coverage, _cells, counts) in enumerate(SYNTHETIC_CELLS, start=1):
        for gene, value in sorted(counts.items()):
            entries.append(f"{gene} {column} {value}")
    identity_rows = ["cell_barcode,guide_identity,good_coverage,number_of_cells,gemgroup"]
    for name, guide, coverage, cells, _counts in SYNTHETIC_CELLS:
        identity_rows.append(f"{name},{guide},{coverage},{cells},1")
    dimensions = header or f"4 {len(barcodes)} {len(entries)}"
    inputs = {
        "barcodes.tsv.gz": "".join(f"{bc}\n" for bc in barcodes),
        "cell_identities.csv.gz": "\n".join(identity_rows) + "\n",
        "genes.tsv.gz": "".join(f"ENSG{i}\tSYMBOL{i}\n" for i in range(1, 5)),
        "matrix.mtx.gz": "\n".join(
            ["%%MatrixMarket matrix coordinate integer general", "%generated",
             dimensions, *entries, ""]),
    }
    digests = {}
    for suffix, content in inputs.items():
        payload = gzip.compress(content.encode("utf-8"))
        (directory / f"GSE133344_filtered_{suffix}").write_bytes(payload)
        digests[suffix] = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(prepare_data, "GEO_SHA256", digests)
    config_path = directory / "dataset_config.json"
    config_path.write_text(json.dumps(SYNTHETIC_CONFIG), encoding="utf-8")
    monkeypatch.setattr(prepare_data, "CONFIG_PATH", config_path)
    return digests


def test_geo_supplements_must_agree_with_the_matrix_header(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    write_synthetic_geo(tmp_path, monkeypatch, prepare_data)
    paths, barcodes, annotations, identities = prepare_data.load_geo(tmp_path)
    assert sorted(paths) == sorted(prepare_data.GEO_SHA256)
    assert len(barcodes) == len(SYNTHETIC_CELLS)
    np.testing.assert_array_equal(annotations[0][:2], ["ENSG1", "ENSG2"])
    np.testing.assert_array_equal(annotations[1][:2], ["SYMBOL1", "SYMBOL2"])
    assert list(identities["cell_barcode"][:2]) == ["ctrl_0", "ctrl_1"]
    assert prepare_data.matrix_header(paths["matrix.mtx.gz"])[:2] == (4, len(SYNTHETIC_CELLS))

    wrong = tmp_path / "wrong"
    wrong.mkdir()
    write_synthetic_geo(wrong, monkeypatch, prepare_data, header=f"5 {len(SYNTHETIC_CELLS)} 1")
    with pytest.raises(ValueError, match="but the supplements carry"):
        prepare_data.load_geo(wrong)


def test_split_halves_are_seeded_and_cover_every_cell(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    labels = np.array(["a"] * 5 + ["b"] * 4 + ["a"] * 3)
    strata = np.array(["1"] * 5 + ["1"] * 4 + ["2"] * 3)
    first = prepare_data.assign_split_halves(labels, strata)
    assert np.array_equal(first, prepare_data.assign_split_halves(labels, strata))
    assert set(np.unique(first)) <= {0, 1}
    for label in np.unique(labels):
        for stratum in np.unique(strata[labels == label]):
            group = first[(labels == label) & (strata == stratum)]
            # permutation(group)[::2] lands on ceil(n / 2) of the cells.
            assert int((group == 1).sum()) == (len(group) + 1) // 2


def test_archive_writer_fixes_member_order_and_platform(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    arrays = {name: np.arange(3, dtype=np.float64) for name in prepare_data.ARCHIVE_MEMBERS}
    arrays["targets"] = np.array(["A", "B"])
    path = tmp_path / "archive.npz"
    prepare_data.write_archive(path, arrays)
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
    assert [info.filename for info in infos] == [f"{n}.npy" for n in prepare_data.ARCHIVE_MEMBERS]
    # Pinned so a Windows rebuild can still reach a digest recorded on Linux.
    assert {info.create_system for info in infos} == {3}
    assert {info.compress_type for info in infos} == {zipfile.ZIP_DEFLATED}
    with np.load(path) as loaded:
        np.testing.assert_array_equal(loaded["targets"], ["A", "B"])
    with pytest.raises(FileExistsError):
        prepare_data.write_archive(path, arrays)


def test_prepare_data_rebuilds_all_members_from_a_synthetic_cohort(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    write_synthetic_geo(tmp_path, monkeypatch, prepare_data)
    monkeypatch.setattr(prepare_data, "EXPECTED_COHORT",
                        {"cells": 12, "controls": 3, "normalizer": 10.0})
    arrays = prepare_data.prepare_data(tmp_path)

    assert list(arrays) == list(prepare_data.ARCHIVE_MEMBERS)
    # ENSG4 is carried only by the double, which gene eligibility never looks at.
    np.testing.assert_array_equal(arrays["genes"], ["ENSG1", "ENSG2", "ENSG3"])
    np.testing.assert_array_equal(arrays["gene_symbols"], ["SYMBOL1", "SYMBOL2", "SYMBOL3"])
    # Each string array is sized to its own longest value, as the locked archive stores
    # them: genes <U15 and gene_symbols <U19 there.
    assert arrays["genes"].dtype == np.dtype("<U5")
    assert arrays["gene_symbols"].dtype == np.dtype("<U7")
    np.testing.assert_array_equal(arrays["targets"], ["A", "B"])
    np.testing.assert_array_equal(arrays["pairs"], [[0, 1]])
    np.testing.assert_array_equal(arrays["single_n_cells"], [3, 3])
    np.testing.assert_array_equal(arrays["double_n_cells"], [3])

    baseline = np.log2(np.array([5.0, 4.0, 4.0]))
    np.testing.assert_allclose(arrays["control"], baseline)
    np.testing.assert_allclose(arrays["singles"][0], np.log2([9.0, 2.0, 2.0]) - baseline)
    np.testing.assert_allclose(arrays["singles"][1], np.log2([3.0, 8.0, 2.0]) - baseline)
    np.testing.assert_allclose(arrays["doubles"][0], np.log2([4.0, 4.0, 3.0]) - baseline)
    # The three surviving controls are identical, so their log2 spread is exactly zero.
    np.testing.assert_allclose(arrays["control_sd"], np.zeros(3), atol=0)

    for name in ("singles", "doubles", "control", "control_sd"):
        assert arrays[name].dtype == np.float64
    for name in ("singles_half0", "singles_half1", "doubles_half0", "doubles_half1"):
        assert arrays[name].dtype == np.float32
    assert arrays["pairs"].dtype == np.int64
    assert arrays["single_n_cells"].dtype == np.int32
    assert arrays["double_n_cells"].dtype == np.int32
    assert arrays["singles_half0"].shape == arrays["singles"].shape
    assert arrays["doubles_half1"].shape == arrays["doubles"].shape

    output = capsys.readouterr().out
    assert "Identity filters kept 14 cells (2 guide identities unmapped)" in output
    assert "Library QC [5, 1000] kept 12 of 14 cells" in output
    assert "Built 2 singles, 1 pairs, 3 genes" in output


def test_prepare_data_rejects_a_cohort_that_drifts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    import prepare_data

    write_synthetic_geo(tmp_path, monkeypatch, prepare_data)
    with pytest.raises(ValueError, match="Cohort differs from the recorded run"):
        prepare_data.prepare_data(tmp_path)


@pytest.fixture
def sample():
    rng = np.random.default_rng(12)
    ctx = {
        "singles": rng.normal(size=(9, 40)),
        "control_sd": rng.uniform(0.1, 2, size=40),
        "single_n_cells": rng.integers(4, 150, size=9),
    }
    pairs = np.array([(i, j) for i in range(9) for j in range(i + 1, 9)])
    pairs[::2] = pairs[::2, ::-1]
    y = ctx["singles"][pairs].sum(axis=1) + rng.normal(scale=0.2, size=(len(pairs), 40))
    return ctx, pairs, y


def test_finite_exact_symmetry_with_and_without_support(sample):
    ctx, pairs, y = sample
    model = OpalNormanExpression(ctx)
    zero = model.predict(pairs)
    assert np.isfinite(zero).all()
    np.testing.assert_array_equal(zero, model.predict(pairs[:, ::-1]))

    model.fit(pairs, y)
    supported = OpalNormanExpression(ctx).fit_support(pairs[:, ::-1], y)
    pred = model.predict(pairs)
    assert np.isfinite(pred).all()
    np.testing.assert_array_equal(pred, model.predict(pairs[:, ::-1]))
    np.testing.assert_array_equal(pred, supported.predict(pairs))
    for field, array in model.state_dict().items():
        np.testing.assert_array_equal(array, supported.state_dict()[field])

    model.fit_support([], [])
    np.testing.assert_array_equal(zero, model.predict(pairs))
    assert model.predict([]).shape == (0, len(ctx["control_sd"]))


def test_missing_context_and_checkpoint_inputs(sample, tmp_path):
    ctx, pairs, y = sample
    with pytest.raises(ValueError, match="control_sd"):
        OpalNormanExpression({**ctx, "control_sd": None})
    with pytest.raises(ValueError, match="single_n_cells"):
        OpalNormanExpression({key: value for key, value in ctx.items() if key != "single_n_cells"})
    model = OpalNormanExpression(ctx)
    with pytest.raises(ValueError, match="integer target indices"):
        model.predict(pairs.astype(float))
    with pytest.raises(ValueError, match="out of range"):
        model.predict([[0, -1]])
    with pytest.raises(ValueError, match="support outcomes"):
        model.fit_support(pairs, y[:-1])
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        OpalNormanExpression.from_checkpoint(tmp_path / "missing.npz", ctx)


def test_checkpoint_requires_genes(sample, release_asset):
    ctx, _, _ = sample
    original = release_asset(ASSETS / "opal_v2_norman_dev86.npz")
    with pytest.raises(ValueError, match="input: genes"):
        OpalNormanExpression.from_checkpoint(original, ctx)


def test_checkpoint_rejects_wrong_order_and_hash(tmp_path, release_asset):
    original = release_asset(ASSETS / "opal_v2_norman_dev86.npz")
    with pytest.raises(ValueError, match="genes order"):
        OpalNormanExpression.from_checkpoint(original, {"genes": ["wrong"]})

    damaged = tmp_path / original.name
    damaged.write_bytes(original.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash or file size"):
        OpalNormanExpression.from_checkpoint(damaged, {}, manifest_path=ASSETS / "manifest.json")


def test_synthetic_checkpoint_matches_fresh_fit(tmp_path):
    rng = np.random.default_rng(31)
    ctx = {
        "singles": rng.normal(size=(105, 610)),
        "control_sd": np.ones(610),
        "single_n_cells": np.full(105, 20),
        "genes": [f"gene{i}" for i in range(610)],
        "targets": [f"target{i}" for i in range(105)],
    }
    pairs = np.column_stack((rng.choice(105, size=24, replace=False), rng.integers(0, 105, size=24)))
    outcomes = ctx["singles"][pairs].sum(axis=1) + rng.normal(0, 0.1, size=(24, 610))
    fresh = OpalNormanExpression(ctx).fit(pairs, outcomes)
    expected = fresh.predict(pairs)
    fresh._orient_checkpoint_basis()
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, **fresh.state_dict())
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(
        n_genes=len(ctx["genes"]),
        gene_order_sha256=hashlib.sha256("\n".join(ctx["genes"]).encode()).hexdigest(),
        target_order_sha256=hashlib.sha256("\n".join(ctx["targets"]).encode()).hexdigest(),
        checkpoints={path.name: {
            "n_params": fresh.footprint()["n_params"],
            "n_train_pairs": len(pairs),
            "file_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }},
    )
    path.with_name("manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    restored = OpalNormanExpression.from_checkpoint(path, ctx)
    np.testing.assert_allclose(restored.predict(pairs), expected, rtol=1e-3, atol=5e-4)
    np.testing.assert_array_equal(restored.predict(pairs), restored.predict(pairs[:, ::-1]))


@pytest.mark.skipif(not os.environ.get("OPAL_NORMAN_TEST_DATA"), reason="requires external norman_log2.npz")
@pytest.mark.parametrize(("label", "count"), [("dev86", 86), ("full126", 126)])
def test_original_checkpoint_matches_fresh_fit(label, count, release_asset, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH.parent))
    from prepare_data import verify_pair_order
    from verify_rebuild import verify_checkpoint_parity

    original = release_asset(ASSETS / f"opal_v2_norman_{label}.npz")
    data_path = Path(os.environ["OPAL_NORMAN_TEST_DATA"])
    with np.load(data_path, allow_pickle=False) as data:
        ctx = {k: data[k] for k in ("singles", "control_sd", "single_n_cells", "genes", "targets")}
        pairs, doubles = data["pairs"], data["doubles"]
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    dev_idx = verify_pair_order(pairs, ASSETS, manifest)
    idx = dev_idx if count == 86 else slice(None)
    verify_checkpoint_parity(original, ctx, pairs, doubles, idx)
    with pytest.raises(ValueError, match="targets order"):
        OpalNormanExpression.from_checkpoint(original, {**ctx, "targets": ctx["targets"][::-1]})


def test_shipped_external_splits_match_the_recorded_digest():
    splits_path = BENCH.parent / "exact_5splits.json"
    digest = hashlib.sha256(splits_path.read_bytes()).hexdigest()
    assert digest == "268c221208ace15b32159866454b11b6f7d6068d5a04db62e2a0a43d67f8a694"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    assert sorted(splits, key=int) == ["1", "2", "3", "4", "5"]
    held = 0
    for parts in splits.values():
        assert sorted(parts) == ["test", "val"]
        assert len(parts["test"]) == 31 and len(parts["val"]) == 31
        assert not set(parts["test"]) & set(parts["val"])
        held += len(parts["test"]) + len(parts["val"])
    assert held == 310


def test_external_comparison_recovery_refuses_inputs_inside_the_checkout():
    script = BENCH.parent / "recover_external_comparison.py"
    result = subprocess.run(
        [sys.executable, str(script), "--source-data", str(BENCH.parent / "exact_5splits.json")],
        capture_output=True, text=True)
    assert result.returncode != 0
    assert "must resolve outside the checkout" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.skipif(not os.environ.get("OPAL_AE_SOURCE_DATA"),
                    reason="requires the external Ahlmann-Eltze perturbation_prediction.xlsx")
def test_external_comparison_is_recovered_from_the_published_source_data():
    script = BENCH.parent / "recover_external_comparison.py"
    command = [sys.executable, str(script), "--source-data", os.environ["OPAL_AE_SOURCE_DATA"]]
    if os.environ.get("OPAL_NORMAN_TEST_DATA"):
        command += ["--data", os.environ["OPAL_NORMAN_TEST_DATA"]]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "matches the shipped" in result.stdout
    assert "DIFFERS" not in result.stdout
    if os.environ.get("OPAL_NORMAN_TEST_DATA"):
        assert "302 of 310" in result.stdout
