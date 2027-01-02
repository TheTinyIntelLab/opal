# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the installed API contract and the historical EmeraldBay artifacts."""
import hashlib
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "tools/use_checkout.py"))
from opal.emeraldbay import OpalEmeraldBay, WEIGHTS_SHA256, load_weights_export


@pytest.fixture
def screen():
    rng = np.random.default_rng(275)
    contexts = ("a", "b", "c", "target")
    drugs = ("alpha", "beta", "gamma")
    n_genes = 12
    singles = {c: {(d, dose): rng.normal(size=n_genes) for d in drugs for dose in (1.0, 2.0)}
               for c in contexts}

    def estimate_single(context, drug, dose, *, mode, hill_n):
        assert mode == "hill" and hill_n == 0.75
        return dose * singles[context][(drug, 1.0)]

    dataset = SimpleNamespace(
        n_genes=n_genes, singles=singles, estimate_single=estimate_single,
        controls={c: rng.normal(size=n_genes) for c in contexts},
        drug_feats={d: rng.normal(size=8) for d in drugs},
    )

    def record(context, a, b):
        ya = singles[context][a]
        yb = singles[context][b]
        if a == b:  # Repeated treatment labels can carry distinct observed profiles.
            yb = yb + 0.1
        return {
            "context": context,
            "drug_a": a[0], "dose_a": a[1], "y_a": ya,
            "drug_b": b[0], "dose_b": b[1], "y_b": yb,
            "y": ya + 0.5 * yb + rng.normal(scale=0.1, size=n_genes),
        }

    pairs = [(("beta", 1.0), ("alpha", 2.0)), (("gamma", 2.0), ("gamma", 1.0)),
             (("gamma", 1.0), ("gamma", 1.0)), (("alpha", 1.0), ("beta", 1.0))]
    training = [record(c, a, b) for c in contexts[:-1] for a, b in pairs]
    support = [record("target", a, b) for a, b in pairs[:2]]
    query = [record("target", a, b) for a, b in pairs[2:]] + [{
        "context": "target", "drug_a": "gamma", "drug_b": "alpha",
        "dose_a": 1.25, "dose_b": 1.75,
    }]
    return dataset, training, support, query


def reversed_pairs(records):
    swapped = []
    for record in records:
        row = record.copy()
        for field in ("drug", "dose", "y"):
            left, right = f"{field}_a", f"{field}_b"
            if left in row:
                row[left], row[right] = row[right], row[left]
        swapped.append(row)
    return swapped


def test_exact_symmetry_in_fit_adapt_and_predict(screen):
    dataset, training, support, query = screen
    reversed_query = reversed_pairs(query)
    model = OpalEmeraldBay(dataset).fit(training)
    reversed_model = OpalEmeraldBay(dataset=dataset).fit(reversed_pairs(training))

    zero_shot = model.predict(query)
    assert zero_shot.shape == (len(query), dataset.n_genes)
    assert np.isfinite(zero_shot).all()
    assert model.predict(reversed_query).tobytes() == zero_shot.tobytes()
    assert reversed_model.predict(query).tobytes() == zero_shot.tobytes()
    assert reversed_model.predict(reversed_query).tobytes() == zero_shot.tobytes()

    adapted = model.adapt(support).predict(query)
    assert np.isfinite(adapted).all()
    assert adapted.tobytes() != zero_shot.tobytes()
    assert model.predict(reversed_query).tobytes() == adapted.tobytes()
    reversed_model.adapt(reversed_pairs(support))
    assert reversed_model.predict(query).tobytes() == adapted.tobytes()
    assert reversed_model.predict(reversed_query).tobytes() == adapted.tobytes()
    model.reset_adapt()
    assert model.predict(query).tobytes() == zero_shot.tobytes()
    reversed_model.fit(training)
    assert reversed_model.predict(query).tobytes() == zero_shot.tobytes()


def test_missing_fit_or_partner_profile(screen):
    dataset, training, support, query = screen
    model = OpalEmeraldBay(dataset)
    with pytest.raises(ValueError, match="before predicting"):
        model.predict(query)
    with pytest.raises(ValueError, match="before adapting"):
        model.adapt(support)
    with pytest.raises(ValueError, match="at least one training record"):
        model.fit([])
    model.fit(training)
    incomplete = {key: value for key, value in query[0].items() if key != "y_b"}
    with pytest.raises(ValueError, match="both single-drug vectors"):
        model.predict([incomplete])
    assert model.predict([]).shape == (0, dataset.n_genes)


def test_invalid_support_outcome_does_not_change_adaptation(screen):
    dataset, training, support, query = screen
    model = OpalEmeraldBay(dataset).fit(training).adapt(support)
    expected = model.predict(query)
    bad_support = [{**support[0], "y": support[0]["y"][:, None]}]
    with pytest.raises(ValueError, match="y must be a finite expression vector"):
        model.adapt(bad_support)
    np.testing.assert_array_equal(model.predict(query), expected)


@pytest.mark.parametrize("corrupt", [
    lambda y: None, lambda y: 0.0, lambda y: "not numeric", lambda y: {"gene": 1.0},
    lambda y: y[:-1], lambda y: [y, y[:-1]], lambda y: np.where(np.arange(y.size) == 3, np.nan, y),
    lambda y: y + 1j,
], ids=["none", "scalar", "string", "mapping", "short", "ragged", "nan", "complex"])
def test_invalid_outcomes_leave_fit_and_adaptation_unchanged(screen, corrupt):
    dataset, training, support, query = screen
    model = OpalEmeraldBay(dataset).fit(training).adapt(support)
    expected = model.predict(query)
    bad = {**support[0], "y": corrupt(support[0]["y"])}
    with pytest.raises(ValueError, match="y must be a finite expression vector"):
        model.adapt([support[1], bad])
    with pytest.raises(ValueError, match="y must be a finite expression vector"):
        model.fit([*training, bad])
    missing = {key: value for key, value in support[0].items() if key != "y"}
    with pytest.raises(ValueError, match="y must be a finite expression vector"):
        model.adapt([missing])
    np.testing.assert_array_equal(model.predict(query), expected)


def test_rejects_malformed_single_profiles(screen):
    dataset, training, support, query = screen
    model = OpalEmeraldBay(dataset).fit(training)
    expected = model.predict(query)
    with pytest.raises(ValueError, match="y_a must be a finite expression vector"):
        model.predict([{**query[0], "y_a": 0.0}])
    with pytest.raises(ValueError, match="y_b must be a finite expression vector"):
        model.predict([{**query[0], "y_b": np.append(query[0]["y_b"], 0.0)}])
    with pytest.raises(ValueError, match="y_a must be a finite expression vector"):
        model.adapt([{**support[0], "y_a": np.full(dataset.n_genes, np.inf)}])
    with pytest.raises(ValueError, match="y_b must be a finite expression vector"):
        model.fit([*training, {**training[0], "y_b": training[0]["y_b"][None, :]}])
    np.testing.assert_array_equal(model.predict(query), expected)

    estimate = dataset.estimate_single
    dataset.estimate_single = lambda *args, **kwargs: np.full(dataset.n_genes, np.nan)
    with pytest.raises(ValueError, match="estimated y_a must be a finite expression vector"):
        model.predict(query[-1:])
    dataset.estimate_single = lambda *args, **kwargs: estimate(*args, **kwargs)[:-1]
    with pytest.raises(ValueError, match="estimated y_a must be a finite expression vector"):
        model.predict(query[-1:])
    dataset.estimate_single = estimate
    np.testing.assert_array_equal(model.predict(query), expected)


def test_loads_verified_real_fp16_export(tmp_path, release_asset):
    path = release_asset(ROOT / "release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz")
    arrays = load_weights_export(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA256
    assert path.stat().st_size == 130_046
    assert arrays["Us"].shape == (1024, 24)
    assert arrays["W_phys"].shape == (1024, 7)
    assert arrays["W_res"].shape == (103, 24)
    assert all(array.dtype == np.float16 and np.isfinite(array).all() for array in arrays.values())
    assert sum(array.size for array in arrays.values()) == 70_140
    assert sum(array.nbytes for array in arrays.values()) == 140_280

    corrupt = tmp_path / path.name
    corrupt.write_bytes(path.read_bytes() + b"unexpected trailing bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_weights_export(corrupt)


def test_rejects_missing_weights_export(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_weights_export(tmp_path / "missing.npz")


def test_footprint_counts_omitted_fitted_arrays(screen):
    dataset, training, _, _ = screen
    model = OpalEmeraldBay(dataset).fit(training)
    exported = model.weight_arrays_fp16()
    assert "mu_drug_z" not in exported
    learned = [*exported.values(), *model.mu_drug_z.values(), model.w_glob, model.c_mean,
               model.f_mean, model.tr_sigs, model.tr_doses, model.x_mean, model.x_std, model.res_z_var]
    assert model.mu_drug_z
    n_params = sum(array.size for array in learned)
    footprint = model.footprint()
    assert footprint["n_params"] == n_params
    assert footprint["raw_bytes"] == n_params * np.dtype(np.float16).itemsize


@pytest.mark.parametrize(("cap", "limit", "error", "message"), [
    ("CAP_CPU_S", 0.25, TimeoutError, "wall-clock limit"),
    ("CAP_RAM_MB", 1, MemoryError, "RAM limit"),
])
def test_replay_watchdog_stops_worker(monkeypatch, cap, limit, error, message):
    pytest.importorskip("psutil")
    monkeypatch.syspath_prepend(str(ROOT / "tools/emeraldbay"))
    import harness

    monkeypatch.setattr(harness, cap, limit)
    with pytest.raises(error, match=message):
        harness.run_capped(time.sleep, 30)


@pytest.mark.parametrize("existing", [False, True])
def test_replay_rejects_missing_or_unverified_input(tmp_path, existing):
    script = ROOT / "tools/emeraldbay/REPRODUCE.py"
    path = tmp_path / "emeraldbay_full_2048.npz"
    if existing:
        path.write_bytes(b"wrong aggregate export")
    result = subprocess.run([
        sys.executable, str(script), "--data-npz", str(path), "--group-counts", "missing.parquet",
        "--drug-metadata", "drug.parquet", "--cell-line-metadata", "cell.parquet",
    ], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert ("SHA-256 mismatch" if existing else "missing replay input") in result.stderr
    assert path.name in result.stderr


# A five-token, five-cell stand-in for the upstream shards. Token 4 carries the strongest
# control signal but has no Ensembl id, so gene selection must never reach it.
SYNTHETIC_CELLS = [
    ("L1", "[('DMSO_TF', 0.0, 'uM')]", [0, 1, 3, 4], [1.0, 4.0, 2.0, 8.0]),
    ("L1", "[('DMSO_TF', 0.0, 'uM')]", [0, 1, 3, 4], [1.0, 4.0, 2.0, 8.0]),
    ("L1", "[('drugX', 1.0, 'uM')]", [0, 2], [5.0, 5.0]),
    ("L1", "[('DMSO_TF', 0.0, 'uM')]", [], []),
    ("L2", "[('drugY', 3.0, 'uM')]", [1], [3.0]),
]
# summary_statistics fixes the first three group ids; L2/drugY is only met in the shard.
SYNTHETIC_SUMMARY = [
    ("L1", "[('drugX', 1.0, 'uM')]"),
    ("L1", "[('DMSO_TF', 0.0, 'uM')]"),
    ("L1", "[('DMSO_T0', 0.0, 'uM')]"),
]


def _write_synthetic_upstream(directory):
    """Lay down the two metadata Parquets and one shard, returning their directory."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata = directory / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "token_id": [0, 1, 2, 3, 4],
        "ensembl_id": ["ENSG0", "ENSG1", "ENSG2", "ENSG3", None],
        "gene_symbol": ["SYM0", "SYM1", "SYM2", "SYM3", None],
    }).to_parquet(metadata / "gene_metadata.parquet", index=False)
    pd.DataFrame({
        "cell_line": [line for line, _ in SYNTHETIC_SUMMARY],
        "condition": [condition for _, condition in SYNTHETIC_SUMMARY],
    }).to_parquet(metadata / "summary_statistics.parquet", index=False)

    shard = directory / "shard.parquet"
    pq.write_table(pa.table({
        "genes": pa.array([genes for *_, genes, _ in SYNTHETIC_CELLS], type=pa.list_(pa.int32())),
        "expressions": pa.array([values for *_, values in SYNTHETIC_CELLS],
                                type=pa.list_(pa.float32())),
        "cell_line": pa.array([line for line, *_ in SYNTHETIC_CELLS]),
        "drugname_drugconc": pa.array([condition for _, condition, *_ in SYNTHETIC_CELLS]),
    }), shard)
    return metadata, shard


def _builder(monkeypatch):
    """Load the EmeraldBay builder under its own module name.

    Both tracks ship a prepare_data.py, so importing either by its plain name would leave
    the other shadowed in sys.modules for the rest of the session.
    """
    monkeypatch.syspath_prepend(str(ROOT / "tools/emeraldbay"))
    spec = importlib.util.spec_from_file_location(
        "opal_emeraldbay_prepare_data", ROOT / "tools/emeraldbay/prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_treatment_lists_canonicalize_independently_of_their_order(monkeypatch):
    prepare_data = _builder(monkeypatch)
    first = prepare_data.canonical_condition("[('B', 2.0, 'uM'), ('A', 1.0, 'uM')]")
    assert first == prepare_data.canonical_condition("[('A', 1.0, 'uM'), ('B', 2.0, 'uM')]")
    assert first == '[["A", 1.0, "uM"], ["B", 2.0, "uM"]]'
    # The vehicle control has to canonicalize to the exact string the group flag compares to.
    import json
    assert prepare_data.canonical_condition("[('DMSO_TF', 0, 'uM')]") == json.dumps(
        prepare_data.VEHICLE_CONTROL)


def test_shard_manifest_covers_the_pinned_revision(monkeypatch):
    prepare_data = _builder(monkeypatch)
    records = prepare_data.shard_records()
    assert len(records) == 116
    assert [record["path"] for record in records] == sorted(r["path"] for r in records)
    assert sum(record["bytes"] for record in records) == 57_710_195_953
    assert all(len(record["sha256"]) == 64 for record in records)


def test_shard_digest_mismatch_is_refused(tmp_path, monkeypatch):
    prepare_data = _builder(monkeypatch)
    shard = tmp_path / "train-00000-of-00116.parquet"
    shard.write_bytes(b"not the recorded shard")
    record = {"path": "expression_data/train-00000-of-00116.parquet",
              "bytes": shard.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="Shard SHA-256 mismatch"):
        prepare_data.fetch_shard(record, tmp_path)


def test_aggregate_builds_the_recorded_members_from_a_synthetic_shard(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    prepare_data = _builder(monkeypatch)
    # Three of four eligible tokens, two of them marked, so the ranking and the mask both
    # have to be right; the real run selects 2,048 of 63,287 and marks 1,024.
    monkeypatch.setattr(prepare_data, "SELECTED_TOKENS", 3)
    monkeypatch.setattr(prepare_data, "MARKED_TOKENS", 2)
    metadata, shard = _write_synthetic_upstream(tmp_path)

    arrays, groups, aggregator = prepare_data.aggregate(
        metadata, tmp_path / "scratch", local_shards=[shard])

    assert list(arrays) == list(prepare_data.ARCHIVE_MEMBERS)
    assert aggregator.valid_cells == 4 and aggregator.invalid_cells == 1
    # summary_statistics seeds the first three ids; L2/drugY is appended where it was met.
    assert aggregator.keys[0][0] == "L1" and "drugX" in aggregator.keys[0][1]
    assert aggregator.keys[3][0] == "L2"
    np.testing.assert_array_equal(arrays["counts"], [1, 2, 0, 1])
    assert list(groups["is_dmso_tf"]) == [False, True, False, False]
    assert list(groups["is_dmso_t0"]) == [False, False, True, False]
    assert list(groups["arity"]) == [1, 1, 1, 1]

    # Token 4 outranks everything in the controls and is still absent: no Ensembl id.
    np.testing.assert_array_equal(arrays["tokens"], [0, 1, 3])
    np.testing.assert_array_equal(arrays["genes_ensembl"], ["ENSG0", "ENSG1", "ENSG3"])
    np.testing.assert_array_equal(arrays["genes_symbol"], ["SYM0", "SYM1", "SYM3"])
    np.testing.assert_array_equal(arrays["top1024_mask"], [False, True, True])

    # Counts are normalized to 10,000 per cell and logged, then averaged over the group.
    control = np.log2(1.0 + np.array([1.0, 4.0, 2.0]) * 10_000.0 / 15.0)
    np.testing.assert_allclose(arrays["means"][1], control, rtol=1e-6)
    np.testing.assert_allclose(arrays["control_score_2048"], 2.0 * control, rtol=1e-6)
    treated = np.array([np.log2(1.0 + 5.0 * 1000.0), 0.0, 0.0])
    np.testing.assert_allclose(arrays["means"][0], treated, rtol=1e-6)
    # The seeded group that no cell landed in keeps a zero row rather than dividing by zero.
    np.testing.assert_array_equal(arrays["means"][2], np.zeros(3, dtype=np.float32))
    assert arrays["means"].dtype == np.float32 and arrays["counts"].dtype == np.int64


def test_gene_ranking_refuses_a_run_without_vehicle_controls(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    prepare_data = _builder(monkeypatch)
    import pandas as pd

    groups = pd.DataFrame({"is_dmso_tf": [False, False]})
    eligible = pd.DataFrame({"token_id": [0], "ensembl_id": ["ENSG0"], "gene_symbol": ["SYM0"]})
    with pytest.raises(ValueError, match="No vehicle-control group"):
        prepare_data.select_genes(np.zeros((2, 1), dtype=np.float32), groups, eligible)


def test_emeraldbay_writer_fixes_member_order_and_platform(tmp_path, monkeypatch):
    import zipfile

    prepare_data = _builder(monkeypatch)
    arrays = {name: np.arange(2, dtype=np.float32) for name in prepare_data.ARCHIVE_MEMBERS}
    arrays["genes_ensembl"] = np.array(["ENSG0", "ENSG1"])
    path = tmp_path / "emeraldbay_full_2048.npz"
    prepare_data.write_archive(path, arrays)
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
    assert [info.filename for info in infos] == [f"{n}.npy" for n in prepare_data.ARCHIVE_MEMBERS]
    assert {info.create_system for info in infos} == {3}
    with np.load(path) as loaded:
        np.testing.assert_array_equal(loaded["genes_ensembl"], ["ENSG0", "ENSG1"])
