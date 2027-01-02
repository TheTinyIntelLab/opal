# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the chemical combination model: both predict paths, symmetry, determinism and packaging."""
import contextlib
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.chem import OpalChemSpline, load_weights_export

N_DRUGS, N_CELLS = 20, 12
RANK_SVD, RANK_DD, PAIR_FEATURES, SPLINE_FEATURES = 12, 8, 16, 61


def screen(seed=4021, n_rows=6000, n_drugs=N_DRUGS, n_cells=N_CELLS):
    """A synthetic dose-matrix screen on the NCI-ALMANAC percent-growth scale."""
    rng = np.random.default_rng(seed)
    pairs = np.column_stack([rng.integers(0, n_drugs, n_rows), rng.integers(0, n_drugs, n_rows)])
    cells = rng.integers(0, n_cells, n_rows)
    singles = rng.uniform(-20.0, 120.0, size=(n_rows, 2))
    doses = rng.uniform(-9.0, -3.0, size=(n_rows, 2))
    expected = np.clip(singles[:, 0] * singles[:, 1] / 100.0, -30.0, 110.0)
    outcomes = expected + rng.normal(scale=8.0, size=n_rows)
    return pairs, cells, singles, doses, expected, outcomes


@pytest.fixture(scope="module")
def fitted():
    pairs, cells, singles, doses, expected, outcomes = screen()
    train, test = slice(0, 5000), slice(5000, None)
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(
        pairs[train], cells[train], singles[train], doses[train], expected[train], outcomes[train])
    query = (pairs[test], cells[test], singles[test], doses[test], expected[test])
    return model, query


def swap(query):
    pairs, cells, singles, doses, expected = query
    return pairs[:, ::-1], cells, singles[:, ::-1], doses[:, ::-1], expected


def test_fast_path_matches_the_reference_path(fitted):
    model, query = fitted
    fast = model.predict(*query)
    reference = model.predict(*query, reference=True)
    assert fast.shape == (len(query[0]),) and np.isfinite(fast).all()
    assert np.max(np.abs(fast - reference)) <= 1e-12
    # The fast path is the default, so the two must not be the same call.
    assert model.predict(*query, reference=False) is not fast
    np.testing.assert_array_equal(model.predict(*query, reference=False), fast)


@pytest.mark.parametrize("chunk", [1, 97, 4096, 1 << 20])
def test_chunking_does_not_change_either_path(fitted, chunk):
    # Block size changes how BLAS sums a row's dot products, so agreement is to
    # roundoff rather than bit-exact; repeated calls at one block size are exact.
    model, query = fitted
    for reference in (False, True):
        chunked = model.predict(*query, chunk=chunk, reference=reference)
        np.testing.assert_allclose(chunked, model.predict(*query, reference=reference),
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal(chunked, model.predict(*query, chunk=chunk, reference=reference))


def test_pair_symmetry_under_a_joint_swap(fitted):
    model, query = fitted
    predicted = model.predict(*query)
    assert np.max(np.abs(predicted - model.predict(*swap(query)))) <= 1e-13
    assert np.max(np.abs(model.predict(*query, reference=True)
                         - model.predict(*swap(query), reference=True))) <= 1e-13


def test_a_swapped_fit_learns_the_same_model():
    pairs, cells, singles, doses, expected, outcomes = screen()
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(pairs, cells, singles, doses, expected, outcomes)
    reverse = OpalChemSpline(N_DRUGS, N_CELLS).fit(
        pairs[:, ::-1], cells, singles[:, ::-1], doses[:, ::-1], expected, outcomes)
    query = (pairs, cells, singles, doses, expected)
    assert np.max(np.abs(model.predict(*query) - reverse.predict(*query))) <= 1e-9
    footprint, mirrored = model.footprint(), reverse.footprint()
    # Parameter count and raw bytes are fixed by the layout. The compressed size is
    # not: a weight that rounds to a different float16 moves the archive by bytes,
    # so gzip_bytes is deliberately not asserted here.
    assert footprint["n_params"] == mirrored["n_params"] and footprint["raw_bytes"] == mirrored["raw_bytes"]
    assert model.pair_lut.tolist() == reverse.pair_lut.tolist()
    for name, value in model.state_dict().items():
        # Predictions are what must match. A near-null direction of the stage-1
        # ridge is free to move, so the weights themselves agree only loosely.
        np.testing.assert_allclose(value, reverse.state_dict()[name], rtol=0, atol=1e-6,
                                   err_msg=f"{name} differs under a swapped fit")


def test_fits_and_predictions_are_bit_identical_when_repeated():
    arrays = screen()
    first = OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays)
    second = OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays)
    for name, value in first.state_dict().items():
        np.testing.assert_array_equal(value, second.state_dict()[name])
    assert first.footprint() == second.footprint()
    query = arrays[:5]
    np.testing.assert_array_equal(first.predict(*query), second.predict(*query))
    np.testing.assert_array_equal(first.predict(*query), first.predict(*query))
    digest = hashlib.sha256(first.predict(*query).tobytes()).hexdigest()
    assert hashlib.sha256(second.predict(*query).tobytes()).hexdigest() == digest


def test_footprint_counts_only_the_stored_parameters(fitted):
    model, _ = fitted
    state = model.state_dict()
    footprint = model.footprint()
    n_pairs = int(np.count_nonzero(model.pair_lut >= 0))
    expected = (SPLINE_FEATURES + 8 * RANK_SVD + 7 * N_DRUGS + 7 * N_CELLS      # stage-1 weights
                + (N_DRUGS + N_CELLS) * RANK_SVD                               # monotherapy embeddings
                + N_DRUGS * RANK_DD + RANK_DD                                  # drug-by-drug residual
                + n_pairs * PAIR_FEATURES)                                     # one spline per observed pair
    assert footprint["n_params"] == expected
    assert footprint["n_params"] == sum(v.size for k, v in state.items() if k != "pair_lut")
    assert state["pair_lut"].dtype == np.int32 and state["pair_lut"].size == N_DRUGS * N_DRUGS
    assert 0 < footprint["gzip_bytes"] < footprint["raw_bytes"]


def test_unobserved_drug_pairs_fall_back_to_the_shared_model():
    pairs, cells, singles, doses, expected, outcomes = screen()
    held_out = (pairs.min(axis=1) == 0) & (pairs.max(axis=1) == 1)
    assert held_out.any(), "the fixture must contain the held-out pair"
    train = ~held_out
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(
        pairs[train], cells[train], singles[train], doses[train], expected[train], outcomes[train])
    canonical = pairs[held_out].min(axis=1) * N_DRUGS + pairs[held_out].max(axis=1)
    assert (model.pair_lut[canonical] == -1).all()
    query = (pairs[held_out], cells[held_out], singles[held_out], doses[held_out], expected[held_out])
    unseen = model.predict(*query)
    assert np.isfinite(unseen).all()
    assert np.max(np.abs(unseen - model.predict(*query, reference=True))) <= 1e-12
    assert np.max(np.abs(unseen - model.predict(*swap(query)))) <= 1e-13


def test_a_short_singular_spectrum_truncates_the_embedding():
    # Fewer cell lines than the requested rank: the folded stage-1 layout must follow.
    n_drugs, n_cells = 6, 4
    arrays = screen(seed=11, n_rows=900, n_drugs=n_drugs, n_cells=n_cells)
    model = OpalChemSpline(n_drugs, n_cells).fit(*arrays)
    assert model.drug_emb.shape == (n_drugs, n_cells) and model.cell_emb.shape == (n_cells, n_cells)
    query = arrays[:5]
    assert np.max(np.abs(model.predict(*query) - model.predict(*query, reference=True))) <= 1e-12
    assert np.max(np.abs(model.predict(*query) - model.predict(*swap(query)))) <= 1e-13


def test_empty_queries_and_an_empty_fit():
    arrays = screen(seed=77, n_rows=800)
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays)
    assert model.predict([], [], [], [], []).shape == (0,)
    assert model.predict([], [], [], [], [], reference=True).shape == (0,)
    with pytest.raises(ValueError, match="at least one measured combination"):
        OpalChemSpline(N_DRUGS, N_CELLS).fit([], [], [], [], [], [])


def test_a_failed_fit_leaves_no_usable_model():
    """A fit that raises part-way must not leave the previous one answering.

    `fit` updates the stages in order, so an exception after the embeddings are
    rebuilt used to leave them beside the previous fit's folded tables, which
    `predict` mixes. It answered with finite numbers that were wrong.
    """
    *first, outcomes = screen()
    *second, other = screen(seed=99)
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(*first, outcomes)
    before = model.predict(*first)

    def explode(*args, **kwargs):
        raise MemoryError("design matrix")

    original, model._stage1_X = model._stage1_X, explode
    with pytest.raises(MemoryError):
        model.fit(*second, other)
    model._stage1_X = original

    for call in (lambda: model.predict(*first), model.state_dict, model.footprint):
        with pytest.raises(ValueError, match="fit the model before"):
            call()
    assert np.array_equal(model.fit(*first, outcomes).predict(*first), before)


def test_predict_and_state_require_a_fit():
    model = OpalChemSpline(N_DRUGS, N_CELLS)
    pairs, cells, singles, doses, expected, _ = screen(seed=3, n_rows=10)
    with pytest.raises(ValueError, match="before predicting"):
        model.predict(pairs, cells, singles, doses, expected)
    with pytest.raises(ValueError, match="before reading its state"):
        model.state_dict()
    with pytest.raises(ValueError, match="before reading its state"):
        model.footprint()


@pytest.mark.parametrize(("n_drugs", "n_cells"), [(0, 4), (4, 0), (-1, 4), (2.5, 4)])
def test_rejects_an_invalid_vocabulary(n_drugs, n_cells):
    with pytest.raises(ValueError, match="positive integers"):
        OpalChemSpline(n_drugs, n_cells)


@pytest.mark.parametrize("rank", ["rank_svd", "rank_dd"])
def test_rejects_an_invalid_rank(rank):
    with pytest.raises(ValueError, match="positive integers"):
        OpalChemSpline(N_DRUGS, N_CELLS, **{rank: 0})


@pytest.mark.parametrize("penalty", ["lam_stage1", "lam_dd", "tau_pair"])
@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_rejects_an_invalid_penalty(penalty, value):
    with pytest.raises(ValueError, match="penalty"):
        OpalChemSpline(N_DRUGS, N_CELLS, **{penalty: value})


@pytest.mark.parametrize("penalty", ["lam_stage1", "tau_pair"])
def test_rejects_a_zero_ridge_penalty(penalty):
    """Zero there is singular, not unregularized, so it fails at construction."""
    with pytest.raises(ValueError, match="finite, positive ridge penalty"):
        OpalChemSpline(N_DRUGS, N_CELLS, **{penalty: 0.0})


def test_a_zero_drug_penalty_shrinks_null_eigenvalues_to_zero():
    """With lam_dd = 0 and no stage-1 residual, stage 2 must not divide 0 by 0."""
    pairs, cells, singles, doses, expected, _ = screen()
    model = OpalChemSpline(N_DRUGS, N_CELLS, lam_dd=0.0).fit(
        pairs, cells, singles, doses, expected, expected.copy())
    assert np.isfinite(model.dd_evals).all()
    for path in (False, True):
        predictions = model.predict(pairs, cells, singles, doses, expected, reference=path)
        assert np.isfinite(predictions).all()


@pytest.mark.parametrize(("field", "value", "error"), [
    ("pairs", np.zeros((10, 2)), "integer indices"),
    ("pairs", np.zeros(10, dtype=np.int64), r"shape \(n_rows, 2\)"),
    ("pairs", np.full((10, 2), N_DRUGS, dtype=np.int64), "out of range"),
    ("pairs", -np.ones((10, 2), dtype=np.int64), "out of range"),
    ("cells", np.zeros(10), "integer indices"),
    ("cells", np.zeros(9, dtype=np.int64), r"shape \(n_rows,\) matching pairs"),
    ("cells", np.full(10, N_CELLS, dtype=np.int64), "out of range"),
    ("singles", np.zeros((10, 3)), r"singles must be a finite array of shape \(n_rows, 2\)"),
    ("singles", np.full((10, 2), np.nan), "singles must be a finite array"),
    ("doses", np.full((10, 2), np.inf), "doses must be a finite array"),
    ("doses", np.zeros(10), r"doses must be a finite array of shape \(n_rows, 2\)"),
    ("expected", np.full(10, np.nan), "expected must be a finite array"),
    ("expected", np.zeros((10, 2)), r"expected must be a finite array of shape \(n_rows,\)"),
])
def test_rejects_malformed_rows(field, value, error):
    arrays = screen(seed=5, n_rows=900)
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays)
    names = ("pairs", "cells", "singles", "doses", "expected")
    query = dict(zip(names, (a[:10] for a in arrays[:5])))
    query[field] = value
    with pytest.raises(ValueError, match=error):
        model.predict(*(query[name] for name in names))
    with pytest.raises(ValueError, match=error):
        OpalChemSpline(N_DRUGS, N_CELLS).fit(*(query[name] for name in names), arrays[5][:10])


def test_rejects_mismatched_outcomes_and_chunk():
    arrays = screen(seed=9, n_rows=900)
    with pytest.raises(ValueError, match="outcomes must be a finite array"):
        OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays[:5], arrays[5][:-1])
    model = OpalChemSpline(N_DRUGS, N_CELLS).fit(*arrays)
    for chunk in (0, -1, 2.5):
        with pytest.raises(ValueError, match="chunk must be a positive integer"):
            model.predict(*arrays[:5], chunk=chunk)


def test_the_preregistration_matches_its_lock():
    directory = ROOT / "tools" / "chem"
    lock = json.loads((directory / "PREREGISTRATION_CHEM_V5_SURFACE.sha256.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((directory / "PREREGISTRATION_CHEM_V5_SURFACE.md").read_bytes()).hexdigest()
    assert digest == lock["sha256"]
    recorded = json.loads((ROOT / "docs/chem/receipts/results_chem_v5_surface.json").read_text(encoding="utf-8"))
    assert recorded["preregistration_sha256"] == lock["sha256"]


def test_the_receipts_record_the_published_numbers():
    receipts = ROOT / "docs" / "chem" / "receipts"
    sealed = json.loads((receipts / "results_chem_v5_surface.json").read_text(encoding="utf-8"))
    promoted = {
        "scenario_B_primary_GroupKFold_mat_id": 8.911524619619684,
        "scenario_B_secondary_balanced_unseen_matrix": 8.531122644951292,
        "scenario_C_unseen_pair": 9.612414320777797,
    }
    for split, rmse in promoted.items():
        entry = sealed[split]["opal_v4_spline_fast"]
        assert entry["rmse"]["mean"] == rmse
        assert entry["max_ref_diff"] <= 1e-12 and entry["max_symmetry_err"] <= 1e-13
    for name in ("bitexact_seed0.json", "bitexact_seed999.json"):
        replay = json.loads((receipts / name).read_text(encoding="utf-8"))
        for split in ("scenB_primary", "scenB_balanced", "scenC_unseen_pair"):
            fold = replay["h1_full_3splits"][split]
            assert fold["max_ref_diff"] <= 1e-12 and fold["max_sym_err"] <= 1e-13


@pytest.mark.parametrize("kind", ["sdist", "wheel"])
def test_the_packages_carry_the_chemical_track(tmp_path, kind):
    pytest.importorskip("build")
    # The build runs without isolation so it needs no network; that needs the
    # backend in this interpreter, and Python 3.12 no longer bundles setuptools.
    pytest.importorskip("setuptools")
    if (ROOT / "PKG-INFO").is_file():
        pytest.skip("already built from a source distribution")
    # A clean source tree keeps setuptools from reusing stale sdist or wheel metadata.
    source = tmp_path / "source"
    shutil.copytree(
        ROOT, source,
        ignore=shutil.ignore_patterns(".git", "*.egg-info", "build", "dist",
                                      ".venv", ".pytest_cache", "__pycache__"),
    )
    built = subprocess.run(
        [sys.executable, "-m", "build", f"--{kind}", "--no-isolation", "--outdir", str(tmp_path)],
        cwd=source, capture_output=True, text=True)
    if built.returncode:
        pytest.fail(f"building the {kind} failed:\n{built.stdout[-2000:]}\n{built.stderr[-2000:]}")
    if kind == "wheel":
        package = next(tmp_path.glob("*.whl"))
        with zipfile.ZipFile(package) as archive:
            names = {name for name in archive.namelist()}
            module = archive.read("opal/chem.py")
        assert "opal/chem.py" in names
    else:
        package = next(tmp_path.glob("*.tar.gz"))
        with tarfile.open(package) as archive:
            prefix = archive.getnames()[0].split("/")[0] + "/"
            names = {name.removeprefix(prefix) for name in archive.getnames()}
            module = archive.extractfile(prefix + "src/chem.py").read()
        for name in ("src/chem.py", "tests/test_chem.py",
                     "tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md",
                     "tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json",
                     "docs/chem/MODEL_CARD.md", "docs/chem/RESEARCH_RECORD.md",
                     "docs/chem/receipts/results_chem_v5_surface.json",
                     "docs/chem/receipts/bitexact_seed0.json",
                     "docs/chem/receipts/bitexact_seed999.json"):
            assert name in names, f"{name} is missing from the source distribution"
    assert module == (ROOT / "src" / "chem.py").read_bytes()
    assert not any(name.endswith(".npz") for name in names)

def test_released_checkpoint_loads_and_predicts(release_asset):
    """The shipped weights restore a model that takes the same fast path."""
    path = release_asset(ROOT / "release-assets/chem/opal_v2_chem_weights.npz")
    digests = dict(
        line.split()[::-1] for line in
        (ROOT / "release-assets/chem/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digests[path.name]

    manifest = json.loads((ROOT / "release-assets/chem/manifest.json").read_text(encoding="utf-8"))
    model = OpalChemSpline(manifest["fitted_on"]["drugs"], manifest["fitted_on"]["cells"])
    model.load_state_dict(load_weights_export(path))
    # n_params, raw_bytes and index_bytes are fixed by the array layout. gzip_bytes is
    # not: it moves by a few bytes between zlib builds, which is why it is recorded in
    # the manifest rather than asserted here.
    footprint = model.footprint()
    recorded = manifest["deployment_footprint"]
    for key in ("n_params", "raw_bytes", "index_bytes"):
        assert footprint[key] == recorded[key], key
    assert 0 < footprint["gzip_bytes"] < footprint["raw_bytes"]
    assert path.stat().st_size == manifest["file_bytes"]

    rng = np.random.default_rng(8)
    rows = 512
    pairs = np.column_stack([rng.integers(0, manifest["fitted_on"]["drugs"], rows),
                             rng.integers(0, manifest["fitted_on"]["drugs"], rows)])
    cells = rng.integers(0, manifest["fitted_on"]["cells"], rows)
    singles = rng.uniform(-20.0, 120.0, size=(rows, 2))
    doses = rng.uniform(-9.0, -3.0, size=(rows, 2))
    expected = np.clip(singles[:, 0] * singles[:, 1] / 100.0, -30.0, 110.0)

    fast = model.predict(pairs, cells, singles, doses, expected)
    reference = model.predict(pairs, cells, singles, doses, expected, reference=True)
    assert np.isfinite(fast).all()
    np.testing.assert_allclose(fast, reference, atol=1e-9, rtol=0)
    # Swapping the two drugs must not change the answer, to the same 1e-13 the rest
    # of the suite holds the fitted model to.
    swapped = model.predict(pairs[:, ::-1], cells, singles[:, ::-1], doses[:, ::-1], expected)
    assert np.max(np.abs(fast - swapped)) <= 1e-13


def test_an_incomplete_checkpoint_is_rejected():
    with pytest.raises(ValueError, match="missing"):
        OpalChemSpline(N_DRUGS, N_CELLS).load_state_dict({"w1": np.zeros(3)})


def _build_three_splits():
    """Load the chem replay helper under its own module name, without running its CLI.

    tools/chem/reproduce.py and tools/norman/reproduce.py share a file name, so importing
    either as plain "reproduce" would put it in sys.modules and the other suite would then
    import the wrong one. Loading it from its path under a distinct name avoids that.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "opal_chem_reproduce", ROOT / "tools" / "chem" / "reproduce.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_three_splits, module.sha_seed


@contextlib.contextmanager
def _without_leaking_sklearn():
    """Keep scikit-learn out of sys.modules for the rest of the session.

    The three sealed splits are built with GroupKFold, so exercising them has to import
    scikit-learn. test_fewshot asserts that loading and predicting from the shipped weights
    leaves "sklearn" and "lightgbm" absent from sys.modules, and this file sorts first, so
    without this the import here would fail that check instead of the inference path.
    """
    before = set(sys.modules)
    try:
        yield
    finally:
        for name in set(sys.modules) - before:
            if name.split(".")[0] in {"sklearn", "lightgbm", "joblib", "threadpoolctl", "scipy"}:
                sys.modules.pop(name, None)


def _synthetic_cohort(rows=4000, n_drugs=12, n_cells=8, seed=7):
    rng = np.random.default_rng(seed)
    drug_a = rng.integers(0, n_drugs, rows).astype("<i4")
    drug_b = rng.integers(0, n_drugs, rows).astype("<i4")
    cell_index = rng.integers(0, n_cells, rows).astype("<i4")
    outcomes = rng.uniform(-20.0, 120.0, rows)
    return drug_a, drug_b, cell_index, outcomes, n_drugs, n_cells


def test_the_three_sealed_splits_never_leak_a_group():
    build_three_splits, _ = _build_three_splits()
    drug_a, drug_b, cell_index, outcomes, n_drugs, n_cells = _synthetic_cohort()

    with _without_leaking_sklearn():
        # Not a release dependency, so skip where absent. Inside the context, so that the
        # import this performs is cleaned up along with the one build_three_splits makes.
        pytest.importorskip("sklearn")
        bundle = build_three_splits(drug_a, drug_b, cell_index, outcomes, n_drugs, n_cells)
    assert [name for name, _, _ in bundle] == [
        "scenario_B_primary_GroupKFold_mat_id",
        "scenario_B_secondary_balanced_unseen_matrix",
        "scenario_C_unseen_pair",
    ]
    for name, folds, groups in bundle:
        assert len(folds) == 5, name
        covered = np.zeros(len(outcomes), dtype=bool)
        for train_idx, test_idx in folds:
            # The guard inside build_three_splits must hold, and every row is tested once.
            assert not set(groups[train_idx].tolist()) & set(groups[test_idx].tolist()), name
            assert not covered[test_idx].any(), name
            covered[test_idx] = True
        assert covered.all(), name


def test_the_balanced_split_seed_is_fixed_and_reproducible():
    build_three_splits, sha_seed = _build_three_splits()
    # The seed is the first four bytes of the SHA-256 of the registered label. This part
    # needs no scikit-learn, so it is checked before skipping.
    assert sha_seed("nci_scenB_balanced_5fold") == int.from_bytes(
        hashlib.sha256(b"nci_scenB_balanced_5fold").digest()[:4], "little")
    assert sha_seed("nci_scenB_balanced_5fold") != sha_seed("nci_scenB_balanced_5folds")

    args = _synthetic_cohort()
    with _without_leaking_sklearn():
        pytest.importorskip("sklearn")
        first = build_three_splits(*args)[1][1]
        second = build_three_splits(*args)[1][1]
    for (train_a, test_a), (train_b, test_b) in zip(first, second, strict=True):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
