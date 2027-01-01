# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.growth import OpalGrowthCoComplex, OpalGrowthColdStartPPI, fit_predict_growth_transfer, growth_ppi_features
from opal.norman import OpalNorman, make_opal_norman_balanced


@pytest.mark.parametrize("variant", ["full", "compact-r64", "tiny-r32"])
def test_growth_checkpoint_roundtrip(variant, tmp_path):
    rng = np.random.default_rng(42)
    pairs = np.indices((6, 9)).reshape(2, -1).T
    singles = rng.uniform(0.5, 1.1, pairs.shape)
    outcomes = singles.prod(axis=1) + rng.normal(0, 0.12, len(pairs))
    fitted = OpalGrowthCoComplex(6, 9, variant=variant).fit(pairs, singles, outcomes)
    path = tmp_path / "growth.npz"
    np.savez_compressed(path, **fitted.state_dict())
    restored = OpalGrowthCoComplex(6, 9, variant=variant)
    with np.load(path, allow_pickle=False) as state:
        restored.load_state_dict(state)
        bad_state = dict(state)
    expected = fitted.predict(pairs, singles)
    np.testing.assert_array_equal(restored.predict(pairs, singles), expected)
    bad_state["bq"] = bad_state["bq"][:-1]
    with pytest.raises(ValueError, match="invalid growth weight array: bq"):
        restored.load_state_dict(bad_state)
    np.testing.assert_array_equal(restored.predict(pairs, singles), expected)


def test_released_growth_checkpoints_load(release_asset):
    directory = ROOT / "release-assets/growth"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    axes = manifest["strain_index"]
    for variant, artifact in manifest["variants"].items():
        path = release_asset(directory / artifact["file"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]
        assert path.stat().st_size == artifact["file_bytes"]
        model = OpalGrowthCoComplex(axes["query"]["count"], axes["array"]["count"], variant=variant)
        with np.load(path, allow_pickle=False) as state:
            model.load_state_dict(state)
        assert model.footprint()["n_params"] == artifact["n_params"]
        prediction = model.predict([[0, 0], [360, 1180]], [[0.8, 1.1], [1.0, 0.95]])
        assert prediction.shape == (2,) and np.isfinite(prediction).all()
        np.testing.assert_array_equal(
            prediction, model.predict([[0, 0], [360, 1180]], [[1.1, 0.8], [0.95, 1.0]])
        )


@pytest.fixture
def norman():
    rng = np.random.default_rng(631)
    samples = rng.normal(size=(10, 67))
    ctx = {"singles": samples, "control_sd": rng.uniform(0.2, 1.0, 67), "single_n_cells": np.full(10, 70)}
    pairs = np.array([(a, b) for a in range(10) for b in range(a + 1, 10)])
    pairs[::2] = pairs[::2, ::-1]
    y = samples[pairs].sum(axis=1) + rng.normal(scale=0.3, size=(len(pairs), 67))
    return ctx, pairs, y


def test_norman_fit_symmetry_and_footprint(norman):
    ctx, pairs, y = norman
    support = slice(0, 31)
    model = make_opal_norman_balanced(ctx).fit(pairs[support], y[support])
    reverse = make_opal_norman_balanced(ctx).fit(pairs[support, ::-1], y[support])
    expected = model.predict(pairs)
    assert expected.shape == y.shape and np.isfinite(expected).all()
    np.testing.assert_array_equal(expected, model.predict(pairs[:, ::-1]))
    np.testing.assert_array_equal(expected, reverse.predict(pairs))
    state = model.state_dict()
    np.testing.assert_array_equal(state["train_pairs"], np.sort(pairs[support], axis=1))
    for name, value in state.items():
        np.testing.assert_array_equal(value, reverse.state_dict()[name])
    footprint = model.footprint()
    assert footprint == reverse.footprint()
    assert footprint["n_params"] == sum(value.size for name, value in state.items() if name != "train_pairs")
    assert 0 < footprint["gzip_bytes"] < footprint["raw_bytes"]


def test_norman_empty_and_degenerate_inputs(norman):
    ctx, pairs, y = norman
    model = make_opal_norman_balanced(ctx)
    zero_shot = model.predict(pairs)
    fitted = model.fit(pairs, y)
    assert fitted.predict([]).shape == (0, y.shape[1])
    np.testing.assert_array_equal(fitted.fit([], []).predict(pairs), zero_shot)
    with pytest.raises(ValueError, match="integer target indices"):
        model.predict(pairs.astype(float))
    with pytest.raises(ValueError, match="out of range"):
        model.predict([[-1, 0]])
    with pytest.raises(ValueError, match="outcomes"):
        model.fit(pairs, y[:-1])
    with pytest.raises(ValueError, match="control_sd"):
        make_opal_norman_balanced({**ctx, "control_sd": [1.0]})
    zeros = make_opal_norman_balanced({**ctx, "singles": np.zeros_like(ctx["singles"])})
    prediction = zeros.fit(pairs[:4], y[:4]).predict(pairs)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction, zeros.predict(pairs[:, ::-1]))


@pytest.mark.parametrize(
    "seed, regime, n_genes",
    [(0, "generic", 100), (0, "linear", 100), (11, "duplicate", 100), (5, "generic", 6)],
)
def test_norman_gene_order_preserves_predictions_and_parameter_count(seed, regime, n_genes):
    rng = np.random.default_rng(seed)
    singles = rng.normal(size=(10, n_genes))
    if regime == "linear":
        singles[8:] = singles[:2] + singles[2:4]
    if regime == "duplicate":
        singles[6:] = singles[:4]
    ctx = {
        "singles": singles,
        "control_sd": rng.uniform(0.2, 1.4, size=n_genes),
        "single_n_cells": rng.integers(20, 100, size=10),
    }
    pairs = np.array([(a, b) for a in range(10) for b in range(a + 1, 10)])
    outcomes = singles[pairs].sum(axis=1) + rng.normal(scale=0.25, size=(len(pairs), n_genes))
    support = slice(0, 31)
    baseline = make_opal_norman_balanced(ctx).fit(pairs[support], outcomes[support])
    reversed_context = {**ctx, "singles": singles[:, ::-1], "control_sd": ctx["control_sd"][::-1]}
    reversed_model = make_opal_norman_balanced(reversed_context).fit(pairs[support], outcomes[support, ::-1])
    np.testing.assert_allclose(baseline.predict(pairs), reversed_model.predict(pairs)[:, ::-1], atol=1e-7, rtol=0)
    # n_params is a sum, so two different layouts can add up to the same total. Compare
    # the state key by key, which is what actually has to agree. gzip_bytes is left out
    # on purpose: the compressor moves a few bytes on identical content.
    baseline_state, reversed_state = baseline.state_dict(), reversed_model.state_dict()
    assert sorted(baseline_state) == sorted(reversed_state)
    for key in baseline_state:
        assert np.shape(baseline_state[key]) == np.shape(reversed_state[key]), key
    assert baseline.footprint()["n_params"] == reversed_model.footprint()["n_params"]
    if n_genes <= len(singles):
        # The singles basis spans every gene, so the orthogonal basis is only roundoff.
        assert baseline.Vt_nl is None and reversed_model.Vt_nl is None


def test_norman_emergent_selection_is_deterministic_and_order_stable():
    """Exercise the emergent-gene cut itself, which the factories never reach.

    All three factories set `emergent_m = 400`, so on a synthetic panel every gene is
    selected and the top-k selection is dead code under test. Here the cut is real.

    Two distinct properties, only one of which a stable sort can give:
      - repeated fits on identical input select the identical set, on any platform;
      - with a tie-free score, reordering the gene axis selects the same genes.
    Genes whose score ties exactly are a different matter: the tie is broken by index,
    and the index moves with the reordering, so which of the tied genes wins is
    genuinely arbitrary. That case is covered by the prediction check below, not by
    asserting set equality.
    """
    rng = np.random.default_rng(31)
    n_genes, emergent_m = 60, 12
    singles = rng.normal(size=(10, n_genes))
    ctx = {
        "singles": singles,
        "control_sd": rng.uniform(0.2, 1.4, size=n_genes),
        "single_n_cells": rng.integers(20, 100, size=10),
    }
    pairs = np.array([(a, b) for a in range(10) for b in range(a + 1, 10)])
    outcomes = singles[pairs].sum(axis=1) + rng.normal(scale=0.25, size=(len(pairs), n_genes))

    baseline = OpalNorman(ctx, emergent_m=emergent_m, emergent_rank=8).fit(pairs, outcomes)
    assert baseline.em_idx is not None and len(baseline.em_idx) == emergent_m, "the cut must be live"

    repeat = OpalNorman(ctx, emergent_m=emergent_m, emergent_rank=8).fit(pairs, outcomes)
    np.testing.assert_array_equal(baseline.em_idx, repeat.em_idx)

    # Shuffled column j carries original gene order[j], so selections map back through
    # `order` while prediction columns map back through its inverse.
    order = rng.permutation(n_genes)
    inverse = np.argsort(order)
    shuffled_context = {**ctx, "singles": singles[:, order], "control_sd": ctx["control_sd"][order]}
    shuffled = OpalNorman(shuffled_context, emergent_m=emergent_m, emergent_rank=8).fit(
        pairs, outcomes[:, order])
    assert sorted(order[shuffled.em_idx].tolist()) == sorted(baseline.em_idx.tolist())
    np.testing.assert_allclose(baseline.predict(pairs), shuffled.predict(pairs)[:, inverse],
                               atol=1e-7, rtol=0)


def _growth_screen(n_query, n_array, n_rows, seed, *, unique_cells):
    """A synthetic SGA screen, optionally with one row per (query, array) cell."""
    rng = np.random.default_rng(seed)
    query = rng.integers(0, n_query, n_rows)
    array = rng.integers(0, n_array, n_rows)
    if unique_cells:
        seen, keep = set(), []
        for row, cell in enumerate(zip(query.tolist(), array.tolist())):
            if cell not in seen:
                seen.add(cell)
                keep.append(row)
        query, array = query[keep], array[keep]
    pairs = np.column_stack([query, array])
    singles = rng.uniform(0.6, 1.1, size=(len(pairs), 2))
    outcomes = singles[:, 0] * singles[:, 1] + rng.normal(scale=0.03, size=len(pairs))
    duplicates = len(pairs) - len(set(zip(query.tolist(), array.tolist())))
    return pairs, singles, outcomes, duplicates


def _growth_row_order_shift(n_query, n_array, n_rows, seed, *, unique_cells):
    pairs, singles, outcomes, duplicates = _growth_screen(
        n_query, n_array, n_rows, seed, unique_cells=unique_cells)
    baseline = OpalGrowthCoComplex(n_query, n_array).fit(pairs, singles, outcomes)
    order = np.random.default_rng(seed + 977).permutation(len(pairs))
    shuffled = OpalGrowthCoComplex(n_query, n_array).fit(
        pairs[order], singles[order], outcomes[order])
    shift = np.abs(baseline.predict(pairs, singles) - shuffled.predict(pairs, singles)).max()
    return duplicates, float(shift)


@pytest.mark.parametrize("unique_cells", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_growth_fit_does_not_depend_on_training_row_order(seed, unique_cells):
    """Permuting the training rows must not move the fit, repeats or no repeats.

    `fit` used to store residuals with `R_raw[query, array] = res`. Fancy-index
    assignment keeps the last write, so a repeated (query, array) cell kept whichever
    row came last and permuting the rows moved predictions by about 6%. Repeats are
    now averaged in a canonical order, which is what the row and column scaling
    already assumed: it divides by `Obs.sum(...)`, counting each cell once.
    """
    duplicates, shift = _growth_row_order_shift(40, 30, 400, seed, unique_cells=unique_cells)
    assert (duplicates == 0) if unique_cells else (duplicates > 0)
    assert shift < 1e-12, shift


def test_growth_averages_a_repeated_cell():
    """A cell measured twice contributes the mean of the two measurements."""
    n_query, n_array = 6, 5
    rng = np.random.default_rng(17)
    base = np.array([(q, a) for q in range(n_query) for a in range(n_array)])
    singles = rng.uniform(0.6, 1.1, size=(len(base), 2))
    outcomes = singles[:, 0] * singles[:, 1] + rng.normal(scale=0.02, size=len(base))

    # Replace cell (0, 0) with two rows whose outcomes straddle a midpoint, then with
    # one row carrying that midpoint. Averaging makes the two fits agree.
    spread = np.array([-0.05, 0.05])
    twice_pairs = np.vstack([base, base[:1]])
    twice_singles = np.vstack([singles, singles[:1]])
    twice_outcomes = np.concatenate([outcomes, outcomes[:1]])
    twice_outcomes[0] = outcomes[0] + spread[0]
    twice_outcomes[-1] = outcomes[0] + spread[1]

    once_outcomes = outcomes.copy()
    once_outcomes[0] = outcomes[0] + spread.mean()

    twice = OpalGrowthCoComplex(n_query, n_array).fit(twice_pairs, twice_singles, twice_outcomes)
    once = OpalGrowthCoComplex(n_query, n_array).fit(base, singles, once_outcomes)
    # The stage-1 spline sees a different row count, so the fits are close rather than
    # identical; the cell residual itself is the average either way.
    np.testing.assert_allclose(twice.predict(base, singles), once.predict(base, singles),
                               atol=5e-3, rtol=0)


def test_growth_variants_symmetry_and_exact_parameter_counts():
    rng = np.random.default_rng(523)
    n_query, n_array = 86, 300
    pairs = np.column_stack(np.unravel_index(rng.choice(n_query * n_array, size=1300, replace=False),
                                             (n_query, n_array)))
    singles = rng.uniform(0.35, 1.15, size=pairs.shape)
    outcomes = singles.prod(axis=1) + rng.normal(scale=0.08, size=len(pairs))
    counts = []
    for variant, rank in [("full", None), ("compact-r64", 64), ("tiny-r32", 32)]:
        model = OpalGrowthCoComplex(n_query, n_array, variant=variant).fit(pairs, singles, outcomes)
        predicted = model.predict(pairs[:37], singles[:37])
        reverse = OpalGrowthCoComplex(n_query, n_array, variant=variant).fit(pairs, singles[:, ::-1], outcomes)
        assert predicted.shape == (37,) and np.isfinite(predicted).all()
        np.testing.assert_array_equal(predicted, model.predict(pairs[:37], singles[:37, ::-1]))
        np.testing.assert_array_equal(predicted, reverse.predict(pairs[:37], singles[:37]))
        footprint = model.footprint()
        biases_and_spline = n_query + n_array + 20
        interaction = n_query * n_array + 1 if rank is None else (n_query + n_array + 2) * rank
        assert footprint["n_params"] == biases_and_spline + interaction
        assert 0 < footprint["gzip_bytes"] < footprint["raw_bytes"]
        assert footprint == reverse.footprint()
        counts.append(footprint["n_params"])
    assert counts[2] < counts[1] < counts[0]


def test_growth_small_or_invalid_support():
    with pytest.raises(ValueError, match="variant"):
        OpalGrowthCoComplex(2, 2, variant="other")
    model = OpalGrowthCoComplex(2, 3, variant="tiny-r32")
    with pytest.raises(ValueError, match="before predicting"):
        model.predict([], [])
    with pytest.raises(ValueError, match="measured pairs"):
        model.fit([], [], [])
    pairs, singles = [[0, 0], [1, 2]], [[1.0, 0.5], [0.6, 1.0]]
    model.fit(pairs, singles, [0.5, 0.6])
    assert model.predict([], []).shape == (0,)
    np.testing.assert_array_equal(model.predict(pairs, singles), [0.5, 0.6])
    with pytest.raises(ValueError, match="out of range"):
        model.predict([[0, 3]], [[1.0, 1.0]])


def test_growth_cold_start_and_transfer():
    network = np.array([[0.0, 1.0], [1.0, 0.0]])
    features, similarity = growth_ppi_features([network] * 6, [0, 1, -1], [0, 1])
    assert features.shape == (3, 2, 8)
    np.testing.assert_allclose(features[0, 1], [1, 1, 1, 1, 1, 1, 1, 0], rtol=1e-15, atol=0)
    assert similarity[0, 1] == pytest.approx(1.25)
    assert np.count_nonzero(similarity[2]) == 0
    model = OpalGrowthColdStartPPI(features, similarity).fit([[0, 0], [0, 1]], [[0.9, 0.8], [1, 0.6]], [0.75, 0.5])
    pairs = [[1, 0], [2, 1]]
    singles = np.array([[0.7, 0.8], [1.1, 0.5]])
    predicted = model.predict(pairs, singles)
    assert predicted.shape == (2,) and np.isfinite(predicted).all()
    np.testing.assert_array_equal(predicted, model.predict(pairs, singles[:, ::-1]))
    with pytest.raises(ValueError, match="absent from fit"):
        model.predict([[0, 1]], [[1.0, 1.0]])
    np.testing.assert_array_equal(fit_predict_growth_transfer([], [], singles), singles.prod(axis=1))
    transfer = fit_predict_growth_transfer(singles, [0.53, 0.57], singles)
    assert transfer.shape == (2,) and np.isfinite(transfer).all()
    np.testing.assert_array_equal(transfer, fit_predict_growth_transfer(singles[:, ::-1], [0.53, 0.57], singles[:, ::-1]))


def test_growth_transfer_calibrates_a_known_intercept():
    # At unit fitness all three anchors equal 1 and only the intercept is active.
    # The likelihood favors the strongest prior grid point for 20 equal residuals
    # whose variance scale matches the prior. The posterior shrinkage is 20/21.
    calibration = np.ones((20, 2))
    outcomes = np.full(20, 1.05)
    prediction = fit_predict_growth_transfer(calibration, outcomes, [[1.0, 1.0]])
    np.testing.assert_allclose(prediction, [1.0 + 0.05 * 20 / 21], rtol=0, atol=1e-12)


@pytest.mark.parametrize(("track", "name", "key"), [
    ("norman", "PREREGISTRATION_NORMAN_V3_DEEP", "preregistration_sha256"),
    ("growth", "PREREGISTRATION_GROWTH_V3_FRONTIER", "sha256"),
    ("chem", "PREREGISTRATION_CHEM_V5_SURFACE", "sha256"),
])
def test_preregistration_matches_historical_lock(track, name, key):
    directory = ROOT / "tools" / track
    expected = json.loads((directory / f"{name}.sha256.json").read_text(encoding="utf-8"))[key]
    assert hashlib.sha256((directory / f"{name}.md").read_bytes()).hexdigest() == expected


def test_release_check_covers_every_locked_preregistration(tmp_path):
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    locked = set(audit.PREREGISTRATIONS)
    # Preregistrations live at any depth under tools/, are named .md or .json, and are not
    # themselves lock files. An earlier glob missed three of them, so it is deliberately wide.
    found = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tools").rglob("PREREGISTRATION*")
        if path.suffix in {".md", ".json"} and not path.name.endswith((".sha256.json", ".sha256"))
    }
    assert locked == found, "a track's preregistration is not covered by the release check"
    # Every document, plus the two extra files the Norman bench lock pins beside its own.
    assert audit.check_preregistrations() == len(locked) + 2

    covered = dict(audit.preregistration_digests())
    assert set(covered) > locked
    for name in covered:
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        # Drift only the preregistrations themselves; the files locked beside them stay intact.
        extra = b"\n" if name in locked else b""
        copy.write_bytes((ROOT / name).read_bytes() + extra)
    for _, lock, *_ in audit.PREREGISTRATIONS.values():
        copy = tmp_path / lock
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / lock).read_bytes())
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="does not match its SHA-256 lock"):
        audit.check_preregistrations()


def test_release_check_rejects_a_missing_locked_preregistration(tmp_path):
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    for _, lock, *_ in audit.PREREGISTRATIONS.values():
        copy = tmp_path / lock
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / lock).read_bytes())
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="Locked preregistration file is missing"):
        audit.check_preregistrations()


def test_sealed_ledger_digests_match_the_files_they_name():
    """The EmeraldBay ledger and the files it pins are independent records of the same run."""
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    assert audit.check_sealed_ledger() == len(audit.SEALED_LEDGER_FILES)
    ledger = json.loads((ROOT / audit.SEALED_LEDGER).read_text(encoding="utf-8"))
    for key, name in audit.SEALED_LEDGER_FILES.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == ledger[key]


def test_sealed_ledger_check_catches_drift(tmp_path):
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    for name in (audit.SEALED_LEDGER, *audit.SEALED_LEDGER_FILES.values()):
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        extra = b"" if name == audit.SEALED_LEDGER else b"\n"
        copy.write_bytes((ROOT / name).read_bytes() + extra)
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="does not match the sealed ledger digest"):
        audit.check_sealed_ledger()


def _audit():
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit


def test_replication_manifest_matches_the_tree():
    """Every file the manifest lists carries the digest recorded for it."""
    audit = _audit()
    listed = audit.check_manifest()
    assert listed == len([line for line in (ROOT / audit.MANIFEST).read_text(
        encoding="utf-8").splitlines() if line.strip()])


def test_replication_manifest_covers_every_shipped_module():
    """A new module under src/ must enter the manifest before it can be released."""
    audit = _audit()
    listed = {line.split(None, 1)[1].strip().removeprefix("./")
              for line in (ROOT / audit.MANIFEST).read_text(encoding="utf-8").splitlines() if line.strip()}
    shipped = {path.relative_to(ROOT).as_posix()
               for path in (ROOT / "src").rglob("*.py") if "__pycache__" not in path.parts}
    assert shipped <= listed, f"not in the manifest: {sorted(shipped - listed)}"


def test_manifest_check_catches_drift(tmp_path):
    audit = _audit()
    listed = [line.split(None, 1)[1].strip().removeprefix("./")
              for line in (ROOT / audit.MANIFEST).read_text(encoding="utf-8").splitlines() if line.strip()]
    (tmp_path / audit.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / audit.MANIFEST).write_bytes((ROOT / audit.MANIFEST).read_bytes())
    for name in listed:
        source = ROOT / name
        if not source.is_file():
            continue
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(source.read_bytes() + (b"\n" if name.endswith(".py") else b""))
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="does not match"):
        audit.check_manifest()


def test_manifest_check_catches_an_uncovered_module(tmp_path):
    audit = _audit()
    (tmp_path / audit.MANIFEST).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / audit.MANIFEST).write_bytes((ROOT / audit.MANIFEST).read_bytes())
    for line in (ROOT / audit.MANIFEST).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name = line.split(None, 1)[1].strip().removeprefix("./")
        if (ROOT / name).is_file():
            copy = tmp_path / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((ROOT / name).read_bytes())
    (tmp_path / "src" / "newtrack.py").write_text("# a module added without refreshing the manifest\n")
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="does not cover shipped modules"):
        audit.check_manifest()


def test_every_release_checkpoint_has_published_checksums():
    """A downloader must be able to verify any checkpoint from the file beside it."""
    audit = _audit()
    assert audit.check_asset_checksums() > 0
    named = set()
    for sums in sorted((ROOT / "release-assets").glob("*/SHA256SUMS*.txt")):
        for line in sums.read_text(encoding="utf-8").splitlines():
            if line.strip():
                named.add((sums.parent / line.split()[1]).relative_to(ROOT).as_posix())
    assert set(audit.RELEASE_CHECKPOINTS) <= named, (
        f"no checksum file names: {sorted(set(audit.RELEASE_CHECKPOINTS) - named)}")


def test_published_checksums_use_lf_line_endings():
    """sha256sum --check reads a trailing CR as part of the file name and then fails."""
    for sums in sorted((ROOT / "release-assets").glob("*/SHA256SUMS*.txt")):
        assert b"\r\n" not in sums.read_bytes(), f"{sums.name} has CRLF line endings"


def test_asset_checksum_check_catches_drift(tmp_path):
    audit = _audit()
    for sums in sorted((ROOT / "release-assets").glob("*/SHA256SUMS*.txt")):
        relative = sums.relative_to(ROOT)
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(sums.read_bytes())
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name = line.split()[1]
            source = sums.parent / name
            if source.is_file() and source.suffix != ".npz":
                (tmp_path / relative.parent / name).write_bytes(source.read_bytes() + b"\n")
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="does not match SHA256SUMS"):
        audit.check_asset_checksums()


def test_asset_checksum_check_catches_an_unlisted_checkpoint(tmp_path):
    """A new checkpoint must not ship without checksums published beside it."""
    audit = _audit()
    for sums in sorted((ROOT / "release-assets").glob("*/SHA256SUMS*.txt")):
        relative = sums.relative_to(ROOT)
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(sums.read_bytes())
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            name = line.split()[1]
            source = sums.parent / name
            if source.is_file() and source.suffix != ".npz":
                (tmp_path / relative.parent / name).write_bytes(source.read_bytes())
    audit.ROOT = tmp_path
    audit.RELEASE_CHECKPOINTS = dict(audit.RELEASE_CHECKPOINTS)
    audit.RELEASE_CHECKPOINTS["release-assets/growth/opal-growth-huge-r256.npz"] = "0" * 64
    with pytest.raises(ValueError, match="no checksum file names"):
        audit.check_asset_checksums()


def test_the_source_distribution_carries_everything_the_release_check_reads(tmp_path):
    """The sdist must carry every file the release check opens, or the check cannot run from it.

    CI runs the suite from the extracted sdist, so a file left out of MANIFEST.in fails there
    and nowhere else. The required set is derived from the release check rather than written
    out by hand, so a new lock or manifest entry is covered the moment it is added.
    """
    pytest.importorskip("build")
    pytest.importorskip("setuptools")
    if (ROOT / "PKG-INFO").is_file():
        pytest.skip("already built from a source distribution")
    audit = _audit()
    required = {audit.MANIFEST, audit.SEALED_LEDGER}
    required |= set(audit.SEALED_LEDGER_FILES.values())
    required |= {path.relative_to(ROOT).as_posix()
                 for path in (ROOT / "release-assets").glob("*/SHA256SUMS*.txt")}
    for document, (_, lock, *_rest) in audit.PREREGISTRATIONS.items():
        required |= {document, lock}
    for name, _digest in audit.preregistration_digests():
        required.add(name)
    # Everything the manifest pins, except the separately published DepMap cache.
    for line in (ROOT / audit.MANIFEST).read_text(encoding="utf-8").splitlines():
        if line.strip():
            name = line.split(None, 1)[1].strip().removeprefix("./")
            if (ROOT / name).is_file():
                required.add(name)

    # setuptools caches the sdist file list in *.egg-info/SOURCES.txt and reuses it, which
    # would hide a file missing from MANIFEST.in. egg-info is a build artifact and ignored.
    for stale in ROOT.glob("*.egg-info/SOURCES.txt"):
        stale.unlink()
    built = subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--no-isolation", "--outdir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True)
    if built.returncode:
        pytest.fail(f"building the sdist failed:\n{built.stdout[-2000:]}\n{built.stderr[-2000:]}")
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as archive:
        prefix = archive.getnames()[0].split("/")[0] + "/"
        names = {name.removeprefix(prefix) for name in archive.getnames()}
    missing = sorted(required - names)
    assert not missing, "missing from the source distribution: " + ", ".join(missing)


def test_release_check_rejects_redistributed_upstream_data(tmp_path):
    """The Norman lock pins norman_log2.npz, which the repository must never carry."""
    spec = importlib.util.spec_from_file_location("check_release", ROOT / "tools" / "check_release.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    for name in audit.preregistration_digests():
        copy = tmp_path / name[0]
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / name[0]).read_bytes())
    for _, lock, *_ in audit.PREREGISTRATIONS.values():
        copy = tmp_path / lock
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / lock).read_bytes())
    (tmp_path / "tools" / "norman" / "bench" / "norman_log2.npz").write_bytes(b"upstream")
    audit.ROOT = tmp_path
    with pytest.raises(ValueError, match="must stay out of the repository"):
        audit.check_preregistrations()
