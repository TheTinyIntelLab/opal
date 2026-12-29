# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import fields
import json

import numpy as np
import pandas as pd
import pytest

from experiments.opal17_atlas import run


def test_study_equal_lookup_and_missing_pairs():
    def screen(pair, raw, gene):
        return run.TrainingScreen((), None, None, 0.08, pd.Series(pair), pd.Series(raw), pd.Series(gene))

    training = {
        "DEDE20": screen({"A|B": 3.0, "B|C": -2.0}, {"A|B": 4.0}, {"A": 1.0, "B": 0.5}),
        "SLC25": screen({"A|B": -1.0, "A|D": 4.0}, {"A|B": 2.0}, {"A": 3.0}),
    }
    frame = pd.DataFrame({"a": ["B", "B", "X", "D"], "b": ["A", "C", "Y", "A"]})
    frame["key"] = run.canonical_keys(frame.a, frame.b)
    _, recurrence, channels = run.offset_channels(training, frame, 2.0, 3)
    np.testing.assert_array_equal(recurrence, [2, 1, 0, 1])
    np.testing.assert_array_equal(channels["pair"], [2.0, -4.0, 0.0, 8.0])
    np.testing.assert_array_equal(channels["raw"], [3.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(channels["gene"], [5.0, 1.0, 0.0, 4.0])
    np.testing.assert_array_equal(np.sort(channels["shuffled"]), np.sort(channels["pair"]))


def test_draw_has_only_calibration_outcomes_and_orientation_invariant_gene_effects():
    genes = np.array([[1, 0], [1, 2], [3, 0], [4, 5]])
    mids = np.array([0.1, 0.2, 0.3, 0.4])
    cal, score = np.array([0, 1]), np.array([2, 3])
    observed = np.array([4.3, 2.2])
    draw = run.Query(None, mids, 2.0, genes, None).draw(cal, score, observed)
    flip = run.Query(None, mids, 2.0, genes[:, ::-1], None).draw(cal, score, observed)
    assert "truth" not in {field.name for field in fields(draw)}
    np.testing.assert_allclose(draw.residual, [2.1, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(draw.mid, mids[score])
    np.testing.assert_array_equal(run.nested.gene_effect(draw, draw.residual),
                                  run.nested.gene_effect(flip, flip.residual))


def test_adjustment_reconstructs_calibration_and_query_offsets(monkeypatch):
    query = run.Query(None, np.arange(4, dtype=float), 2.0, np.arange(8).reshape(4, 2), None)
    draw = query.draw(np.array([0, 1]), np.array([2, 3]), np.array([2.0, 3.0]))
    predictor = run.DrawPredictor(None, None, None, None)

    def predict(self, adjusted):
        np.testing.assert_array_equal(adjusted.residual, [0.75, 0.5])
        return adjusted.mid, adjusted.mid + 2, adjusted.mid + 1

    monkeypatch.setattr(run.DrawPredictor, "predict", predict)
    kernel, bma = predictor.adjusted(draw, np.array([0.25, 0.5, 0.0, -0.75]))
    np.testing.assert_array_equal(kernel, [3.0, 2.5])
    np.testing.assert_array_equal(bma, [4.0, 3.5])


def test_zero_calibration_falls_back_to_mid_even_with_atlas_support():
    query = run.Query(None, np.array([2.0, 4.0]), 1.0, np.array([[0, 1], [0, 2]]), None)
    draw = query.draw(np.array([], dtype=int), np.array([0, 1]), np.array([]))
    predictor = run.DrawPredictor(None, None, None, None)
    for values in (*predictor.predict(draw), *predictor.adjusted(draw, np.ones(2))):
        np.testing.assert_array_equal(values, draw.mid)


def test_saved_replay_matches_exploratory_and_checks_all_draws():
    artifact = run.HERE / "results.json"
    if not artifact.exists():
        pytest.skip("Run the six pinned studies to generate results.json")
    data = json.loads(artifact.read_text(encoding="utf-8"))
    assert data["paired_draws_per_condition"] == 768
    assert data["lock_sha256"] == run.base.sha256(run.HERE / "LOCK.md")
    assert data["runner_sha256"] == run.base.sha256(run.HERE / "run.py")
    assert np.asarray(list(data["per_study_draw_log_loss"].values())).shape == (6, 3, 4, 32, len(run.METHODS))
    assert data["summary"]["clean"]["pooled"]["atlas"] == pytest.approx(0.527549, abs=5e-7)
    assert data["summary"]["random_shift"]["pooled"]["atlas"] == pytest.approx(0.609859, abs=5e-7)
    assert data["paired"]["clean"]["atlas"]["wins"] == 4
    assert data["paired"]["clean"]["atlas"]["bootstrap_95"] == pytest.approx([0.84455, 0.99669], abs=5e-6)
    assert all(fold["kernel_max_absolute_log_loss_error"] <= 1e-10
               for fold in data["fold_checks_and_diagnostics"].values())
    assert all(fold["atlas_and_disabled_bitwise_equal_all_conditions"] and fold["target_key_matches_after_purge"] == 0
               for fold in data["pair_purge"]["checks"].values())
