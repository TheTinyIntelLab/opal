# SPDX-License-Identifier: GPL-3.0-only

import json

import numpy as np

from experiments.opal17_sixcurve import model, run


def test_batched_posterior_matches_scalar_component_predictions():
    raw = np.array([[-2.4, 0.8], [-1.4, -0.9], [-1.0, 0.6], [-0.5, 0.4], [-1.2, 0.2]])
    lo, hi = raw.T
    mid = lo + 0.5 * hi
    z = np.column_stack((np.ones(5), mid - mid.mean(), hi, lo * hi))
    genes = np.array([[1, 2], [1, 3], [0, 2], [4, 5], [1, 3]])
    query = run.atlas.Query(z, mid, 2.5, genes, raw)
    tree = np.array([0.1, -0.3, 0.4, 0.0, -0.1])
    pair = np.array([0.2, -0.1, 0.0, 0.0, -0.1])
    fitted = model.Response.prepare(run.two.Response.prepare(query, tree, pair))
    cal, score, labels = np.array([0, 1]), np.array([2, 3, 4]), np.array([4.2, -3.9])
    draw = query.draw(cal, score, labels)
    x = z[cal]
    product = lo + hi * (1 + lo / 2.4)
    curves = [product, .75 * mid, .875 * product, .625 * mid, (product + lo) / 2,
              lo + hi * (1 + .75 * lo / 2.4)]
    penalty = np.diag([4, 24, 40, 56])
    predictions, evidences = [], []
    for scale, mass in zip([.15, .225, .3, .45, .6, .9, 1.2], [.5, .75, 1, .75, .5, .25, .1]):
        offset = .75 * tree + scale / .3 * pair
        for curve in curves:
            target = (labels - curve[cal]) / 2.5 - offset[cal]
            w = np.ones(len(cal))
            for _ in range(6):
                h = x.T @ np.diag(w) @ x + penalty
                coef = np.linalg.solve(h, x.T @ (w * target))
                residual = target - x @ coef
                square = (residual / scale) ** 2
                w = 5 / (4 + square)
            evidences.append(np.log(mass) - len(cal) * np.log(scale) - 2.5 * np.log1p(square / 4).sum()
                             - (coef @ penalty @ coef) / (2 * scale**2) - .5 * np.log(np.linalg.det(h)))
            first, second = residual * np.minimum(w, 1)
            gene = np.array([first / 4, 0, (first + second) / 5 + second / 4])
            predictions.append(curve[score] + 2.5 * (offset[score] + z[score] @ coef + gene))
    weights = np.exp(evidences - np.max(evidences))
    np.testing.assert_allclose(fitted.predict(draw), weights @ np.asarray(predictions) / weights.sum(), atol=1e-12, rtol=0)
    empty = query.draw(np.empty(0, dtype=int), score, np.empty(0))
    np.testing.assert_array_equal(fitted.predict(empty), mid[score])


def test_sparse_stratum_uses_equal_budget_and_study_weights():
    methods = ("two_curve", "six_curve")
    losses = np.full((3, 1, 4, 3, 2), np.nan)
    losses[0, 0, 0, :, :] = [0, 0]
    losses[0, 0, 1, 0, :] = [0, 4]
    losses[1, 0, 1, :, :] = [0, 6]
    clean = run.summarize(losses, methods, studies=("a", "b", "c"), conditions=("clean",),
                          references=("two_curve",))["clean"]
    assert clean["eligible_draw_budget_cells_by_study"] == {"a": 4, "b": 3, "c": 0}
    paired = clean["primary_paired"]["two_curve"]
    np.testing.assert_allclose(paired["ratio"], np.exp(4))
    np.testing.assert_allclose(paired["bootstrap_95"], np.exp([2, 6]))
    assert paired["worst_study"] == {"study": "b", "ratio": np.exp(6)}


def test_saved_replay_has_frozen_sources_and_matched_anchors():
    result = json.loads((run.HERE / "results.json").read_text(encoding="utf-8"))
    for name, expected in result["source_sha256"].items():
        assert run.base.sha256(run.HERE / name) == expected
    assert result["draw_indices_sha256"] == run.DRAW_HASH
    assert result["matched_draws_per_condition_and_panel"] == 768
    clean = result["summary"]["clean"]
    purged = result["pair_purge"]["summary"]["clean"]["primary_paired"]
    np.testing.assert_allclose(clean["pooled"]["six_curve"], 0.46357131, atol=5e-9, rtol=0)
    np.testing.assert_allclose(purged["two_curve"]["bootstrap_95"], [0.93593140, 1.01010040], atol=5e-9, rtol=0)
    assert purged["two_curve"]["worst_study"]["study"] == "HARLE25"
    assert purged["kernel"]["worst_study"]["study"] == "DEDE20"
    assert result["gates"]["passed"]
