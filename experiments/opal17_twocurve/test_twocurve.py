# SPDX-License-Identifier: GPL-3.0-only

import json

import numpy as np
import pytest

from experiments.opal17_twocurve import run


@pytest.fixture
def example():
    raw = np.array([[-2.4, 0.8], [-1.4, -0.9], [-1.0, 0.6], [-0.5, 0.4], [-1.2, 0.2]])
    mid = raw[:, 0] + 0.5 * raw[:, 1]
    z = np.column_stack((np.ones(5), mid - mid.mean(), raw[:, 1], raw.prod(axis=1)))
    genes = np.array([[1, 2], [1, 3], [0, 2], [4, 5], [1, 3]])
    query = run.atlas.Query(z, mid, 2.5, genes, raw)
    response = run.Response.prepare(query, np.array([0.1, -0.3, 0.4, 0.0, -0.1]),
                                    np.array([0.2, -0.1, 0.0, 0.0, -0.1]))
    draw = query.draw(np.array([0, 1]), np.array([2, 3, 4]), np.array([4.2, -3.9]))
    return response, draw


def test_batched_prediction_matches_scalar_irls_and_manual_gene_indexing(example):
    response, draw = example
    query = response.query
    low, high = query.raw.T
    product = low + high + low * high / 2.4
    x = query.z[draw.cal]
    penalty = np.diag([2, 12, 20, 28])
    components, evidences, is_product = [], [], []
    for g, prior in zip([0.15, 0.3, 0.6, 1.2], [0.5, 1, 0.5, 0.1]):
        for template in (product, 0.75 * query.mid):
            target = ((np.array([4.2, -3.9]) - template[draw.cal]) / 2.5
                      - np.array([0.3, -0.4]))
            w = np.ones(2)
            for _ in range(6):
                h = x.T @ np.diag(w) @ x + penalty
                coef = np.linalg.solve(h, x.T @ (w * target))
                error = target - x @ coef
                w = 5 / (4 + (error / g) ** 2)
            logp = (np.log(prior) - 2 * np.log(g) - 2.5 * np.log1p((error / g) ** 2 / 4).sum()
                    - (coef @ penalty @ coef) / (2 * g**2) - 0.5 * np.log(np.linalg.det(h)))
            first, second = error * np.minimum(w, 1)
            # Scored pairs see calibration gene 2, neither gene, or genes 1 and 3.
            gene = np.array([first / 4, 0, (first + second) / 5 + second / 4])
            components.append(template[draw.score] + 2.5 * (
                np.array([0.4, 0, -0.2]) + query.z[draw.score] @ coef + gene
            ))
            evidences.append(logp)
            is_product.append(template is product)
    weights = np.exp(evidences - np.max(evidences))
    weights /= weights.sum()
    actual, mass = response.predict(draw)
    np.testing.assert_allclose(actual, weights @ np.asarray(components), rtol=0, atol=1e-12)
    assert mass == pytest.approx(weights[is_product].sum(), abs=1e-14)


def test_zero_calibration_and_missing_optional_lookup(example):
    response, draw = example
    no_labels = response.query.draw(np.array([], dtype=int), np.array([0, 4]), np.array([]))
    predicted, mass = response.predict(no_labels)
    np.testing.assert_array_equal(predicted, no_labels.mid)
    assert mass is None
    assert response.pair[3] == 0
    np.testing.assert_array_equal(run.nested.gene_effect(draw, np.array([1.0, 2.0]))[1], 0.0)
    with pytest.raises(ValueError, match="finite prepared"):
        run.Response.prepare(response.query, response.tree, np.full(len(response.tree), np.nan))


def test_ridge_remains_finite_for_repeated_design_and_large_residuals():
    design = np.ones((5, 4))
    target = np.stack((np.zeros(5), np.full(5, 1e6)))
    for output in run.fit_components(design, target):
        assert np.isfinite(output).all()


def test_strata_use_equal_budget_then_study_weights():
    methods = ("kernel", "bma", "atlas", run.PRIMARY)
    logs = np.full((2, 3, 4, 3, len(methods)), np.nan)
    logs[0, 0, 0, :, :] = [0, 0, 0, 0]
    logs[0, 0, 1, 0, :] = [0, 0, 0, 4]
    logs[1, 0, 1, :, :] = [0, 0, 0, 6]
    result = run.comparisons(logs, methods, ("a", "b"))
    clean = result["clean"]
    assert clean["eligible_draw_budget_cells_by_study"] == {"a": 4, "b": 3}
    assert clean["primary_paired"]["atlas"]["ratio"] == pytest.approx(np.exp(4))
    assert clean["primary_paired"]["atlas"]["bootstrap_95"] == pytest.approx(np.exp([2, 6]))
    assert result["random_shift"]["pooled"] == {}


def test_replay_matches_probe_and_every_baseline_draw():
    result = json.loads((run.HERE / "results.json").read_text(encoding="utf-8"))
    assert result["lock_sha256"] == run.base.sha256(run.HERE / "LOCK.md")
    assert result["runner_sha256"] == run.base.sha256(run.HERE / "run.py")
    assert result["matched_draws_per_condition_and_purge_status"] == 768
    summary = result["summary"]
    purge = result["pair_purge"]
    recurrence = result["recurrence"]
    anchors = (
        (summary["clean"]["pooled"], {run.PRIMARY: 0.4996386799, "kernel": 0.5683577144, "atlas": 0.5275489911}),
        (recurrence["0"]["clean"]["pooled"], {run.PRIMARY: 0.6075226847, "atlas": 0.6630575806}),
        (recurrence["1+"]["clean"]["pooled"], {run.PRIMARY: 0.4516927931, "atlas": 0.5452373396}),
        (purge["summary"]["clean"]["pooled"], {run.PRIMARY: 0.5463734878, "atlas": 0.5896488236, "kernel": 0.5900099885}),
        (summary["random_shift"]["pooled"], {run.PRIMARY: 0.5167547533, "atlas": 0.6098589651,
                                             "gaussian": 0.8439832289}),
        (summary["shared_gene_shift"]["pooled"], {run.PRIMARY: 0.5304462514, "atlas": 0.5885433502}),
        (purge["summary"]["random_shift"]["pooled"], {run.PRIMARY: 0.5636614966}),
        (purge["summary"]["shared_gene_shift"]["pooled"], {run.PRIMARY: 0.5787132893}),
    )
    for actual, expected in anchors:
        for method, score in expected.items():
            assert actual[method] == pytest.approx(score, abs=1e-9, rel=0)
    expected_controls = {
        "additive": 0.5641848047, "fixed_mid": 0.5675702510, "forced_product": 0.5410306428,
        "forced_attenuated_mid": 0.5556891481, "no_tree": 0.5067586033, "no_atlas": 0.5291787675,
        "no_offsets": 0.5790705972, "no_gene": 0.5015005094, "hard_selection": 0.5086420237,
        "prior_only": 0.5120379170, "gaussian": 0.5036956543, "half_floor": 0.5686330050,
        "double_floor": 0.5127349533, "quantile_floor": 0.4989492347, "tail_prior": 0.4979808551,
    }
    for method, score in expected_controls.items():
        assert summary["clean"]["pooled"][method] == pytest.approx(score, rel=0, abs=1e-9)
    interval = summary["clean"]["primary_paired"]["atlas"]["bootstrap_95"]
    assert interval == pytest.approx([0.90204, 0.98985], rel=0, abs=5e-6)
    assert purge["zero_query_offset_and_bitwise_atlas_blend_equality"]
    assert all(group["passed"] for group in result["gates"].values())
    for check_set in (result["fold_checks"], purge["checks"]):
        for fold in check_set.values():
            assert fold["draw_count_per_condition"] == 128
            assert fold["orientation_and_label_permutation_checks"] == 12
            assert fold["matched_calibration_corruption_checks"] == 256
            assert fold["zero_calibration_mid"]
            assert set(fold["matched_baseline_max_absolute_log_loss_errors"]) >= {"kernel", "atlas", "bma"}
            assert max(fold["matched_baseline_max_absolute_log_loss_errors"].values()) <= 1e-10
    assert all(fold["rows_by_support"]["1+"] == 0 for fold in purge["checks"].values())
