# SPDX-License-Identifier: GPL-3.0-only
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def run():
    from experiments.opal17_kernel import run as runner

    return runner


def test_kernel_correction_matches_direct_solve(run):
    features = np.array([[0.0], [1.0], [2.0]])
    disagreement = np.array([[1.0, -1.0], [0.0, 0.0], [-0.5, 0.5]])
    cal, score = np.array([0, 2]), np.array([1])
    study, rbf = run.kernel_components(features, disagreement, cal, score, 4.0)
    rows = np.r_[cal, score]
    expected = (
        0.25 + disagreement[rows] @ disagreement[cal].T
        + 0.5 * np.exp(-((features[rows] - features[cal].T)**2) / 8)
    )
    kernel = study + 0.5 * rbf
    np.testing.assert_allclose(kernel, expected)
    residual = np.array([1.0, -2.0])
    ridge = 4.0
    np.testing.assert_allclose(
        run.correction(kernel, residual, ridge),
        expected[2:] @ np.linalg.solve(expected[:2] + ridge * np.eye(2), residual),
    )


def test_quadratic_blend_losses_match_direct_scoring(run):
    draw = SimpleNamespace(truth=np.array([1.0, 2.0, 3.0]), mid=np.zeros(3))
    incumbent = np.array([2.0, 1.5, 3.0])
    prediction = np.array([0.0, 1.0, 4.0])
    betas = np.array([0.25, 0.5, 0.75])
    blended = incumbent + betas[:, None] * (prediction - incumbent)
    expected = np.log(np.mean((blended - draw.truth)**2, axis=1) / np.mean(draw.truth**2))
    np.testing.assert_allclose(run.blend_losses(draw, incumbent, prediction, betas), expected)


def test_selection_guards_and_incumbent_margin(run):
    strong, budget_regression, study_regression, near_tie = run.GRID[:4]
    baseline = np.zeros((len(run.BUDGETS), 8))
    validation = []
    for study in range(5):
        trials = {option: np.full_like(baseline, 0.1) for option in run.GRID}
        trials[strong][:] = -0.01
        trials[budget_regression][:] = -0.10
        trials[budget_regression][0] = 0.02
        trials[study_regression][:] = 0.06 if study == 0 else -0.12
        trials[near_tie][:] = -0.001
        validation.append((None, {run.INNER_BLEND: baseline}, trials, {}))
    selected, unguarded, trials = run.select_kernel(validation)
    assert selected == strong
    assert unguarded == study_regression
    assert [trial["passes_guards"] for trial in trials[:4]] == [True, False, False, True]
    for _, _, scores, _ in validation:
        scores[strong][:] = 0.0
    selected, _, _ = run.select_kernel(validation)
    assert selected is None


def test_bandwidth_is_deterministic_and_ignores_self_pairs(run):
    samples = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert run.bandwidth_squared(samples) == 25.0
    assert run.bandwidth_squared(np.zeros_like(samples)) > 0.0
