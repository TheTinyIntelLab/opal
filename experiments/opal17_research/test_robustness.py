# SPDX-License-Identifier: GPL-3.0-only
"""Check stress-test isolation and the outlier model's behavior on synthetic data."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def experiment():
    from experiments.opal17_research import robust_reference

    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(robust_reference.HERE))
        from experiments.opal17_research import contamination

        yield contamination


def test_corruption_changes_only_registered_calibration_labels(experiment):
    for k in (5, 10, 20, 50):
        count = k + 20
        values = np.linspace(-1., 1., count)
        genes = np.column_stack((np.arange(count) % 5, np.arange(count) + 50))
        draw = experiment.NESTED.make_draw(
            values, np.zeros(count), values, 1., genes, np.arange(k), np.arange(k, count),
        )
        for apply, amplitude in ((experiment.corrupt, 3.), (experiment.shared_shift, 1.5)):
            damaged = apply(draw, 1, 2)
            changed = damaged.residual - draw.residual
            assert np.count_nonzero(changed) == (k + 9) // 10
            np.testing.assert_allclose(np.abs(changed[changed != 0]), amplitude)
            np.testing.assert_array_equal(damaged.truth, draw.truth)
            np.testing.assert_array_equal(damaged.residual, apply(draw, 1, 2).residual)


def test_contamination_model_detects_a_large_isolated_shift(experiment):
    k = 10
    z = np.column_stack((np.ones(k), np.zeros((k, 4))))
    y = np.r_[3., np.zeros(k - 1)]
    draw = SimpleNamespace(
        mid=np.zeros(3), scale=1., residual=y,
        gene_cal=np.arange(2 * k), gene_score=np.full((3, 2), 2 * k),
        gene_counts=np.ones(2 * k),
    )
    fit = SimpleNamespace(s0=.2, center=np.zeros(4))
    pred, probability = experiment.predict(z, z[:3], draw, fit, return_probability=True)
    assert np.isfinite(pred).all()
    assert probability[0] > .9
    assert probability[1:].max() < .1
