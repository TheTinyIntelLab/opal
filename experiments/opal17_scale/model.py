# SPDX-License-Identifier: GPL-3.0-only
"""Six-template response with a canonical target design and posterior location adjustment."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from experiments.opal17_sixcurve import model as six

REFERENCE_FLOOR = 1.5
PENALTIES = np.array([8.0, 48.0, 80.0, 112.0])
LOCATION_WEIGHT = 0.2
TEMPLATE_COUNT = 6
SCALES = np.repeat(six.SCALES, TEMPLATE_COUNT)
LOG_MASS = np.repeat(np.log(six.SCALE_MASSES), TEMPLATE_COUNT)
PAIR_WEIGHTS = SCALES / six.PAIR_SCALE
RIDGE = np.diag(PENALTIES)


@dataclass(frozen=True)
class Response:
    query: six.two.atlas.Query
    pair: np.ndarray
    tree: np.ndarray
    templates: np.ndarray
    floor: float

    @classmethod
    def prepare(cls, query, trees, pair, *, roster=slice(None), template_floor=None):
        low, high = query.raw[:, :2].T
        mid = query.mid
        roster_low, roster_mid = low[roster], mid[roster]
        if not len(roster_low):
            raise ValueError("The target roster must contain at least one pair")
        floor = -float(roster_low.min())
        if floor <= 0:
            raise ValueError("The target roster must have a negative minimum low")
        scale = float(roster_mid.std())
        if roster_mid.min() == roster_mid.max() or scale == 0:
            raise ValueError("The target roster must have nonconstant MID")

        factor = REFERENCE_FLOOR / floor
        slopes = np.column_stack((mid, high, low * high))
        design = np.column_stack((np.ones(len(mid)), (slopes - slopes[roster].mean(axis=0)) / scale))
        design[:, 3] *= factor
        canonical_raw = query.raw.copy()
        canonical_raw[:, :2] *= factor
        warm = trees.predict(canonical_raw)
        tree = warm - design @ np.linalg.lstsq(design[roster], warm[roster], rcond=1e-8)[0]

        floor_for_templates = floor if template_floor is None else template_floor
        product = low + high * (1 + low / floor_for_templates)
        templates = np.stack((product, 0.75 * mid, 0.875 * product, 0.625 * mid,
                              (product + low) / 2, low + high * (1 + 0.75 * low / floor_for_templates)))
        prepared = six.two.atlas.Query(design, mid, scale, query.genes, query.raw)
        return cls(prepared, pair, tree, (templates - mid) / scale, floor)

    def predict(self, draw):
        cal, score = draw.cal, draw.score
        if not len(cal):
            return draw.mid
        design = self.query.z
        x = design[cal]
        target = (draw.residual - np.tile(self.templates[:, cal], (len(six.SCALES), 1))
                  - PAIR_WEIGHTS[:, None] * self.pair[cal] - six.TREE_WEIGHT * self.tree[cal])
        weights = np.ones_like(target)
        for _ in range(six.ITERATIONS):
            hessian = (x.T * weights[:, None, :]) @ x + RIDGE
            coef = np.linalg.solve(hessian, ((weights * target) @ x)[..., None])[..., 0]
            error = target - coef @ x.T
            squared = (error / SCALES[:, None]) ** 2
            weights = 5 / (4 + squared)
        evidence = (LOG_MASS - 2.5 * np.log1p(squared / 4).sum(axis=1) - len(cal) * np.log(SCALES)
                    - 0.5 * ((coef**2) @ PENALTIES) / SCALES**2
                    - 0.5 * np.linalg.slogdet(hessian)[1])
        posterior = softmax(evidence)
        curve_mass = posterior.reshape(-1, TEMPLATE_COUNT).sum(axis=0)
        gene = six.two.nested.gene_effect(draw, posterior @ (error * np.minimum(weights, 1)))
        prediction = draw.mid + draw.scale * (curve_mass @ self.templates[:, score]
                                              + (posterior @ PAIR_WEIGHTS) * self.pair[score]
                                              + six.TREE_WEIGHT * self.tree[score]
                                              + design[score] @ (posterior @ coef) + gene)
        return prediction - draw.scale * LOCATION_WEIGHT * (posterior @ (SCALES**2))
