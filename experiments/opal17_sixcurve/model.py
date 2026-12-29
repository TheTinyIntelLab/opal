# SPDX-License-Identifier: GPL-3.0-only
"""Frozen six-curve response and explicitly named development diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from experiments.opal17_twocurve import run as two

SCALES = (0.15, 0.225, 0.3, 0.45, 0.6, 0.9, 1.2)
SCALE_MASSES = (0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.1)
PENALTIES = (4.0, 24.0, 40.0, 56.0)
ITERATIONS = 6
TREE_WEIGHT = 0.75
PAIR_SCALE = 0.3


@dataclass(frozen=True)
class Response:
    matched: two.Response
    templates: np.ndarray
    scales: np.ndarray
    log_mass: np.ndarray
    penalties: np.ndarray
    tree_weights: np.ndarray
    pair_weights: np.ndarray
    design: np.ndarray
    use_gene: bool

    @classmethod
    def prepare(cls, matched, *, floor=None, tree=TREE_WEIGHT, tree_power=0.0,
                dense=True, use_gene=True, extra_pair=False):
        query = matched.query
        low, high = query.raw[:, :2].T
        floor = matched.floor if floor is None else floor
        product = low + high * (1 + low / floor)
        mid = query.mid
        templates = np.stack((product, 0.75 * mid, 0.875 * product, 0.625 * mid,
                              (product + low) / 2, low + high * (1 + 0.75 * low / floor)))
        templates = (templates - mid) / query.scale
        scales, masses = (SCALES, SCALE_MASSES) if dense else (two.SCALES, two.SCALE_MASS)
        g = np.repeat(scales, len(templates))
        log_mass = np.repeat(np.log(masses), len(templates))
        pair_weights = g / PAIR_SCALE
        penalties = (*PENALTIES, 0.25) if extra_pair else PENALTIES
        design = np.column_stack((query.z, matched.pair)) if extra_pair else query.z
        return cls(matched, templates, g, log_mass, np.asarray(penalties),
                   tree * pair_weights**tree_power, pair_weights, design, use_gene)

    def predict(self, draw):
        cal, score = draw.cal, draw.score
        if not len(cal):
            return draw.mid
        pair, tree = self.matched.pair, self.matched.tree
        x = self.design[cal]
        target = (draw.residual - np.tile(self.templates[:, cal], (len(self.scales) // len(self.templates), 1))
                  - self.pair_weights[:, None] * pair[cal] - self.tree_weights[:, None] * tree[cal])
        weights = np.ones_like(target)
        ridge = np.diag(self.penalties)
        for _ in range(ITERATIONS):
            hessian = (x.T * weights[:, None, :]) @ x + ridge
            coef = np.linalg.solve(hessian, ((weights * target) @ x)[..., None])[..., 0]
            error = target - coef @ x.T
            squared = (error / self.scales[:, None]) ** 2
            weights = 5 / (4 + squared)
        evidence = (self.log_mass - 2.5 * np.log1p(squared / 4).sum(axis=1) - len(cal) * np.log(self.scales)
                    - 0.5 * ((coef**2) @ self.penalties) / self.scales**2
                    - 0.5 * np.linalg.slogdet(hessian)[1])
        posterior = softmax(evidence)
        curve_mass = posterior.reshape(-1, len(self.templates)).sum(axis=0)
        gene = two.nested.gene_effect(draw, posterior @ (error * np.minimum(weights, 1))) if self.use_gene else 0.0
        return draw.mid + draw.scale * (curve_mass @ self.templates[:, score]
                                        + (posterior @ self.pair_weights) * pair[score]
                                        + (posterior @ self.tree_weights) * tree[score]
                                        + self.design[score] @ (posterior @ coef) + gene)
