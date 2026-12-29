# SPDX-License-Identifier: GPL-3.0-only
"""Test a fixed explicit contamination model against the paired Bayesian replay."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from robust_reference import BASE, HERE, MIXTURE, NESTED, corrupt


def predict(zc, ze, draw, fit, probability=.10, *, return_probability=False):
    # In normalized units, the broad component has variance nine. The
    # narrow component is estimated exclusively from source-study residuals.
    narrow = max(fit.s0, .08)**2
    broad = narrow + 9.
    precision = np.diag(BASE.WARM_PENALTY)
    center = np.r_[fit.center, 1.]
    log_odds = np.log(probability / (1. - probability)) + .5 * np.log(narrow / broad)
    coef = center.copy()
    for _ in range(10):
        residual = draw.residual - zc @ coef
        dirty = expit(log_odds + .5 * residual**2 * (1. / narrow - 1. / broad))
        weights = (1. - dirty) + dirty * narrow / broad
        weighted = zc.T * weights
        coef = np.linalg.solve(weighted @ zc + precision, weighted @ draw.residual + precision @ center)
    residual = (draw.residual - zc @ coef) * weights
    gene = NESTED.gene_effect(draw, np.clip(residual, -1.5*np.sqrt(narrow), 1.5*np.sqrt(narrow)))
    prediction = draw.mid + draw.scale * (ze @ coef + gene)
    if return_probability:
        calibration_mean = zc @ coef
        final_residual = draw.residual - calibration_mean
        outlier = expit(log_odds + .5 * final_residual**2 * (1. / narrow - 1. / broad))
        return prediction, outlier
    return prediction


def shared_shift(draw, study_index, number):
    k = len(draw.cal)
    count = (k + 9) // 10
    rng = np.random.default_rng(np.random.SeedSequence([20270102, study_index, number, k]))
    genes = draw.gene_cal.reshape(k, 2)
    recurring = np.flatnonzero(draw.gene_counts == draw.gene_counts.max())
    related = np.flatnonzero((genes == rng.choice(recurring)).any(axis=1))
    changed = rng.permutation(related)[:count]
    if len(changed) < count:
        available = np.setdiff1d(np.arange(k), changed)
        changed = np.r_[changed, rng.choice(available, count-len(changed), replace=False)]
    labels = draw.residual.copy()
    labels[changed] += rng.choice([-1.5, 1.5])
    return replace(draw, residual=labels)


def evaluate(bench, *, use_shared_shift=False):
    sources, hashes, _ = MIXTURE["load_inputs"](bench)
    reference = json.loads((HERE / "robust_reference.json").read_text(encoding="utf-8"))
    if hashes != reference["input_sha256"]:
        raise ValueError("Expected the pinned robust reference inputs")
    blocks = BASE.prepare_training(sources)
    data = {name: NESTED.prepare_screen(frame) for name, frame in sources.items()}
    noise = {}
    for name, (z, inputs) in data.items():
        err = inputs[0] - z @ blocks[name][0]
        noise[name] = max(1.4826 * np.median(np.abs(err - np.median(err))), .08)
    records = {}
    for j, (name, frame) in enumerate(sources.items()):
        fit = NESTED.fit_fold(blocks, noise, [s for s in BASE.STUDIES if s != name])
        z, inputs = data[name]
        z = NESTED.design(z, frame[BASE.DEFAULT_BUILTIN].to_numpy(), fit.trees)
        logs = np.empty((2, 4, 32, 3))
        for i in range(32):
            order = np.random.default_rng(np.random.SeedSequence([20261229, j, i])).permutation(len(z))
            for pos, k in enumerate(BASE.BUDGETS):
                draw = NESTED.make_draw(*inputs, order[:k], order[k:k + BASE.MAX_EVAL])
                zc, ze = z[draw.cal], z[draw.score]
                damaged = shared_shift(draw, j, i) if use_shared_shift else corrupt(draw, j, i)
                for condition, example in enumerate((draw, damaged)):
                    bma = .5 * (NESTED.candidate(zc, ze, example, fit, NESTED.BASE)
                                + NESTED.robust_bma(zc, ze, example, fit))
                    alternate = predict(zc, ze, example, fit)
                    logs[condition, pos, i] = [draw.log_loss(p) for p in (bma, alternate, .5 * (bma + alternate))]
        expected = np.asarray(reference["log_mse_over_mid"][name])
        if use_shared_shift:
            np.testing.assert_allclose(logs[0, ..., 0], expected[0], rtol=0, atol=1e-10)
        else:
            np.testing.assert_allclose(logs[..., 0], expected, rtol=0, atol=1e-10)
        records[name] = logs.mean(axis=2).tolist()
        print(name, np.exp(logs.mean(axis=(1, 2))).round(6).tolist(), flush=True)
    values = np.asarray(list(records.values()))
    return {
        "input_sha256": hashes,
        "conditions": ["clean", "shared_gene_shift" if use_shared_shift else "corrupted"],
        "methods": ["bma", "contamination_model", "equal_blend"], "budgets": BASE.BUDGETS,
        "pooled_mse_over_mid": np.exp(values.mean(axis=(0, 2))).tolist(),
        "budget_mse_over_mid": np.exp(values.mean(axis=0)).tolist(),
        "study_log_mse_over_mid": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=BASE.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shared-shift", action="store_true", help="Shift related pairs together by 1.5 screen-scale units")
    args = parser.parse_args()
    with BASE.threadpool_limits(limits=1):
        report = evaluate(args.bench, use_shared_shift=args.shared_shift)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["pooled_mse_over_mid"], flush=True)
