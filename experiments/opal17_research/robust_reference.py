# SPDX-License-Identifier: GPL-3.0-only
"""Replay the Bayesian baseline with clean and corrupted calibration labels."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
MIXTURE = runpy.run_path(str(HERE.parent / "opal17_mixture" / "run.py"))
NESTED = MIXTURE["nested"]
BASE = MIXTURE["original"]


def corrupt(draw, study_index, number):
    k = len(draw.cal)
    rng = np.random.default_rng(np.random.SeedSequence([20270101, study_index, number, k]))
    changed = rng.choice(k, (k + 9) // 10, replace=False)
    labels = draw.residual.copy()
    labels[changed] += rng.choice([-3., 3.], len(changed))
    return replace(draw, residual=labels)


def replay(bench):
    started = perf_counter()
    sources, hashes, reference = MIXTURE["load_inputs"](bench)
    blocks = BASE.prepare_training(sources)
    screens = {study: NESTED.prepare_screen(frame) for study, frame in sources.items()}
    noise = {}
    for study, (z, data) in screens.items():
        residual = data[0] - z @ blocks[study][0]
        noise[study] = max(1.4826 * np.median(np.abs(residual - np.median(residual))), .08)
    results = {}
    for study_index, study in enumerate(BASE.STUDIES):
        train = tuple(s for s in BASE.STUDIES if s != study)
        fit = NESTED.fit_fold(blocks, noise, train)
        frame = sources[study]
        z, inputs = screens[study]
        design = NESTED.design(z, frame[BASE.DEFAULT_BUILTIN].to_numpy(), fit.trees)
        losses = np.empty((2, len(BASE.BUDGETS), 32))
        for j in range(32):
            order = np.random.default_rng(np.random.SeedSequence([20261229, study_index, j])).permutation(len(z))
            for i, k in enumerate(BASE.BUDGETS):
                draw = NESTED.make_draw(*inputs, order[:k], order[k:k + BASE.MAX_EVAL])
                zc, ze = design[draw.cal], design[draw.score]
                for condition, evaluation in enumerate((draw, corrupt(draw, study_index, j))):
                    pred = .5 * (NESTED.candidate(zc, ze, evaluation, fit, NESTED.BASE)
                                 + NESTED.robust_bma(zc, ze, evaluation, fit))
                    losses[condition, i, j] = draw.log_loss(pred)
        results[study] = losses.tolist()
        print(study, np.exp(losses.mean(axis=(1, 2))).round(6).tolist(), flush=True)
    values = np.asarray(list(results.values()))
    by_budget = np.exp(values.mean(axis=(0, 3)))
    pooled = np.exp(values.mean(axis=(0, 2, 3)))
    for k, actual in zip(BASE.BUDGETS, by_budget[0]):
        expected = reference["summary"][str(k)]["mse_over_mid"]["residual17_bma_selected"]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    return {"condition_order": ["clean", "corrupted"], "budgets": BASE.BUDGETS,
            "input_sha256": hashes, "pooled_mse_over_mid": pooled.tolist(),
            "by_budget_mse_over_mid": by_budget.tolist(), "log_mse_over_mid": results,
            "wall_seconds": perf_counter() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=BASE.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with BASE.threadpool_limits(limits=1):
        result = replay(args.bench)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["pooled_mse_over_mid"], flush=True)
