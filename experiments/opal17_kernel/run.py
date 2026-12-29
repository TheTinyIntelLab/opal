# SPDX-License-Identifier: GPL-3.0-only
"""Nested kernel adaptation on the six pinned cancer-cell-line growth studies."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import combinations, product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.opal17_mixture import run as mixture

nested, original = mixture.nested, mixture.original
STUDIES, BUDGETS = mixture.STUDIES, mixture.BUDGETS
INNER_BLEND = mixture.Blend(0.25, 1.0)
PUBLISHED_INCUMBENT = 0.57078554
TARGET = 0.55936983
MARGIN = 0.002
BUDGET_LIMIT = 1.01
STUDY_LIMIT = 1.05
CONSTANT = 0.25
FEATURE_CLIP = 5.0
RESIDUAL_CLIP = 3.0
BANDWIDTH_PAIRS = 65536
BANDWIDTH_SEED = 2718
CONTROL_NAMES = ("neural_mean", "disagreement_only", "rbf_only")


@dataclass(frozen=True)
class Kernel:
    rho: float
    ridge: float
    beta: float


GRID = tuple(Kernel(*values) for values in product(
    (0.0, 0.5, 2.0), (1.0, 4.0, 16.0), (0.25, 0.5, 0.75),
))


def standardize(matrix, neural):
    return np.clip((matrix - neural.mean) / neural.scale, -FEATURE_CLIP, FEATURE_CLIP)


def bandwidth_squared(training_features):
    # Uniform sampling of distinct row pairs keeps the median estimate bounded in memory.
    rng = np.random.default_rng(BANDWIDTH_SEED)
    count = len(training_features)
    left = rng.integers(count, size=BANDWIDTH_PAIRS)
    right = rng.integers(count - 1, size=BANDWIDTH_PAIRS)
    right += right >= left
    difference = training_features[left] - training_features[right]
    return max(float(np.median(np.einsum("ij,ij->i", difference, difference))), 1e-12)


def kernel_components(features, disagreement, cal, score, bandwidth_sq):
    # The first k rows are Kcc, the rest are Kec. There is no score-by-score matrix.
    rows = np.r_[cal, score]
    study = CONSTANT + disagreement[rows] @ disagreement[cal].T
    rbf = cdist(features[rows], features[cal], metric="sqeuclidean")
    rbf *= -0.5 / bandwidth_sq
    np.exp(rbf, out=rbf)
    return study, rbf


def correction(kernel, residual, ridge):
    k = len(residual)
    system = kernel[:k] + ridge * np.eye(k)
    weights = cho_solve(cho_factor(system, lower=True, check_finite=False),
                        residual, check_finite=False)
    return kernel[k:] @ weights


def blend_losses(draw, incumbent, prediction, betas):
    # MSE(incumbent + beta * (prediction - incumbent)) is quadratic in beta.
    error = incumbent - draw.truth
    delta = prediction - incumbent
    mse = (np.mean(error**2) + 2 * betas * np.mean(error * delta)
           + betas**2 * np.mean(delta**2))
    return np.log(mse / np.mean((draw.mid - draw.truth)**2))


def matched_scores(draw, base, neural, study, rbf, residual, option):
    rho, ridge, beta = option.rho, option.ridge, option.beta
    study_delta = correction(study, residual, ridge)
    kernel_delta = correction(study + rho * rbf, residual, ridge) if rho else study_delta
    rbf_delta = correction(CONSTANT + rho * rbf, residual, ridge)
    return {
        name: draw.log_loss((1 - beta) * base + beta * (neural + draw.scale * delta))
        for name, delta in zip(("kernel", *CONTROL_NAMES), (kernel_delta, 0.0, study_delta, rbf_delta))
    }


def score(z, priors, features, draws, fit, sigma, bandwidth_sq,
          count, *, incumbent, candidates=(), selected=None, diagnostic=None):
    shape = (len(BUDGETS), count)
    bma_logs = np.empty((*shape, 2))
    incumbent_options = mixture.ADAPTIVE if candidates else (incumbent,)
    mixture_logs = {blend: np.empty(shape) for blend in incumbent_options}
    kernel_logs = {option: np.empty(shape) for option in candidates}
    controls = {}
    if diagnostic is not None:
        controls = {name: np.empty(shape) for name in (
            "selected", *CONTROL_NAMES, "unguarded_kernel", *(f"unguarded_{name}" for name in CONTROL_NAMES),
        )}
    pairs = tuple(dict.fromkeys((option.rho, option.ridge) for option in candidates))
    groups = {pair: [option for option in candidates if (option.rho, option.ridge) == pair]
              for pair in pairs}
    mean = priors.mean(axis=1)
    disagreement = (priors - mean[:, None]) / (np.sqrt(priors.shape[1] - 1) * sigma)
    for j, budget_draws in enumerate(draws):
        for i, draw in enumerate(budget_draws[:count]):
            c, e = draw.cal, draw.score
            zc, ze = z[c], z[e]
            residual17 = nested.candidate(zc, ze, draw, fit, nested.BASE)
            bma = 0.5 * (residual17 + nested.robust_bma(zc, ze, draw, fit))
            bma_logs[j, i] = draw.log_loss(residual17), draw.log_loss(bma)
            cost = mixture.robust_cost(priors[c], draw.residual, sigma)
            base = mixture.mix(draw, bma, priors[e], cost, incumbent)
            for option, logs in mixture_logs.items():
                logs[j, i] = draw.log_loss(mixture.mix(draw, bma, priors[e], cost, option))
            if not candidates and diagnostic is None:
                continue
            study, rbf = kernel_components(features, disagreement, c, e, bandwidth_sq)
            residual = np.clip(draw.residual - mean[c], -RESIDUAL_CLIP * sigma, RESIDUAL_CLIP * sigma)
            neural = draw.mid + draw.scale * mean[e]
            if candidates:
                for (rho, ridge), options in groups.items():
                    kernel = study + rho * rbf if rho else study
                    prediction = neural + draw.scale * correction(kernel, residual, ridge)
                    losses = blend_losses(draw, base, prediction, np.asarray([option.beta for option in options]))
                    for option, loss in zip(options, losses):
                        kernel_logs[option][j, i] = loss
            else:
                unguarded = matched_scores(draw, base, neural, study, rbf, residual, diagnostic)
                for name, loss in unguarded.items():
                    controls[f"unguarded_{name}"][j, i] = loss
                if selected is None:
                    chosen = dict.fromkeys(unguarded, mixture_logs[incumbent][j, i])
                else:
                    chosen = unguarded if selected == diagnostic else matched_scores(
                        draw, base, neural, study, rbf, residual, selected,
                    )
                controls["selected"][j, i] = chosen["kernel"]
                for name in CONTROL_NAMES:
                    controls[name][j, i] = chosen[name]
    return bma_logs, mixture_logs, kernel_logs, controls


def select_kernel(validation):
    base = np.asarray([blends[INNER_BLEND] for _, blends, _, _ in validation])
    trials = []
    for option in GRID:
        delta = np.asarray([kernels[option] for _, _, kernels, _ in validation]) - base
        budgets = np.exp(delta.mean(axis=(0, 2)))
        studies = np.exp(delta.mean(axis=(1, 2)))
        trials.append({
            **asdict(option),
            "pooled_log_delta": float(delta.mean()),
            "budget_ratios": budgets.tolist(),
            "validation_study_ratios": studies.tolist(),
            "passes_guards": bool((budgets <= BUDGET_LIMIT).all() and (studies <= STUDY_LIMIT).all()),
        })
    best = min(trials, key=lambda trial: trial["pooled_log_delta"])
    diagnostic = Kernel(best["rho"], best["ridge"], best["beta"])
    eligible = [trial for trial in trials if trial["passes_guards"]]
    if not eligible:
        return None, diagnostic, trials
    selected = min(eligible, key=lambda trial: trial["pooled_log_delta"])
    if selected["pooled_log_delta"] >= -MARGIN:
        return None, diagnostic, trials
    return Kernel(selected["rho"], selected["ridge"], selected["beta"]), diagnostic, trials


def summarize(outer):
    rng = np.random.default_rng(314159)
    resamples = rng.integers(0, len(STUDIES), (4000, len(STUDIES)))
    summary = {}
    for label, j in (("pooled", slice(None)), *zip(map(str, BUDGETS), range(len(BUDGETS)))):
        values = {name: np.asarray([outer[study][name][j].mean() for study in STUDIES])
                  for name in outer[STUDIES[0]]}
        paired = {}
        for name, value in values.items():
            if name == "incumbent":
                continue
            delta = value - values["incumbent"]
            paired[name] = {
                "ratio": float(np.exp(delta.mean())),
                "study_bootstrap_95": np.exp(np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975])).tolist(),
                "studies_improved": int((delta < 0).sum()),
                "study_ratios": dict(zip(STUDIES, np.exp(delta).tolist())),
            }
        summary[label] = {
            "mse_over_mid": {name: float(np.exp(value.mean())) for name, value in values.items()},
            "vs_incumbent": paired,
        }
    return summary


def evaluate(bench, *, smoke=False):
    started = perf_counter()
    sources, hashes, nested_reference = mixture.load_inputs(bench)
    mixture_reference = json.loads((mixture.HERE / "results.json").read_text(encoding="utf-8"))
    inner_count, outer_count = (1, 1) if smoke else (nested.INNER_DRAWS, nested.OUTER_DRAWS)
    outer_studies = STUDIES[:1] if smoke else STUDIES
    screens, matrices, training_rows, targets, noise, draws = {}, {}, {}, {}, {}, {}
    blocks = original.prepare_training(sources)
    for study, frame in sources.items():
        z, inputs = nested.prepare_screen(frame)
        screens[study] = z
        matrices[study] = frame[mixture.FEATURES].to_numpy()
        index = np.random.default_rng(2718 + STUDIES.index(study)).choice(
            len(frame), min(len(frame), original.MAX_TRAIN), replace=False,
        )
        training_rows[study] = matrices[study][index]
        targets[study] = inputs[0][index]
        residual = inputs[0] - z @ blocks[study][0]
        noise[study] = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)
        orders = [np.random.default_rng(np.random.SeedSequence(
            [20261229, STUDIES.index(study), i]
        )).permutation(len(frame)) for i in range(outer_count)]
        draws[study] = [[nested.make_draw(*inputs, order[:k], order[k:k + original.MAX_EVAL])
                         for order in orders] for k in BUDGETS]

    inner, outer, choices = {}, {}, {}
    inner_fits = 0
    for excluded in combinations(STUDIES, 2):
        validation_studies = [held for held, outer_study in (excluded, excluded[::-1])
                              if outer_study in outer_studies]
        if not validation_studies:
            continue
        training = [study for study in STUDIES if study not in excluded]
        fit = nested.fit_fold(blocks, noise, training)
        neural = mixture.fit_neural(training_rows, targets, training)
        inner_fits += 1
        bandwidth_sq = bandwidth_squared(standardize(
            np.concatenate([training_rows[study] for study in training]), neural,
        ))
        for held in validation_studies:
            inner[excluded, held] = score(
                nested.design(screens[held], matrices[held], fit.trees),
                neural.predict(matrices[held]), standardize(matrices[held], neural),
                draws[held], fit, neural.sigma, bandwidth_sq, inner_count,
                incumbent=INNER_BLEND, candidates=GRID,
            )
        print(f"Scored inner split {' / '.join(excluded)}", flush=True)

    for held in outer_studies:
        training = [study for study in STUDIES if study != held]
        validation = [inner[tuple(sorted((held, study))), study] for study in training]
        baseline_inner = np.asarray([baseline for baseline, _, _, _ in validation])
        bma_choice = nested.select(lambda i: nested.objective(baseline_inner[..., i]), (0, 1))
        objectives = {option: nested.objective(np.asarray([
            blends[option] for _, blends, _, _ in validation
        ])) for option in mixture.ADAPTIVE}
        incumbent = nested.select(objectives.__getitem__, mixture.ADAPTIVE)
        selected, diagnostic, trials = select_kernel(validation)
        if not smoke:
            expected_bma = nested_reference["feature_sets"]["residual17"]["fold_choices"][held]["bma_blend"]
            if not expected_bma or not bma_choice:
                raise ValueError(f"Failed to replay selected half-BMA for {held}")
            expected = mixture_reference["fold_choices"][held]["adaptive"]
            if asdict(incumbent) != expected:
                raise ValueError(f"Failed to replay selected neural mixture for {held}: {incumbent}")
        fit = nested.fit_fold(blocks, noise, training)
        neural = mixture.fit_neural(training_rows, targets, training)
        bandwidth_sq = bandwidth_squared(standardize(
            np.concatenate([training_rows[study] for study in training]), neural,
        ))
        baseline, blend, _, controls = score(
            nested.design(screens[held], matrices[held], fit.trees),
            neural.predict(matrices[held]), standardize(matrices[held], neural),
            draws[held], fit, neural.sigma, bandwidth_sq, outer_count,
            incumbent=incumbent, selected=selected, diagnostic=diagnostic,
        )
        if not smoke:
            previous = mixture_reference["per_study_log_loss"][held]
            np.testing.assert_allclose(baseline[..., 1], previous["bma"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(blend[incumbent], previous["adaptive"], rtol=0, atol=1e-10)
        outer[held] = {"incumbent": blend[incumbent], "bma": baseline[..., 1], **controls}
        choices[held] = {
            "validation_studies": training,
            "incumbent": asdict(incumbent),
            "incumbent_inner_objectives": [
                {**asdict(option), "objective": value} for option, value in objectives.items()
            ],
            "kernel": asdict(selected) if selected is not None else None,
            "unguarded_kernel": asdict(diagnostic),
            "inner_trials": trials,
            "outer_sigma": neural.sigma,
            "outer_bandwidth": float(np.sqrt(bandwidth_sq)),
        }
        print(f"Scored outer fold {held}, selected={selected}, unguarded={diagnostic}", flush=True)

    summary = None if smoke else summarize(outer)
    gate = None
    if not smoke:
        selected_pooled = summary["pooled"]["vs_incumbent"]["selected"]
        budget_ratios = [summary[str(k)]["vs_incumbent"]["selected"]["ratio"] for k in BUDGETS]
        gate = {
            "target_met": summary["pooled"]["mse_over_mid"]["selected"] <= TARGET,
            "budget_guard_passed": max(budget_ratios) <= BUDGET_LIMIT,
            "study_guard_passed": max(selected_pooled["study_ratios"].values()) <= STUDY_LIMIT,
        }
        gate["passed"] = all(gate.values())
    return {
        "format": "opal-experimental-kernel-adaptation-v1",
        "smoke": smoke,
        "input_sha256": hashes,
        "frozen_weights_sha256": nested_reference["frozen_weights_sha256"],
        "versions": {"torch": mixture.torch.__version__, "numpy": np.__version__,
                     "pandas": original.pd.__version__, "scikit_learn": original.sklearn_version},
        "studies": STUDIES, "features": mixture.FEATURES, "budgets": BUDGETS,
        "inner_draws": inner_count, "outer_draws": outer_count,
        "num_inner_fits": inner_fits,
        "num_outer_fits": len(outer),
        "max_training_pairs_per_study": original.MAX_TRAIN,
        "max_scored_pairs_per_draw": original.MAX_EVAL,
        "fit": {"epochs": mixture.EPOCHS, "batch_size": mixture.BATCH_SIZE,
                "learning_rate": mixture.LEARNING_RATE,
                "embedding_penalty": mixture.EMBEDDING_PENALTY},
        "protocol": {
            "inner_incumbent_approximation": asdict(INNER_BLEND),
            "outer_incumbent_replayed_per_draw": not smoke,
            "kernel_candidates": len(GRID), "reference_candidates": 1,
            "inner_log_loss_margin": MARGIN,
            "max_budget_ratio": BUDGET_LIMIT, "max_study_ratio": STUDY_LIMIT,
            "feature_clip": FEATURE_CLIP, "residual_clip_sigma": RESIDUAL_CLIP,
            "constant": CONSTANT, "bandwidth_seed": BANDWIDTH_SEED,
            "bandwidth_sample_pairs": BANDWIDTH_PAIRS,
            "published_incumbent": PUBLISHED_INCUMBENT, "target": TARGET,
        },
        "fold_choices": choices, "summary": summary, "promotion_gate": gate,
        "per_study_log_loss": {
            study: {name: logs.tolist() for name, logs in methods.items()}
            for study, methods in outer.items()
        },
        "runtime_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=original.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use one outer study and one draw per budget.")
    args = parser.parse_args()
    mixture.torch.set_num_threads(1)
    with original.threadpool_limits(limits=1):
        report = evaluate(args.bench, smoke=args.smoke)
    output = args.out if args.out is not None else HERE / ("smoke.json" if args.smoke else "results.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output} in {report['runtime_seconds']:.1f}s", flush=True)
    if not args.smoke:
        scores = report["summary"]["pooled"]["mse_over_mid"]
        print(f"Selected {scores['selected']:.8f}, incumbent {scores['incumbent']:.8f}, target {TARGET:.8f}", flush=True)


if __name__ == "__main__":
    main()
