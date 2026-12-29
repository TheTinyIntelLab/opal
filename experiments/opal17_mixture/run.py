# SPDX-License-Identifier: GPL-3.0-only
"""Evaluate a neural study-prior mixture on the pinned development studies."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.opal17_nested import run as nested

original = nested.original
STUDIES, BUDGETS = original.STUDIES, original.BUDGETS
FEATURES = original.DEFAULT_BUILTIN
EPOCHS = 40
BATCH_SIZE = 512
EMBEDDING_PENALTY = 0.01
LEARNING_RATE = 0.002


@dataclass(frozen=True)
class Blend:
    alpha: float
    temperature: float | None = None


BASE = Blend(0.0)
ADAPTIVE = (BASE, *(Blend(alpha, temperature) for alpha, temperature in
                   product((0.25, 0.5, 1.0), (16.0, 4.0, 1.0))))
UNIFORM = tuple(Blend(alpha) for alpha in (0.0, 0.25, 0.5, 1.0))
OPTIONS = ADAPTIVE + UNIFORM[1:]


class ResidualNetwork(nn.Module):
    def __init__(self, studies):
        super().__init__()
        self.embedding = nn.Embedding(studies, 8)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES) + 8, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1),
        )

    def forward(self, features, study):
        return self.layers(torch.cat((features, self.embedding(study)), dim=1)).squeeze(1)


@dataclass
class NeuralFit:
    network: ResidualNetwork
    mean: np.ndarray
    scale: np.ndarray
    sigma: float

    @torch.inference_mode()
    def predict(self, matrix):
        features = torch.as_tensor((matrix - self.mean) / self.scale, dtype=torch.float32)
        predictions = [
            self.network(features, torch.full((len(features),), study)).numpy()
            for study in range(self.network.embedding.num_embeddings)
        ]
        return np.column_stack(predictions).astype(np.float64)


def fit_neural(matrices, targets, training):
    counts = [len(targets[study]) for study in training]
    # Each study contributes equally to input normalization and training loss.
    study_index = torch.as_tensor(np.repeat(np.arange(len(training)), counts))
    weights = np.repeat(np.sum(counts) / (len(counts) * np.asarray(counts)), counts)
    raw = np.concatenate([matrices[study] for study in training])
    mean = np.average(raw, axis=0, weights=weights)
    scale = np.sqrt(np.average((raw - mean) ** 2, axis=0, weights=weights)).clip(min=1e-6)
    features = torch.as_tensor((raw - mean) / scale, dtype=torch.float32)
    target = torch.as_tensor(np.concatenate([targets[study] for study in training]), dtype=torch.float32)
    row_weights = torch.as_tensor(weights, dtype=torch.float32)

    torch.manual_seed(2718)
    order = torch.Generator().manual_seed(2718)
    network = ResidualNetwork(len(training))
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(target), generator=order).split(BATCH_SIZE):
            estimate = network(features[batch], study_index[batch])
            loss = F.huber_loss(estimate, target[batch], reduction="none", delta=1.5)
            objective = (row_weights[batch] * loss).mean()
            objective = objective + EMBEDDING_PENALTY * network.embedding.weight.square().mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
    network.eval()
    with torch.inference_mode():
        residuals = (target - network(features, study_index)).numpy()
    by_study = np.split(residuals, np.cumsum(counts)[:-1])
    sigma = max(0.08, float(np.median([
        1.4826 * np.median(np.abs(error - np.median(error))) for error in by_study
    ])))
    return NeuralFit(network, mean, scale, sigma)


def robust_cost(priors, observed, sigma):
    magnitude = np.abs(observed[:, None] - priors) / sigma
    huber = np.where(magnitude <= 1.5, 0.5 * magnitude**2, 1.5 * (magnitude - 0.75))
    return huber.sum(axis=0)


def mix(draw, baseline, score_priors, cost, blend):
    alpha = blend.alpha * max(0.0, (20 - len(draw.cal)) / 15)
    if alpha == 0.0:
        return baseline
    if blend.temperature is None:
        residual = score_priors.mean(axis=1)
    else:
        weights = np.exp(-(cost - cost.min()) / blend.temperature)
        residual = score_priors @ (weights / weights.sum())
    return (1.0 - alpha) * baseline + alpha * (draw.mid + draw.scale * residual)


def score(z, priors, draws, fit, sigma, options, count):
    baseline_logs = np.empty((len(BUDGETS), count, 2))
    mixture_logs = {blend: np.empty((len(BUDGETS), count)) for blend in options}
    for j, budget_draws in enumerate(draws):
        for i, draw in enumerate(budget_draws[:count]):
            zc, ze = z[draw.cal], z[draw.score]
            residual17 = nested.candidate(zc, ze, draw, fit, nested.BASE)
            half_bma = 0.5 * (residual17 + nested.robust_bma(zc, ze, draw, fit))
            baseline_logs[j, i] = draw.log_loss(residual17), draw.log_loss(half_bma)
            if BUDGETS[j] >= 20:
                for logs in mixture_logs.values():
                    logs[j, i] = baseline_logs[j, i, 1]
                continue
            cost = robust_cost(priors[draw.cal], draw.residual, sigma)
            scored = priors[draw.score]
            for blend, logs in mixture_logs.items():
                prediction = mix(draw, half_bma, scored, cost, blend)
                logs[j, i] = draw.log_loss(prediction)
    return baseline_logs, mixture_logs


def load_inputs(bench):
    reference = json.loads((HERE.parent / "opal17_nested" / "results.json").read_text(encoding="utf-8"))
    paths = [nested.DATA / name for name in (
        "gene_pair_priors.csv.gz", "gene_synonyms.csv.gz", original.CACHE_NAME,
    )]
    paths.extend(bench / "by_source" / f"{study}.csv.gz" for study in STUDIES)
    for path in paths:
        if original.sha256(path) != reference["input_sha256"][path.name]:
            raise ValueError(f"Pinned input hash mismatch for {path.name}")
    frozen = original.ROOT / "src" / "weights" / "default.json"
    if original.sha256(frozen) != reference["frozen_weights_sha256"]:
        raise ValueError("Frozen v2 weights hash mismatch")
    sources, hashes = original.load_studies(bench, nested.DATA, None)
    return sources, hashes, reference


def summarize(logs):
    rng = np.random.default_rng(314159)
    resamples = rng.integers(0, len(STUDIES), (4000, len(STUDIES)))
    summary = {}
    for label, j in (("pooled", slice(None)), *zip(map(str, BUDGETS), range(len(BUDGETS)))):
        values = {name: data[:, j].reshape(len(STUDIES), -1).mean(axis=1)
                  for name, data in logs.items()}
        paired = {}
        comparisons = (
            ("adaptive", "bma"), ("uniform_selected", "bma"),
            ("uniform_matched_alpha", "bma"), ("adaptive", "uniform_matched_alpha"),
        )
        for method, reference in comparisons:
            delta = values[method] - values[reference]
            paired[f"{method}_vs_{reference}"] = {
                "ratio": float(np.exp(delta.mean())),
                "study_bootstrap_95": np.exp(np.quantile(delta[resamples].mean(axis=1), [0.025, 0.975])).tolist(),
                "studies_improved": int((delta < 0).sum()),
                "study_ratios": dict(zip(STUDIES, np.exp(delta).tolist())),
            }
        summary[label] = {
            "mse_over_mid": {name: float(np.exp(value.mean())) for name, value in values.items()},
            "paired": paired,
        }
    return summary


def evaluate(bench):
    sources, hashes, reference = load_inputs(bench)
    blocks = original.prepare_training(sources)
    screens, noise, draws, matrices, neural_matrices, targets = {}, {}, {}, {}, {}, {}
    for study, frame in sources.items():
        z, inputs = nested.prepare_screen(frame)
        screens[study] = z
        matrices[study] = frame[FEATURES].to_numpy()
        # Use the same feature rows and training cap as the original tree.
        index = np.random.default_rng(2718 + STUDIES.index(study)).choice(
            len(frame), min(len(frame), original.MAX_TRAIN), replace=False,
        )
        neural_matrices[study] = matrices[study][index]
        targets[study] = inputs[0][index]
        residual = inputs[0] - z @ blocks[study][0]
        noise[study] = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)
        orders = [np.random.default_rng(np.random.SeedSequence(
            [20261229, STUDIES.index(study), i]
        )).permutation(len(frame)) for i in range(nested.OUTER_DRAWS)]
        draws[study] = [[nested.make_draw(*inputs, order[:k], order[k:k + original.MAX_EVAL])
                         for order in orders] for k in BUDGETS]

    inner, outer, choices = {}, {}, {}
    for excluded in combinations(STUDIES, 2):
        training = [study for study in STUDIES if study not in excluded]
        fit = nested.fit_fold(blocks, noise, training)
        neural = fit_neural(neural_matrices, targets, training)
        for held in excluded:
            baseline, blends = score(
                nested.design(screens[held], matrices[held], fit.trees),
                neural.predict(matrices[held]), draws[held], fit, neural.sigma,
                OPTIONS, nested.INNER_DRAWS,
            )
            inner[excluded, held] = baseline, blends
        print(f"Scored inner split {' / '.join(excluded)}", flush=True)

    for held in STUDIES:
        training = [study for study in STUDIES if study != held]
        validation = [inner[tuple(sorted((held, study))), study] for study in training]
        baseline_inner = np.asarray([baseline for baseline, _ in validation])
        bma_choice = nested.select(lambda i: nested.objective(baseline_inner[..., i]), (0, 1))
        expected = reference["feature_sets"]["residual17"]["fold_choices"][held]["bma_blend"]
        if not expected or not bma_choice:
            raise ValueError(f"Failed to reproduce selected half-BMA as the reference for {held}")
        objectives = {option: nested.objective(np.asarray([blends[option] for _, blends in validation]))
                      for option in OPTIONS}
        adaptive = nested.select(objectives.__getitem__, ADAPTIVE)
        uniform = nested.select(objectives.__getitem__, UNIFORM)
        matched = Blend(adaptive.alpha)
        fit = nested.fit_fold(blocks, noise, training)
        neural = fit_neural(neural_matrices, targets, training)
        baseline, blends = score(
            nested.design(screens[held], matrices[held], fit.trees),
            neural.predict(matrices[held]), draws[held], fit, neural.sigma,
            tuple(dict.fromkeys((BASE, adaptive, uniform, matched))), nested.OUTER_DRAWS,
        )
        np.testing.assert_array_equal(blends[BASE], baseline[..., 1])
        outer[held] = {
            "residual17": baseline[..., 0], "bma": blends[BASE],
            "adaptive": blends[adaptive], "uniform_selected": blends[uniform],
            "uniform_matched_alpha": blends[matched],
        }
        choices[held] = {
            "training_studies": training, "sigma": neural.sigma,
            "bma_inner_objectives": [nested.objective(baseline_inner[..., i]) for i in (0, 1)],
            "adaptive": vars(adaptive), "uniform_selected": vars(uniform),
            "inner_objectives": [{**vars(blend), "objective": value} for blend, value in objectives.items()],
        }
        print(f"Scored outer fold {held}, adaptive={adaptive}, uniform={uniform}", flush=True)

    logs = {name: np.asarray([outer[study][name] for study in STUDIES]) for name in outer[STUDIES[0]]}
    summary = summarize(logs)
    for label, row in summary.items():
        expected = reference["summary"][label]["mse_over_mid"]["residual17_bma_selected"]
        np.testing.assert_allclose(row["mse_over_mid"]["bma"], expected, rtol=0, atol=1e-10)
    return {
        "format": "opal-experimental-neural-mixture-v1",
        "input_sha256": hashes,
        "frozen_weights_sha256": reference["frozen_weights_sha256"],
        "versions": {"torch": torch.__version__, "numpy": np.__version__,
                     "pandas": original.pd.__version__, "scikit_learn": original.sklearn_version},
        "studies": STUDIES, "features": FEATURES, "budgets": BUDGETS,
        "inner_draws": nested.INNER_DRAWS, "outer_draws": nested.OUTER_DRAWS,
        "max_training_pairs_per_study": original.MAX_TRAIN,
        "max_scored_pairs_per_draw": original.MAX_EVAL,
        "fit": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                "embedding_penalty": EMBEDDING_PENALTY},
        "fold_choices": choices, "summary": summary,
        "per_study_log_loss": {
            study: {name: scores.tolist() for name, scores in methods.items()}
            for study, methods in outer.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=original.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with original.threadpool_limits(limits=1):
        report = evaluate(args.bench)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}; reproduced pooled BMA {report['summary']['pooled']['mse_over_mid']['bma']:.8f}", flush=True)


if __name__ == "__main__":
    main()
