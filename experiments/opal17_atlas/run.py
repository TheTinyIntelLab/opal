# SPDX-License-Identifier: GPL-3.0-only
"""Replay the frozen round-one pair atlas on six pinned development studies."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.opal17_kernel import run as kernel

RESEARCH = HERE.parent / "opal17_research"
sys.path.insert(0, str(RESEARCH))
from contamination import shared_shift
from robust_reference import corrupt

mixture, nested, base = kernel.mixture, kernel.nested, kernel.original
STUDIES, BUDGETS = base.STUDIES, base.BUDGETS
CONDITIONS = ("clean", "random_shift", "shared_gene_shift")
CORE = ("mid", "residual17", "bma", "kernel", "equal_blend", "atlas")
CONTROLS = ("atlas_post_kernel", "atlas_kernel_only", "atlas_bma_only",
            "projected_post_kernel", "projected_kernel_only", "projected_bma_only",
            "projected", "raw_recalibrated", "shuffled_recalibrated", "gene_recalibrated")
CHANNELS = ("pair", "shuffled", "gene", "raw")
AMPLITUDES = (0.25, 0.5, 1.0)
METHODS = (*CORE, *CONTROLS, *(f"post_{channel}_{amp:g}" for channel in CHANNELS for amp in AMPLITUDES
                               if (channel, amp) != ("pair", 0.5)))
DIAGNOSTICS = ("recurrent_sse_fraction", "intercept_r2", "nuisance_r2", "design_r2",
               "design_pair_r2", "design_pair_gene_r2", "design_raw_features_r2")


def canonical_keys(a, b):
    return a.where(a < b, b) + "|" + b.where(a < b, a)


def mad_scale(residual):
    return max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)


@dataclass
class TrainingScreen:
    block: tuple
    x: np.ndarray
    y: np.ndarray
    noise: float
    pair: pd.Series
    raw: pd.Series
    gene: pd.Series


def prepare_training(sources):
    blocks = base.prepare_training(sources)
    trained = {}
    for name, frame in sources.items():
        z, scale = base.screen_design(frame)
        target = (frame.y.to_numpy() - frame.MID.to_numpy()) / scale
        error = target - z @ blocks[name][0]
        noise = mad_scale(error)
        standardized = np.clip(error / noise, -4, 4)
        genes = pd.Series(np.tile(standardized, 2), index=np.r_[frame.a.values, frame.b.values])
        groups = genes.groupby(level=0)
        index = np.random.default_rng(2718 + STUDIES.index(name)).choice(
            len(frame), min(len(frame), base.MAX_TRAIN), replace=False,
        )
        trained[name] = TrainingScreen(
            blocks[name], frame[mixture.FEATURES].to_numpy()[index], target[index], noise,
            pd.Series(standardized, index=frame.key), pd.Series(np.clip(target, -4, 4), index=frame.key),
            groups.sum() / (groups.size() + 3),
        )
    return trained


def lookup(table, keys):
    return table.reindex(keys).fillna(0).to_numpy()


def pair_table(training):
    values = pd.concat([screen.pair for screen in training.values()], axis=1)
    return values.mean(axis=1), values.count(axis=1)


def offset_channels(training, frame, s0, index):
    table, counts = pair_table(training)
    recurrence = lookup(counts, frame.key)
    pair = lookup(table, frame.key) * s0
    seen = recurrence > 0
    np.testing.assert_array_equal(pair[~seen], 0.0)
    swapped = canonical_keys(frame.b, frame.a)
    np.testing.assert_array_equal(lookup(table, swapped) * s0, pair)
    shuffled = pair.copy()
    shuffled[seen] = np.random.default_rng(4321 + index).permutation(pair[seen])
    raw_table = pd.concat([screen.raw for screen in training.values()], axis=1).mean(axis=1)
    gene_table = pd.concat([screen.gene for screen in training.values()], axis=1).mean(axis=1)
    gene = (lookup(gene_table, frame.a) + lookup(gene_table, frame.b)) * s0
    return table, recurrence, dict(pair=pair, shuffled=shuffled, gene=gene, raw=lookup(raw_table, frame.key))


@dataclass(frozen=True)
class Draw:
    cal: np.ndarray
    score: np.ndarray
    residual: np.ndarray
    mid: np.ndarray
    scale: float
    gene_cal: np.ndarray
    gene_score: np.ndarray
    gene_counts: np.ndarray


@dataclass
class Query:
    z: np.ndarray
    mid: np.ndarray
    scale: float
    genes: np.ndarray
    raw: np.ndarray

    @classmethod
    def from_features(cls, frame):
        z, scale = base.screen_design(frame)
        _, genes = np.unique(frame[["a", "b"]].to_numpy(), return_inverse=True)
        return cls(z, frame.MID.to_numpy(), scale, genes.reshape(-1, 2), frame[mixture.FEATURES].to_numpy())

    def draw(self, cal, score, observed):
        pair = self.genes[cal].ravel()
        present, inverse, counts = np.unique(pair, return_inverse=True, return_counts=True)
        scored = self.genes[score]
        if len(present):
            indices = np.minimum(np.searchsorted(present, scored), len(present) - 1)
            matched = np.where(present[indices] == scored, indices, len(present))
        else:
            matched = np.zeros_like(scored)
        return Draw(cal, score, (observed - self.mid[cal]) / self.scale, self.mid[score],
                    self.scale, inverse, matched, counts)


@dataclass
class Fold:
    fit: nested.Fit
    neural: mixture.NeuralFit
    incumbent: mixture.Blend
    option: kernel.Kernel | None
    width: float

    @classmethod
    def train(cls, training, choice):
        fit = nested.fit_fold({k: v.block for k, v in training.items()},
                              {k: v.noise for k, v in training.items()}, tuple(training))
        rows = {k: v.x for k, v in training.items()}
        neural = mixture.fit_neural(rows, {k: v.y for k, v in training.items()}, tuple(training))
        width = kernel.bandwidth_squared(kernel.standardize(np.concatenate(list(rows.values())), neural))
        return cls(fit, neural, mixture.Blend(**choice["incumbent"]),
                   kernel.Kernel(**choice["kernel"]) if choice["kernel"] else None, width)

    def parameter_bytes(self):
        values = dict(center=self.fit.center.tolist(), trees=self.fit.trees.to_dict(), s0=self.fit.s0,
                      study_centers=self.fit.study_centers.tolist(),
                      neural={name: p.tolist() for name, p in self.neural.network.state_dict().items()},
                      mean=self.neural.mean.tolist(), scale=self.neural.scale.tolist(), sigma=self.neural.sigma,
                      bandwidth=self.width, incumbent=vars(self.incumbent),
                      kernel=vars(self.option) if self.option else None)
        return len(json.dumps(values, separators=(",", ":"), allow_nan=False).encode("utf-8"))


@dataclass
class PreparedFold:
    fold: Fold
    design: np.ndarray
    priors: np.ndarray
    mean: np.ndarray
    disagreement: np.ndarray
    features: np.ndarray

    @classmethod
    def prepare(cls, fold, query):
        design = nested.design(query.z, query.raw, fold.fit.trees)
        priors = fold.neural.predict(query.raw)
        mean = priors.mean(axis=1)
        disagreement = (priors - mean[:, None]) / (np.sqrt(priors.shape[1] - 1) * fold.neural.sigma)
        return cls(fold, design, priors, mean, disagreement, kernel.standardize(query.raw, fold.neural))

    def for_draw(self, draw):
        matrix = None
        option = self.fold.option
        if option and len(draw.cal):
            study, rbf = kernel.kernel_components(self.features, self.disagreement,
                                                  draw.cal, draw.score, self.fold.width)
            matrix = study + option.rho * rbf
        return DrawPredictor(self, self.design[draw.cal], self.design[draw.score], matrix)


@dataclass
class DrawPredictor:
    prepared: PreparedFold
    zc: np.ndarray
    ze: np.ndarray
    matrix: np.ndarray | None

    def predict(self, draw):
        if not len(draw.cal):
            return draw.mid, draw.mid, draw.mid
        fold = self.prepared.fold
        residual17 = nested.candidate(self.zc, self.ze, draw, fold.fit, nested.BASE)
        bma = 0.5 * (residual17 + nested.robust_bma(self.zc, self.ze, draw, fold.fit))
        priors, mean = self.prepared.priors, self.prepared.mean
        cost = mixture.robust_cost(priors[draw.cal], draw.residual, fold.neural.sigma)
        prediction = mixture.mix(draw, bma, priors[draw.score], cost, fold.incumbent)
        if fold.option:
            clip = 3 * fold.neural.sigma
            residual = np.clip(draw.residual - mean[draw.cal], -clip, clip)
            correction = kernel.correction(self.matrix, residual, fold.option.ridge)
            calibrated = draw.mid + draw.scale * (mean[draw.score] + correction)
            prediction = (1 - fold.option.beta) * prediction + fold.option.beta * calibrated
        return residual17, bma, prediction

    def adjusted(self, draw, offset):
        if not len(draw.cal):
            return draw.mid, draw.mid
        adjusted = replace(draw, residual=draw.residual - offset[draw.cal])
        _, bma, selected = self.predict(adjusted)
        addback = draw.scale * offset[draw.score]
        return selected + addback, bma + addback


def predictions(predictor, draw, channels):
    residual17, bma, selected = predictor.predict(draw)
    pair = 0.5 * channels["pair"]
    shifted_kernel, shifted_bma = predictor.adjusted(draw, pair)
    projected_kernel, projected_bma = predictor.adjusted(draw, 0.5 * channels["projected"])
    values = dict(mid=draw.mid, residual17=residual17, bma=bma, kernel=selected,
                  equal_blend=0.5 * (selected + bma), atlas=0.5 * (shifted_kernel + shifted_bma),
                  atlas_kernel_only=shifted_kernel, atlas_bma_only=shifted_bma,
                  projected_post_kernel=selected + draw.scale * 0.5 * channels["projected"][draw.score],
                  projected_kernel_only=projected_kernel, projected_bma_only=projected_bma,
                  projected=0.5 * (projected_kernel + projected_bma))
    for channel in ("raw", "shuffled", "gene"):
        a, b = predictor.adjusted(draw, 0.5 * channels[channel])
        values[f"{channel}_recalibrated"] = 0.5 * (a + b)
    for channel in CHANNELS:
        for amp in AMPLITUDES:
            name = "atlas_post_kernel" if (channel, amp) == ("pair", 0.5) else f"post_{channel}_{amp:g}"
            values[name] = selected + draw.scale * amp * channels[channel][draw.score]
    return np.stack([values[method] for method in METHODS])


def log_losses(predictions, truth, mid):
    return np.log(np.mean((predictions - truth) ** 2, axis=1) / np.mean((mid - truth) ** 2))


def diagnostic_row(query, prepared, draw, truth, prediction, channels, recurrence):
    ids = draw.score
    error = (truth - prediction) / draw.scale
    sse = error @ error
    z = prepared.design[ids]
    pair, gene = channels["pair"][ids], channels["gene"][ids]
    regressors = (np.ones((len(ids), 1)), query.z[ids], z, np.c_[z, pair],
                  np.c_[z, pair, gene], np.c_[z, query.raw[ids]])
    return [np.sum(error[recurrence[ids] > 0] ** 2) / sse, *(
        1 - np.sum((error - x @ np.linalg.lstsq(x, error, rcond=1e-8)[0]) ** 2) / sse
        for x in regressors
    )]


def peak_rss_bytes():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def score_fold(frame, outcomes, training, choice, study_index, draw_hash, expected):
    started = perf_counter()
    np.testing.assert_array_equal(frame.key, canonical_keys(frame.a, frame.b))
    fold = Fold.train(training, choice)
    query = Query.from_features(frame)
    prepared = PreparedFold.prepare(fold, query)
    baseline_bytes = fold.parameter_bytes()
    atlas_started = perf_counter()
    table, recurrence, channels = offset_channels(training, frame, fold.fit.s0, study_index)
    atlas_fit_seconds = perf_counter() - atlas_started
    # Compact UTF-8 JSON object size before compression, without writing the lookup.
    atlas_bytes = len(json.dumps((0.5 * fold.fit.s0 * table).to_dict(), separators=(",", ":"),
                                 allow_nan=False).encode("utf-8"))
    channels["projected"] = channels["pair"] - prepared.design @ np.linalg.lstsq(
        prepared.design, channels["pair"], rcond=1e-8,
    )[0]
    shape = (len(CONDITIONS), len(BUDGETS), nested.OUTER_DRAWS)
    logs = np.empty((*shape, len(METHODS)))
    strata = np.full((*shape, 4, len(CORE)), np.nan)
    diagnostic = np.empty((*shape[1:], len(DIAGNOSTICS)))
    maximum_reconstruction_error = 0.0
    permutation_checks = 0
    swap_query = Query.from_features(frame.assign(a=frame.b, b=frame.a, sa=frame.sb, sb=frame.sa))
    np.testing.assert_array_equal(swap_query.genes, query.genes[:, ::-1])
    no_cal = query.draw(np.array([], dtype=int), np.arange(min(len(frame), 20)), np.array([]))
    for result in prepared.for_draw(no_cal).adjusted(no_cal, 0.5 * channels["pair"]):
        np.testing.assert_array_equal(result, no_cal.mid)
    for j in range(nested.OUTER_DRAWS):
        order = np.random.default_rng(np.random.SeedSequence([20261229, study_index, j])).permutation(len(frame))
        for pos, k in enumerate(BUDGETS):
            cal, score = order[:k], order[k:k + base.MAX_EVAL]
            for indices in (cal, score):
                draw_hash.update(np.asarray([len(indices)], dtype="<i8").tobytes())
                draw_hash.update(indices.astype("<i8", copy=False).tobytes())
            draw = query.draw(cal, score, outcomes[cal])
            assert not hasattr(draw, "truth")
            truth = outcomes[score]
            predictor = prepared.for_draw(draw)
            scored_recurrence = recurrence[score]
            masks = (scored_recurrence == 0, scored_recurrence == 1,
                     scored_recurrence == 2, scored_recurrence >= 3)
            examples = draw, corrupt(draw, study_index, j), shared_shift(draw, study_index, j)
            for condition, example in enumerate(examples):
                values = predictions(predictor, example, channels)
                logs[condition, pos, j] = log_losses(values, truth, draw.mid)
                for m, mask in enumerate(masks):
                    if mask.any() and np.any(truth[mask] != draw.mid[mask]):
                        strata[condition, pos, j, m] = log_losses(values[:len(CORE), mask], truth[mask], draw.mid[mask])

                # Rebuild the primary from stored training-study means and raw scores.
                direct = lookup(table, frame.key.iloc[cal]) * fold.fit.s0 * 0.5
                adjusted = replace(example, residual=example.residual - direct)
                _, bma, selected = predictor.predict(adjusted)
                direct_score = lookup(table, frame.key.iloc[score]) * fold.fit.s0 * 0.5
                reconstructed = 0.5 * (selected + bma) + draw.scale * direct_score
                actual = values[METHODS.index("atlas")]
                maximum_reconstruction_error = max(maximum_reconstruction_error,
                                                   float(np.max(np.abs(reconstructed - actual))))
                np.testing.assert_allclose(reconstructed, actual, rtol=0, atol=1e-12)
                if j == 0:
                    permuted = outcomes.copy()
                    permuted[score] = np.random.default_rng(9201 + k).permutation(truth)
                    audit_draw = query.draw(cal, score, permuted[cal])
                    swapped_draw = swap_query.draw(cal, score, outcomes[cal])
                    if condition:
                        shift = (corrupt, shared_shift)[condition - 1]
                        audit_draw = shift(audit_draw, study_index, j)
                        # Use the matched corrupted observations for the orientation audit.
                        swapped_draw = replace(swapped_draw, residual=example.residual)
                    np.testing.assert_array_equal(predictions(predictor, audit_draw, channels), values)
                    np.testing.assert_allclose(predictions(predictor, swapped_draw, channels), values, rtol=0, atol=1e-12)
                    permutation_checks += 1
                if condition == 0:
                    diagnostic[pos, j] = diagnostic_row(
                        query, prepared, draw, truth, values[METHODS.index("kernel")], channels, recurrence,
                    )

    replay_error = float(np.max(np.abs(logs[0, ..., METHODS.index("kernel")] - expected)))
    np.testing.assert_allclose(logs[0, ..., METHODS.index("kernel")], expected, rtol=0, atol=1e-10)
    subset = {"0": recurrence == 0, "1": recurrence == 1, "2": recurrence == 2, "3+": recurrence >= 3}
    return logs, strata, {
        "kernel_max_absolute_log_loss_error": replay_error,
        "primary_reconstruction_max_absolute_error": maximum_reconstruction_error,
        "permutation_and_orientation_checks": permutation_checks,
        "rows_by_training_study_recurrence": {label: int(mask.sum()) for label, mask in subset.items()},
        "rows_with_overlap_by_training_study": {
            name: int(frame.key.isin(screen.pair.index).sum()) for name, screen in training.items()
        },
        "target_scale": query.scale, "training_s0": fold.fit.s0,
        "diagnostic_mean": dict(zip(DIAGNOSTICS, diagnostic.mean(axis=(0, 1)).tolist())),
        "diagnostic_by_budget": {
            k: dict(zip(DIAGNOSTICS, diagnostic[pos].mean(axis=0).tolist())) for pos, k in enumerate(BUDGETS)
        },
        "model_bytes": {"kernel_and_bma_compact_json": baseline_bytes,
                        "atlas_compact_json_increment": atlas_bytes,
                        "combined_compact_json": baseline_bytes + atlas_bytes},
        "atlas_entries": len(table),
        "atlas_build_and_lookup_seconds": atlas_fit_seconds,
        "wall_seconds": perf_counter() - started,
        "process_peak_rss_bytes_to_date": peak_rss_bytes(),
    }


def score_purged(frame, outcomes, sources, choice, study_index):
    started = perf_counter()
    purged = {name: train.loc[~train.key.isin(frame.key)] for name, train in sources.items()}
    for train in purged.values():
        assert not train.key.isin(frame.key).any()
    training = prepare_training(purged)
    fold = Fold.train(training, choice)
    table, _ = pair_table(training)
    offset = 0.5 * fold.fit.s0 * lookup(table, frame.key)
    np.testing.assert_array_equal(offset, 0.0)
    query = Query.from_features(frame)
    prepared = PreparedFold.prepare(fold, query)
    logs = np.empty((len(CONDITIONS), len(BUDGETS), nested.OUTER_DRAWS, 5))
    for j in range(nested.OUTER_DRAWS):
        order = np.random.default_rng(np.random.SeedSequence([20261229, study_index, j])).permutation(len(frame))
        for pos, k in enumerate(BUDGETS):
            cal, score = order[:k], order[k:k + base.MAX_EVAL]
            draw = query.draw(cal, score, outcomes[cal])
            predictor = prepared.for_draw(draw)
            for condition, example in enumerate((draw, corrupt(draw, study_index, j), shared_shift(draw, study_index, j))):
                residual17, bma, selected = predictor.predict(example)
                disabled = 0.5 * (selected + bma)
                adjusted = 0.5 * sum(predictor.adjusted(example, offset))
                np.testing.assert_array_equal(adjusted, disabled)
                logs[condition, pos, j] = log_losses(
                    np.stack((residual17, bma, selected, disabled, adjusted)), outcomes[score], draw.mid,
                )
    return logs, {
        "excluded_rows_by_training_study": {s: len(sources[s]) - len(train) for s, train in purged.items()},
        "remaining_rows_by_training_study": {s: len(train) for s, train in purged.items()},
        "target_key_matches_after_purge": int(np.count_nonzero(offset)),
        "atlas_and_disabled_bitwise_equal_all_conditions": True,
        "wall_seconds": perf_counter() - started,
        "process_peak_rss_bytes_to_date": peak_rss_bytes(),
    }


def summarize(logs, methods, studies=STUDIES):
    return {c: {
        "pooled": dict(zip(methods, np.exp(logs[:, i].mean(axis=(0, 1, 2))).tolist())),
        "by_budget": {k: dict(zip(methods, np.exp(logs[:, i, j].mean(axis=(0, 1))).tolist()))
                      for j, k in enumerate(BUDGETS)},
        "by_study": {s: dict(zip(methods, np.exp(logs[j, i].mean(axis=(0, 1))).tolist()))
                     for j, s in enumerate(studies)},
    } for i, c in enumerate(CONDITIONS)}


def summarize_strata(logs):
    summaries = {}
    for i, condition in enumerate(CONDITIONS):
        summaries[condition] = {}
        for j, label in enumerate(("0", "1", "2", "3+")):
            by_study = {}
            study_cells = {}
            for s, study in enumerate(STUDIES):
                values = logs[s, i, ..., j, :]
                valid = np.isfinite(values).all(axis=-1)
                if valid.any():
                    study_cells[study] = int(valid.sum())
                    by_study[study] = np.mean(
                        [budget[eligible].mean(axis=0) for budget, eligible in zip(values, valid) if eligible.any()],
                        axis=0,
                    )
            summaries[condition][label] = {
                "eligible_draw_budget_cells_by_study": study_cells,
                "pooled": dict(zip(CORE, np.exp(np.mean(list(by_study.values()), axis=0)).tolist())) if by_study else {},
                "by_study": {s: dict(zip(CORE, np.exp(values).tolist())) for s, values in by_study.items()},
            }
    return summaries


def paired(logs, methods, studies=STUDIES):
    sampled = np.random.default_rng(314159).integers(0, len(studies), (4000, len(studies)))
    comparisons = {}
    for i, condition in enumerate(CONDITIONS):
        reference = "kernel" if condition == "clean" else "bma"
        values = logs[:, i]
        comparisons[condition] = {}
        for j, method in enumerate(methods):
            delta = values[..., j] - values[..., methods.index(reference)]
            study = delta.mean(axis=(1, 2))
            comparisons[condition][method] = {
                "reference": reference,
                "ratio": float(np.exp(study.mean())),
                "bootstrap_95": np.exp(np.quantile(study[sampled].mean(axis=1), [0.025, 0.975])).tolist(),
                "wins": int((study < 0).sum()),
                "study_ratios": dict(zip(studies, np.exp(study).tolist())),
                "budget_ratios": dict(zip(BUDGETS, np.exp(delta.mean(axis=(0, 2))).tolist())),
            }
    return comparisons


def protocol_gates(aggregate, comparisons):
    clean = comparisons["clean"]["atlas"]
    corrupted = comparisons["random_shift"]["atlas"]
    values = {
        "clean_mse_over_mid": (aggregate["clean"]["pooled"]["atlas"], "<=", 0.53993982),
        "clean_ratio_vs_kernel": (clean["ratio"], "<=", 0.95),
        "clean_bootstrap_upper": (clean["bootstrap_95"][1], "<", 1.0),
        "clean_study_wins": (clean["wins"], ">=", 4),
        "worst_clean_study_ratio": (max(clean["study_ratios"].values()), "<=", 1.05),
        "worst_clean_budget_ratio": (max(clean["budget_ratios"].values()), "<=", 1.01),
        "random_shift_ratio_vs_bma": (corrupted["ratio"], "<=", 1.01),
    }
    checks = {}
    for name, (value, op, limit) in values.items():
        checks[name] = {"value": value, "op": op, "limit": limit,
                        "passed": {"<=": value <= limit, "<": value < limit, ">=": value >= limit}[op]}
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks}


def evaluate(bench):
    started = perf_counter()
    reference_path = HERE.parent / "opal17_kernel" / "results.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    sources, hashes, nested_reference = mixture.load_inputs(bench)
    if hashes != reference["input_sha256"]:
        raise ValueError("Expected the six pinned kernel inputs and feature assets")
    for frame in sources.values():
        np.testing.assert_array_equal(frame.key, canonical_keys(frame.a, frame.b))
    # Recheck swapped source columns through the actual built-in feature builder.
    data = nested.DATA
    prior = base.PairPriors.load(data)
    depmap = base.DepMapFeatures.from_cache(data / base.CACHE_NAME)
    for frame in sources.values():
        sample = frame[["key", "a", "b", "sa", "sb"]].iloc[:32]
        swapped = base.builtin_features(sample.assign(a=sample.b, b=sample.a, sa=sample.sb, sb=sample.sa), prior, depmap)
        np.testing.assert_allclose(swapped[mixture.FEATURES], frame[mixture.FEATURES].iloc[:32], rtol=0, atol=1e-12)
    del prior, depmap
    load_seconds = perf_counter() - started
    logs, strata, purged, diagnostics, purge_checks = [], [], [], {}, {}
    draw_hash = hashlib.sha256()
    for i, name in enumerate(STUDIES):
        target = sources[name]
        frame, outcomes = target.drop(columns="y"), target.y.to_numpy()
        allowed = {s: sources[s] for s in STUDIES if s != name}
        choice = reference["fold_choices"][name]
        fit_started = perf_counter()
        training = prepare_training(allowed)
        fit_seconds = perf_counter() - fit_started
        row, stratified, checks = score_fold(
            frame, outcomes, training, choice, i, draw_hash, reference["per_study_log_loss"][name]["selected"],
        )
        checks["training_screen_preparation_seconds"] = fit_seconds
        checks["training_noise"] = {s: float(screen.noise) for s, screen in training.items()}
        logs.append(row)
        strata.append(stratified)
        diagnostics[name] = checks
        del training
        print(f"{name} primary replay and prediction audits passed", flush=True)
        control, purge = score_purged(frame, outcomes, allowed, choice, i)
        purged.append(control)
        purge_checks[name] = purge
        print(f"{name} pair-purged replay passed", flush=True)

    logs = np.asarray(logs)
    comparisons = paired(logs, METHODS)
    aggregate = summarize(logs, METHODS)
    mixture_reference = json.loads((mixture.HERE / "results.json").read_text(encoding="utf-8"))
    for s, name in enumerate(STUDIES):
        for method in ("residual17", "bma"):
            np.testing.assert_allclose(logs[s, 0, ..., METHODS.index(method)],
                                       mixture_reference["per_study_log_loss"][name][method], rtol=0, atol=1e-10)
    robust_reference = json.loads((RESEARCH / "robust_reference.json").read_text(encoding="utf-8"))
    for i, condition in enumerate(CONDITIONS[:2]):
        np.testing.assert_allclose(aggregate[condition]["pooled"]["bma"],
                                   robust_reference["pooled_mse_over_mid"][i], rtol=0, atol=1e-10)
    subset = tuple(s for s in STUDIES if s not in {"DEDE20", "HARLE25"})
    subset_logs = logs[[STUDIES.index(s) for s in subset]]
    purge_methods = ("residual17", "bma", "kernel", "equal_blend_disabled", "atlas")
    return {
        "scope": "previously used development studies only",
        "input_sha256": hashes, "frozen_weights_sha256": nested_reference["frozen_weights_sha256"],
        "lock_sha256": base.sha256(HERE / "LOCK.md"), "runner_sha256": base.sha256(Path(__file__)),
        "kernel_reference_sha256": base.sha256(reference_path), "draw_indices_sha256": draw_hash.hexdigest(),
        "conditions": CONDITIONS, "studies": STUDIES, "budgets": BUDGETS,
        "paired_draws_per_condition": len(STUDIES) * len(BUDGETS) * nested.OUTER_DRAWS,
        "methods": METHODS, "summary": aggregate, "paired": comparisons,
        "gates": protocol_gates(aggregate, comparisons),
        "per_study_draw_log_loss": dict(zip(STUDIES, logs.tolist())),
        "recurrence": summarize_strata(np.asarray(strata)),
        "without_dede20_and_harle25": {"summary": summarize(subset_logs, METHODS, subset),
                                       "paired": paired(subset_logs, METHODS, subset)},
        "pair_purge": {"methods": purge_methods, "summary": summarize(np.asarray(purged), purge_methods),
                       "paired": paired(np.asarray(purged), purge_methods), "checks": purge_checks,
                       "per_study_draw_log_loss": dict(zip(STUDIES, np.asarray(purged).tolist()))},
        "fold_checks_and_diagnostics": diagnostics,
        "resources": {"wall_seconds": perf_counter() - started, "load_and_feature_audit_seconds": load_seconds,
                      "peak_process_rss_bytes": peak_rss_bytes(), "threads": 1},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": base.sklearn_version, "torch": mixture.torch.__version__, "os": platform.platform(),
                     "psutil": psutil.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path,
                        default=base.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    mixture.torch.set_num_threads(1)
    mixture.torch.set_num_interop_threads(1)
    with base.threadpool_limits(limits=1):
        result = evaluate(args.bench)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
