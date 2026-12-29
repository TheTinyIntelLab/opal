# SPDX-License-Identifier: GPL-3.0-only
"""Replay the frozen round-two response model on six pinned development studies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

import numpy as np
import scipy
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.opal17_atlas import run as atlas

base, nested, mixture = atlas.base, atlas.nested, atlas.mixture
STUDIES, BUDGETS, CONDITIONS = atlas.STUDIES, atlas.BUDGETS, atlas.CONDITIONS
PENALTY = np.array([2., 12., 20., 28.])
SCALES = np.array([0.15, 0.3, 0.6, 1.2])
SCALE_MASS = np.array([0.5, 1., 0.5, 0.1])
PRIMARY = "two_curve"
CORE = (*atlas.CORE, PRIMARY)
CONTROLS = (
    "additive", "fixed_mid", "forced_product", "forced_attenuated_mid",
    "no_tree", "no_atlas", "no_offsets", "no_gene", "hard_selection",
    "prior_only", "gaussian", "half_floor", "double_floor", "quantile_floor", "tail_prior",
)
STRATA = ("0", "1", "2", "3+", "1+")
REFERENCES = {
    "../opal17_kernel/results.json": "44d23e622ec725e0be15ed08fcfa16d5db486853c55e2c702c04fd44326f8da8",
    "../opal17_atlas/results.json": "41fe17a9a91039c37eac94862dbbe65fd713aef0cb703612cd104f6ce029b706",
    "../opal17_research/PROTOCOL.md": "62a05503a9329d41145db1d9d69e1f624cb148a330498730869d8bf284a7c5ae",
}


def fit_components(x, target, *, gaussian=False):
    """Fit each scale/template pair, in scale-major order."""
    g = np.repeat(SCALES, len(target))
    target = np.tile(target, (len(SCALES), 1))
    weights = np.ones_like(target)
    for _ in range(1 if gaussian else 6):
        h = np.einsum("ij,ki,il->kjl", x, weights, x) + np.diag(PENALTY)
        coef = np.linalg.solve(h, ((target * weights) @ x)[..., None])[..., 0]
        error = target - coef @ x.T
        squared = (error / g[:, None]) ** 2
        if not gaussian:
            weights = 5 / (4 + squared)
    log_likelihood = (-0.5 * squared.sum(axis=1) if gaussian
                      else -2.5 * np.log1p(squared / 4).sum(axis=1))
    log_evidence = (log_likelihood - len(x) * np.log(g) - 0.5 * ((coef * coef) @ PENALTY) / g**2
                    - 0.5 * np.linalg.slogdet(h)[1])
    return coef, error * np.minimum(weights, 1), log_evidence


@dataclass(frozen=True)
class Response:
    query: atlas.Query
    tree: np.ndarray
    pair: np.ndarray
    offset: np.ndarray
    floor: float
    templates: np.ndarray

    @classmethod
    def prepare(cls, query, tree, pair):
        if not (np.isfinite(query.raw).all() and np.isfinite(query.z).all()
                and np.isfinite(tree).all() and np.isfinite(pair).all()):
            raise ValueError("Expected finite prepared feature and offset values")
        low, high = query.raw[:, :2].T
        floor = max(1.0, -low.min())
        templates = np.stack((low + high + low * high / floor, 0.75 * query.mid))
        return cls(query, tree, pair, tree + pair, floor, templates)

    def _fit(self, draw, templates, offset, *, gaussian=False):
        cal = draw.cal
        target = draw.residual - offset[cal] - (templates[:, cal] - self.query.mid[cal]) / draw.scale
        return fit_components(self.query.z[cal], target, gaussian=gaussian)

    def _predict(self, draw, templates, offset, fitted, *, weighting="evidence", use_gene=True, template_mass=None):
        coef, gene_residual, log_evidence = fitted
        log_mass = np.repeat(np.log(SCALE_MASS), len(templates))
        if template_mass is not None:
            log_mass += np.tile(template_mass, len(SCALES))
        logits = log_mass if weighting == "prior" else log_mass + log_evidence
        weights = softmax(logits)
        if weighting == "hard":
            weights = np.eye(len(logits))[np.argmax(logits)]
        mixture_mass = weights.reshape(-1, len(templates)).sum(axis=0)
        gene = nested.gene_effect(draw, weights @ gene_residual) if use_gene else 0.0
        score = draw.score
        prediction = mixture_mass @ templates[:, score] + draw.scale * (
            offset[score] + self.query.z[score] @ (weights @ coef) + gene
        )
        return prediction, mixture_mass[0]

    def predict(self, draw):
        if not len(draw.cal):
            return draw.mid, None
        return self._predict(draw, self.templates, self.offset, self._fit(draw, self.templates, self.offset))

    def controls(self, draw, alternate_templates, tail_log_mass, *, purge):
        zero = np.zeros_like(self.offset)
        if purge:
            return {"no_offsets": self._predict(
                draw, self.templates, zero, self._fit(draw, self.templates, zero),
            )[0]}
        fits = {
            "no_tree": (self.templates, self.pair),
            "no_atlas": (self.templates, self.tree),
            "no_offsets": (self.templates, zero),
            **{name: (templates, self.offset) for name, templates in alternate_templates.items()},
        }
        predictions = {name: self._predict(draw, templates, offset, self._fit(draw, templates, offset))[0]
                       for name, (templates, offset) in fits.items()}
        templates, offset = self.templates, self.offset
        fitted = self._fit(draw, templates, offset)
        for name, options in (
            ("no_gene", {"use_gene": False}), ("hard_selection", {"weighting": "hard"}),
            ("prior_only", {"weighting": "prior"}), ("tail_prior", {"template_mass": tail_log_mass}),
        ):
            predictions[name] = self._predict(draw, templates, offset, fitted, **options)[0]
        predictions["gaussian"] = self._predict(
            draw, templates, offset, self._fit(draw, templates, offset, gaussian=True),
        )[0]
        return predictions


def score_fold(frame, outcomes, sources, choice, i, draw_hash, expected, *, purge, priors, depmap):
    started, cpu_started = perf_counter(), process_time()
    removed = {}
    if purge:
        remaining = {name: source.loc[~source.key.isin(frame.key)].reset_index(drop=True)
                     for name, source in sources.items()}
        removed = {name: len(source) - len(remaining[name]) for name, source in sources.items()}
        assert all(not source.key.isin(frame.key).any() for source in remaining.values())
        sources = remaining

    fit_started = perf_counter()
    training = atlas.prepare_training(sources)
    fold = atlas.Fold.train(training, choice)
    fit_seconds = perf_counter() - fit_started
    prep_started = perf_counter()
    query = atlas.Query.from_features(frame)
    table, support = atlas.pair_table(training)
    support = atlas.lookup(support, frame.key)
    raw_pair = 0.5 * (atlas.lookup(table, frame.key) * fold.fit.s0)
    np.testing.assert_array_equal(raw_pair[support == 0], 0.0)
    if purge:
        np.testing.assert_array_equal(support, 0.0)
    tree = nested.design(query.z, query.raw, fold.fit.trees)[:, 4]
    response = Response.prepare(query, tree, raw_pair)
    prep_seconds = perf_counter() - prep_started
    prepared = atlas.PreparedFold.prepare(fold, query)
    np.testing.assert_array_equal(tree, prepared.design[:, 4])

    swap = frame[["a", "b", "sa", "sb"]].assign(a=frame.b, b=frame.a, sa=frame.sb, sb=frame.sa)
    swap["key"] = atlas.canonical_keys(swap.a, swap.b)
    np.testing.assert_array_equal(swap.key, frame.key)
    swap_query = atlas.Query.from_features(base.builtin_features(swap, priors, depmap))
    np.testing.assert_allclose(swap_query.raw, query.raw, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(swap_query.genes, query.genes[:, ::-1])
    swap_tree = nested.design(swap_query.z, swap_query.raw, fold.fit.trees)[:, 4]
    swapped = Response.prepare(swap_query, swap_tree, 0.5 * (atlas.lookup(table, swap.key) * fold.fit.s0))
    empty = query.draw(np.array([], dtype=int), np.arange(20), np.array([]))
    np.testing.assert_array_equal(response.predict(empty)[0], empty.mid)

    low, high = query.raw[:, :2].T
    floor = response.floor
    quantile_floor = max(1.0, -np.quantile(low, 0.001))
    tail = np.quantile(np.r_[low, high], 0.95)
    tail_mass = np.array([-max(tail, 0.0)**2 / (2 * (0.15 * floor)**2), 0.0])
    attenuated = response.templates[1]
    alternate_templates = {
        "additive": np.stack((low + high, attenuated)),
        "fixed_mid": query.mid[None, :],
        "forced_product": response.templates[:1],
        "forced_attenuated_mid": response.templates[1:],
        **{name: np.stack((low + high + low * high / multiplier, attenuated))
           for name, multiplier in (("half_floor", 0.5 * floor), ("double_floor", 2 * floor),
                                    ("quantile_floor", quantile_floor))},
    }
    methods = (*CORE, "no_offsets") if purge else (*CORE, *CONTROLS)
    shape = (len(CONDITIONS), len(BUDGETS), nested.OUTER_DRAWS)
    logs = np.empty((*shape, len(methods)))
    strata = np.full((*shape, len(STRATA), len(CORE)), np.nan)
    masses = np.empty(shape)
    candidate_ns, atlas_ns, matrix_ns = [], [], []
    max_swap_error = 0.0
    contamination_checks = 0
    for j in range(nested.OUTER_DRAWS):
        order = np.random.default_rng(np.random.SeedSequence([20261229, i, j])).permutation(len(frame))
        for b, k in enumerate(BUDGETS):
            cal, score = order[:k], order[k:k + base.MAX_EVAL]
            assert not np.intersect1d(cal, score).size
            for indices in (cal, score):
                draw_hash.update(np.asarray([len(indices)], dtype="<i8").tobytes())
                draw_hash.update(indices.astype("<i8", copy=False).tobytes())
            draw = query.draw(cal, score, outcomes[cal])
            t = perf_counter()
            predictor = prepared.for_draw(draw)
            matrix_ns.append((perf_counter() - t) * 1e9)
            truth = outcomes[score]
            counts = support[score]
            masks = (counts == 0, counts == 1, counts == 2, counts >= 3, counts > 0)
            for c, example in enumerate((draw, atlas.corrupt(draw, i, j), atlas.shared_shift(draw, i, j))):
                residual17, bma, kernel = predictor.predict(example)
                t = perf_counter()
                shifted = 0.5 * sum(predictor.adjusted(example, raw_pair))
                atlas_ns.append((perf_counter() - t) * 1e9)
                t = perf_counter()
                primary, masses[c, b, j] = response.predict(example)
                candidate_ns.append((perf_counter() - t) * 1e9)
                blend = 0.5 * (kernel + bma)
                if purge:
                    np.testing.assert_array_equal(blend, shifted)
                if c:
                    difference = example.residual - draw.residual
                    changed = difference[difference != 0]
                    assert len(changed) == (k + 9) // 10
                    np.testing.assert_allclose(np.abs(changed), 3.0 if c == 1 else 1.5, rtol=0, atol=1e-12)
                    if c == 2:
                        assert np.all(changed * changed[0] > 0)
                    assert example.cal is draw.cal and example.score is draw.score
                    contamination_checks += 1
                controls = response.controls(example, alternate_templates, tail_mass, purge=purge)
                predictions = np.stack((draw.mid, residual17, bma, kernel, blend, shifted, primary,
                                        *(controls[method] for method in methods[len(CORE):])))
                assert np.isfinite(predictions).all()
                logs[c, b, j] = atlas.log_losses(predictions, truth, draw.mid)
                for m, mask in enumerate(masks):
                    if mask.any() and np.any(truth[mask] != draw.mid[mask]):
                        strata[c, b, j, m] = atlas.log_losses(predictions[:len(CORE), mask], truth[mask], draw.mid[mask])
                if j == 0:
                    alternative = outcomes.copy()
                    alternative[score] = np.random.default_rng(9201 + k).permutation(truth)
                    audit = query.draw(cal, score, alternative[cal])
                    flip = swap_query.draw(cal, score, alternative[cal])
                    if c:
                        shift = (atlas.corrupt, atlas.shared_shift)[c - 1]
                        audit, flip = shift(audit, i, j), shift(flip, i, j)
                    np.testing.assert_array_equal(response.predict(audit)[0], primary)
                    reversed_prediction = swapped.predict(flip)[0]
                    np.testing.assert_allclose(reversed_prediction, primary, rtol=0, atol=1e-12)
                    max_swap_error = max(max_swap_error, float(np.max(np.abs(reversed_prediction - primary))))

    errors = {}
    for reference_name, reference_losses in expected.items():
        method = "equal_blend" if reference_name == "equal_blend_disabled" else reference_name
        actual = logs[..., methods.index(method)]
        np.testing.assert_allclose(actual, reference_losses, rtol=0, atol=1e-10)
        errors[method] = float(np.max(np.abs(actual - reference_losses)))
    assert np.isfinite(logs).all()

    def timing(samples):
        return dict(zip(("p50_ms", "p95_ms"), (np.percentile(samples, [50, 95]) / 1e6).tolist()))

    encoding = dict(separators=(",", ":"), allow_nan=False)
    atlas_bytes = len(json.dumps((table * (0.5 * fold.fit.s0)).to_dict(), **encoding).encode())
    tree_bytes = len(json.dumps({
        "tree": fold.fit.trees.to_dict(), "scales": SCALES.tolist(), "scale_mass": SCALE_MASS.tolist(),
        "penalty": PENALTY.tolist(), "min_floor": 1.0, "mid_amplitude": 0.75, "iterations": 6,
    }, **encoding).encode())
    baseline_bytes = fold.parameter_bytes()
    checks = {
        "matched_baseline_max_absolute_log_loss_errors": errors,
        "draw_count_per_condition": len(BUDGETS) * nested.OUTER_DRAWS,
        "orientation_and_label_permutation_checks": len(BUDGETS) * len(CONDITIONS),
        "max_orientation_prediction_error": max_swap_error,
        "matched_calibration_corruption_checks": contamination_checks,
        "zero_calibration_mid": True,
        "rows_by_support": dict(zip(STRATA, map(int, (
            (support == 0).sum(), (support == 1).sum(), (support == 2).sum(), (support >= 3).sum(),
            (support > 0).sum(),
        )))),
        "range": {"singles_min": float(low.min()), "singles_max": float(high.max()),
                  "singles_p95": float(tail), "effective_floor": float(floor),
                  "quantile_floor": float(quantile_floor), "target_scale": float(query.scale)},
        "mean_product_mass_by_condition_and_budget": {
            condition: dict(zip(BUDGETS, masses[c].mean(axis=-1).tolist())) for c, condition in enumerate(CONDITIONS)
        },
        "removed_training_rows_by_study": removed,
        "model_bytes": {"tree_and_response_parameters": tree_bytes, "atlas_increment": atlas_bytes,
                        "candidate_total": tree_bytes + atlas_bytes,
                        "comparator_atlas_total": baseline_bytes + atlas_bytes},
        "atlas_entries": len(table),
        "timing": {"matched_training_and_comparator_fit_seconds": fit_seconds,
                   "candidate_roster_and_lookup_seconds": prep_seconds,
                   "candidate_draw": timing(candidate_ns), "atlas_draw_without_kernel_matrix": timing(atlas_ns),
                   "atlas_kernel_matrix_once_per_draw": timing(matrix_ns),
                   "fold_wall_seconds": perf_counter() - started, "fold_cpu_seconds": process_time() - cpu_started},
    }
    return logs, strata, checks


def comparisons(logs, methods, studies):
    """Pool eligible draw cells in budget, study order, preserving paired support."""
    result = {}
    for c, condition in enumerate(CONDITIONS):
        values = logs[:, c]
        cells = np.isfinite(values).all(axis=-1)
        # Empty strata contribute no budget mean and no bootstrap cluster.
        counts = cells.sum(axis=2)
        budget = np.divide(
            np.where(cells[..., None], values, 0).sum(axis=2), counts[..., None],
            out=np.full((*counts.shape, len(methods)), np.nan), where=counts[..., None] > 0,
        )
        eligible = (counts > 0).any(axis=1)
        present = np.asarray(studies)[eligible]
        study = np.nanmean(budget[eligible], axis=1)
        result[condition] = summary = {
            "pooled": dict(zip(methods, np.exp(study.mean(axis=0)).tolist())) if len(present) else {},
            "by_study": {s: dict(zip(methods, np.exp(row).tolist())) for s, row in zip(present, study)},
            "by_budget": {k: dict(zip(methods, np.exp(np.nanmean(budget[:, b], axis=0)).tolist()))
                          for b, k in enumerate(BUDGETS) if counts[:, b].any()},
            "eligible_draw_budget_cells_by_study": dict(zip(studies, cells.sum(axis=(1, 2)).tolist())),
            "primary_paired": {},
        }
        if not len(present):
            continue
        sample = np.random.default_rng(314159).integers(0, len(present), (4000, len(present)))
        for reference in ("kernel", "atlas", "bma"):
            p, r = methods.index(PRIMARY), methods.index(reference)
            delta = study[:, p] - study[:, r]
            summary["primary_paired"][reference] = {
                "ratio": float(np.exp(delta.mean())),
                "bootstrap_95": np.exp(np.quantile(delta[sample].mean(axis=1), [0.025, 0.975])).tolist(),
                "wins": int((delta < 0).sum()),
                "study_ratios": dict(zip(present, np.exp(delta).tolist())),
                "budget_ratios": {
                    k: float(np.exp(np.nanmean(budget[:, b, p] - budget[:, b, r])))
                    for b, k in enumerate(BUDGETS) if counts[:, b].any()
                },
            }
    return result


def gates(summary, strata, subset, purge):
    clean = summary["clean"]["primary_paired"]
    atlas_clean = clean["atlas"]
    base_gates = atlas.protocol_gates(
        {"clean": {"pooled": {"atlas": summary["clean"]["pooled"][PRIMARY]}}},
        {"clean": {"atlas": clean["kernel"]},
         "random_shift": {"atlas": summary["random_shift"]["primary_paired"]["bma"]}},
    )
    additional = {
        "clean_vs_atlas": (atlas_clean["ratio"], 0.97),
        "novel_vs_atlas": (strata["0"]["clean"]["primary_paired"]["atlas"]["ratio"], 0.95),
        "low_overlap_four_vs_atlas": (subset["clean"]["primary_paired"]["atlas"]["ratio"], 0.97),
        "recurring_vs_atlas": (strata["1+"]["clean"]["primary_paired"]["atlas"]["ratio"], 1.01),
        "worst_clean_study_vs_atlas": (max(atlas_clean["study_ratios"].values()), 1.05),
        "worst_clean_budget_vs_atlas": (max(atlas_clean["budget_ratios"].values()), 1.01),
        "purged_clean_vs_purged_kernel": (purge["clean"]["primary_paired"]["kernel"]["ratio"], 0.97),
        **{f"{c}_vs_atlas": (summary[c]["primary_paired"]["atlas"]["ratio"], 1.0) for c in CONDITIONS[1:]},
    }
    checks = {name: {"value": actual, "op": "<=", "limit": limit, "passed": actual <= limit}
              for name, (actual, limit) in additional.items()}
    return {"base_protocol": base_gates,
            "round_two": {"passed": all(check["passed"] for check in checks.values()), "checks": checks}}


def evaluate(bench):
    started, cpu_started = perf_counter(), process_time()
    for relative, expected_hash in REFERENCES.items():
        if base.sha256(HERE / relative) != expected_hash:
            raise ValueError(f"Replay reference hash mismatch for {relative}")
    kernel_ref = json.loads((HERE / "../opal17_kernel/results.json").read_text(encoding="utf-8"))
    atlas_ref = json.loads((HERE / "../opal17_atlas/results.json").read_text(encoding="utf-8"))
    sources, hashes, nested_ref = mixture.load_inputs(bench)
    if hashes != kernel_ref["input_sha256"] or hashes != atlas_ref["input_sha256"]:
        raise ValueError("Expected the pinned source tables and feature assets")
    priors = base.PairPriors.load(nested.DATA)
    cache = nested.DATA / base.CACHE_NAME
    depmap = base.DepMapFeatures.from_cache(cache)
    load_seconds = perf_counter() - started

    clean_logs, clean_strata, purged_logs, checks, purge_checks = [], [], [], {}, {}
    original_hash, purged_hash = hashlib.sha256(), hashlib.sha256()
    for i, name in enumerate(STUDIES):
        target = sources[name]
        frame, outcomes = target.drop(columns="y"), target.y.to_numpy()
        training = {s: sources[s] for s in STUDIES if s != name}
        choice = kernel_ref["fold_choices"][name]
        atlas_saved = np.asarray(atlas_ref["per_study_draw_log_loss"][name])
        expected = {method: atlas_saved[..., atlas_ref["methods"].index(method)] for method in atlas.CORE}
        losses, strata, checks[name] = score_fold(
            frame, outcomes, training, choice, i, original_hash, expected, purge=False, priors=priors, depmap=depmap,
        )
        np.testing.assert_allclose(losses[0, ..., CORE.index("kernel")],
                                   kernel_ref["per_study_log_loss"][name]["selected"], atol=1e-10, rtol=0)
        clean_logs.append(losses)
        clean_strata.append(strata)
        print(f"{name} original draw replay and audits passed", flush=True)

        purge_ref = atlas_ref["pair_purge"]
        purge_saved = np.asarray(purge_ref["per_study_draw_log_loss"][name])
        expected = {method: purge_saved[..., j] for j, method in enumerate(purge_ref["methods"])}
        losses, _, purge_checks[name] = score_fold(
            frame, outcomes, training, choice, i, purged_hash, expected, purge=True, priors=priors, depmap=depmap,
        )
        purged_logs.append(losses)
        print(f"{name} purged draw replay and audits passed", flush=True)

    draw_digest = original_hash.hexdigest()
    assert draw_digest == purged_hash.hexdigest() == atlas_ref["draw_indices_sha256"]
    logs = np.asarray(clean_logs)
    summary = comparisons(logs, (*CORE, *CONTROLS), STUDIES)
    recurrence = {label: comparisons(np.asarray(clean_strata)[..., j, :], CORE, STUDIES)
                  for j, label in enumerate(STRATA)}
    subset_indices = [i for i, study in enumerate(STUDIES) if study not in {"DEDE20", "HARLE25"}]
    subset = comparisons(logs[subset_indices], (*CORE, *CONTROLS), tuple(STUDIES[i] for i in subset_indices))
    purge = comparisons(np.asarray(purged_logs), (*CORE, "no_offsets"), STUDIES)
    return {
        "scope": "Six previously used development studies only",
        "input_sha256": hashes, "frozen_weights_sha256": nested_ref["frozen_weights_sha256"],
        "reference_sha256": REFERENCES, "lock_sha256": base.sha256(HERE / "LOCK.md"),
        "runner_sha256": base.sha256(Path(__file__)), "draw_indices_sha256": draw_digest,
        "studies": STUDIES, "budgets": BUDGETS, "conditions": CONDITIONS,
        "matched_draws_per_condition_and_purge_status": len(STUDIES) * len(BUDGETS) * nested.OUTER_DRAWS,
        "summary": summary, "recurrence": recurrence, "without_dede20_and_harle25": subset,
        "pair_purge": {"summary": purge, "checks": purge_checks,
                       "zero_query_offset_and_bitwise_atlas_blend_equality": True},
        "fold_checks": checks, "gates": gates(summary, recurrence, subset, purge),
        "resources": {"wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu_started,
                      "input_load_seconds": load_seconds, "peak_process_rss_bytes": atlas.peak_rss_bytes(),
                      "feature_cache_bytes": cache.stat().st_size, "threads": 1},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": atlas.pd.__version__,
                     "scipy": scipy.__version__, "sklearn": base.sklearn_version, "torch": mixture.torch.__version__,
                     "os": platform.platform(), "psutil": atlas.psutil.__version__},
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
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
