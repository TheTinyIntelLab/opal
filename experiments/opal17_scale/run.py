# SPDX-License-Identifier: GPL-3.0-only
"""Replay the frozen scale candidate and its matched comparators on both panels."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import operator
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np

from experiments.opal17_scale import model as scale
from experiments.opal17_sixcurve import run as six

model = six.model
two = six.two
atlas, base, nested, mixture = two.atlas, two.base, two.nested, two.mixture
STUDIES, BUDGETS, CONDITIONS, STRATA = two.STUDIES, two.BUDGETS, two.CONDITIONS, two.STRATA
HERE = Path(__file__).resolve().parent
METHODS = (*six.METHODS, "scale")
REFERENCES = {
    **six.REFERENCES,
    "../opal17_sixcurve/results.json": "2edae547819f9d9857affe53b5ef32bf94e73f2185a43f0ca56a692928aae77a",
}
LOCK_HASH = "e5e85767a5f989be58655dae9b2ea6fbe23983912a4099e69aa7cf1ca2b5a1a2"
EXPLORATORY_HASH, DRAW_HASH, SHORTLIST = six.EXPLORATORY_HASH, six.DRAW_HASH, six.SHORTLIST
BIN_EDGES = [0, 0.15, 0.35, 0.60, 0.85]


def check_degenerate_rosters(query):
    nonnegative = query.raw.copy()
    nonnegative[:, 0] = np.abs(nonnegative[:, 0])
    for altered, roster, message in (
        (query, slice(0), "at least one pair"),
        (replace(query, raw=nonnegative), slice(None), "negative minimum low"),
        (replace(query, mid=np.full_like(query.mid, -0.1)), slice(None), "nonconstant MID"),
    ):
        with np.testing.assert_raises_regex(ValueError, message):
            scale.Response.prepare(altered, None, None, roster=roster)


def score_fold(frame, y, sources, choice, index, digest, expected, *, purge, priors, depmap):
    # This extends the six-curve fold loop so every model shares one fitted fold and draw.
    started, cpu = perf_counter(), process_time()
    removed = {}
    if purge:
        allowed = {name: data.loc[~data.key.isin(frame.key)].reset_index(drop=True)
                   for name, data in sources.items()}
        removed = {name: len(sources[name]) - len(data) for name, data in allowed.items()}
        assert all(not data.key.isin(frame.key).any() for data in allowed.values())
        sources = allowed
    training = atlas.prepare_training(sources)
    fold = atlas.Fold.train(training, choice)
    fit_seconds = perf_counter() - started

    prep = perf_counter()
    query = atlas.Query.from_features(frame)
    table, support = atlas.pair_table(training)
    counts = atlas.lookup(support, frame.key)
    pair = 0.5 * (atlas.lookup(table, frame.key) * fold.fit.s0)
    np.testing.assert_array_equal(pair[counts == 0], 0.0)
    if purge:
        np.testing.assert_array_equal(counts, 0)
    tree = nested.design(query.z, query.raw, fold.fit.trees)[:, 4]
    matched = two.Response.prepare(query, tree, pair)
    main = model.Response.prepare(matched)
    scale_start = perf_counter()
    candidate = scale.Response.prepare(query, fold.fit.trees, pair)
    scale_prep_seconds = perf_counter() - scale_start
    prep_seconds = perf_counter() - prep
    prepared = atlas.PreparedFold.prepare(fold, query)
    np.testing.assert_array_equal(prepared.design[:, 4], tree)

    swap = frame[["a", "b", "sa", "sb"]].assign(a=frame.b, b=frame.a, sa=frame.sb, sb=frame.sa)
    swap["key"] = atlas.canonical_keys(swap.a, swap.b)
    np.testing.assert_array_equal(swap.key, frame.key)
    reversed_query = atlas.Query.from_features(base.builtin_features(swap, priors, depmap))
    np.testing.assert_allclose(reversed_query.raw, query.raw, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(reversed_query.genes, query.genes[:, ::-1])
    reversed_tree = nested.design(reversed_query.z, reversed_query.raw, fold.fit.trees)[:, 4]
    reversed_model = model.Response.prepare(two.Response.prepare(reversed_query, reversed_tree, pair))
    reversed_scale = scale.Response.prepare(reversed_query, fold.fit.trees, pair)
    empty = query.draw(np.empty(0, dtype=int), np.arange(20), np.empty(0))
    np.testing.assert_array_equal(main.predict(empty), empty.mid)
    np.testing.assert_array_equal(candidate.predict(empty), empty.mid)
    if index == 0 and not purge:
        check_degenerate_rosters(query)

    unit_controls, precision = {}, {}
    for factor in (0.5, 2.0):
        transformed = frame[["a", "b", "sa", "sb", "key"]].assign(sa=frame.sa * factor, sb=frame.sb * factor)
        transformed_query = atlas.Query.from_features(base.builtin_features(transformed, priors, depmap))
        control = scale.Response.prepare(transformed_query, fold.fit.trees, pair)
        unit_controls[factor] = control
        unit_empty = control.query.draw(empty.cal, empty.score, np.empty(0))
        precision[factor] = {
            "floor": abs(control.floor / factor - candidate.floor),
            "scale": abs(control.query.scale / factor - candidate.query.scale),
            "design": float(np.max(np.abs(control.query.z - candidate.query.z))),
            "projected_tree": float(np.max(np.abs(control.tree - candidate.tree))),
            "templates": float(np.max(np.abs(control.templates - candidate.templates))),
            "zero_calibration_prediction": float(np.max(np.abs(control.predict(unit_empty) / factor - empty.mid))),
            "prediction": 0.0, "calibration_residual": 0.0, "log_loss": 0.0,
        }

    variants = [model.Response.prepare(matched, **options) for options in tuple(SHORTLIST.values())[1:]]
    low, high = query.raw[:, :2].T
    floor_diagnostics = {name: model.Response.prepare(matched, floor=value) for name, value in (
        ("quantile_floor", max(1.0, -np.quantile(low, 0.001))),
        ("half_floor", 0.5 * matched.floor), ("double_floor", 2 * matched.floor),
    )} if not purge else {}
    roster = dict(six.roster_sensitivities(matched, fold.fit.trees, index)) if not purge else {}
    scale_diagnostics = {}
    if not purge:
        for label, value in (("quantile_floor", -np.quantile(low, .001)),
                             ("half_floor", .5 * candidate.floor), ("double_floor", 2 * candidate.floor)):
            scale_diagnostics[label] = scale.Response.prepare(query, fold.fit.trees, pair, template_floor=value)
        for label, mask in (("drop_minimum_from_roster_moments", low > low.min()),
                            ("half_roster_moments", np.random.default_rng(123 + index).random(len(low)) < .5)):
            scale_diagnostics[label] = scale.Response.prepare(query, fold.fit.trees, pair, roster=mask)
    shape = (len(CONDITIONS), len(BUDGETS), nested.OUTER_DRAWS)
    logs = np.empty((*shape, len(METHODS)))
    strata = np.full((*shape, len(STRATA), len(METHODS)), np.nan)
    shortlist = np.full((*shape, 3, len(SHORTLIST) + 1), np.nan)
    sensitivity = {name: np.empty((*shape[1:], 2)) for name in (*floor_diagnostics, *roster)}
    scale_sensitivity = {name: np.empty((*shape[1:], 2)) for name in scale_diagnostics}
    latency = {name: np.empty(shape) for name in ("scale", "six_curve", "two_curve", "atlas", "comparator_matrix")}
    residual_bins = np.zeros((5, len(BIN_EDGES) + 1))
    max_swap_error = 0.0
    max_scale_swap_error = 0.0
    gene_lookup_checks = 0
    corrupt_checks = 0
    for j in range(nested.OUTER_DRAWS):
        order = np.random.default_rng(np.random.SeedSequence([20261229, index, j])).permutation(len(frame))
        for b, k in enumerate(BUDGETS):
            cal, score = order[:k], order[k:k + base.MAX_EVAL]
            assert not np.intersect1d(cal, score).size
            for rows in (cal, score):
                digest.update(np.asarray([len(rows)], dtype="<i8").tobytes())
                digest.update(rows.astype("<i8", copy=False).tobytes())
            draw = query.draw(cal, score, y[cal])
            scale_draw = candidate.query.draw(cal, score, y[cal])
            observed = {factor: control.query.draw(cal, score, y[cal] * factor)
                        for factor, control in unit_controls.items()}
            bin_ids = np.digitize(-low[score] / candidate.floor, BIN_EDGES)
            observed_genes = np.unique(query.genes[cal])
            np.testing.assert_array_equal(draw.gene_score == len(observed_genes),
                                          ~np.isin(query.genes[score], observed_genes))
            gene_lookup_checks += 1
            t = perf_counter()
            predictor = prepared.for_draw(draw)
            latency["comparator_matrix"][:, b, j] = (perf_counter() - t) * 1e3
            truth = y[score]
            n = counts[score]
            masks = (n == 0, n == 1, n == 2, n >= 3, n > 0)
            for c, example in enumerate((draw, atlas.corrupt(draw, index, j), atlas.shared_shift(draw, index, j))):
                baseline, bma, kernel = predictor.predict(example)
                blend = (kernel + bma) * 0.5
                t = perf_counter()
                atlas_pred = 0.5 * sum(predictor.adjusted(example, pair))
                latency["atlas"][c, b, j] = (perf_counter() - t) * 1e3
                if purge:
                    np.testing.assert_array_equal(atlas_pred, blend)
                t = perf_counter()
                pred_two = matched.predict(example)[0]
                latency["two_curve"][c, b, j] = (perf_counter() - t) * 1e3
                t = perf_counter()
                pred_six = main.predict(example)
                latency["six_curve"][c, b, j] = (perf_counter() - t) * 1e3
                scaled_example = scale_draw
                if c:
                    shift = (atlas.corrupt, atlas.shared_shift)[c - 1]
                    scaled_example = shift(scale_draw, index, j)
                t = perf_counter()
                pred_scale = candidate.predict(scaled_example)
                latency["scale"][c, b, j] = (perf_counter() - t) * 1e3
                predictions = np.stack((draw.mid, baseline, bma, kernel, blend, atlas_pred, pred_two, pred_six, pred_scale))
                variants_pred = np.stack((pred_two, pred_six, *(candidate.predict(example) for candidate in variants)))
                assert np.isfinite(predictions).all() and np.isfinite(variants_pred).all()
                logs[c, b, j] = atlas.log_losses(predictions, truth, draw.mid)
                for factor, control in unit_controls.items():
                    unit_draw = observed[factor]
                    if c:
                        unit_draw = shift(unit_draw, index, j)
                    unit_pred = control.predict(unit_draw)
                    assert np.isfinite(unit_pred).all()
                    errors = {
                        "prediction": np.max(np.abs(unit_pred / factor - pred_scale)),
                        "calibration_residual": np.max(np.abs(unit_draw.residual - scaled_example.residual)),
                        "log_loss": abs(atlas.log_losses(unit_pred[None], truth * factor, unit_draw.mid)[0]
                                        - logs[c, b, j, -1]),
                    }
                    for name, error in errors.items():
                        precision[factor][name] = max(precision[factor][name], float(error))
                if c == 0:
                    e_six = (truth - pred_six) / scale_draw.scale
                    e_scale = (truth - pred_scale) / scale_draw.scale
                    residual_bins[0] += np.bincount(bin_ids, minlength=residual_bins.shape[1])
                    for row, weights in enumerate((e_six, e_six**2, e_scale, e_scale**2), 1):
                        residual_bins[row] += np.bincount(bin_ids, weights=weights, minlength=residual_bins.shape[1])
                shortlist[c, b, j, 0] = atlas.log_losses(variants_pred, truth, draw.mid)
                for m, mask in enumerate(masks):
                    if mask.any() and np.any(truth[mask] != draw.mid[mask]):
                        strata[c, b, j, m] = atlas.log_losses(predictions[:, mask], truth[mask], draw.mid[mask])
                        if m in (0, 4):
                            shortlist[c, b, j, 1 if m == 0 else 2] = atlas.log_losses(
                                variants_pred[:, mask], truth[mask], draw.mid[mask],
                            )
                if c:
                    delta = example.residual - draw.residual
                    changed = delta[delta != 0]
                    assert len(changed) == (k + 9) // 10
                    np.testing.assert_allclose(np.abs(changed), 3.0 if c == 1 else 1.5, rtol=0, atol=1e-12)
                    if c == 2:
                        assert np.all(changed * changed[0] > 0)
                    for field in ("cal", "score", "mid", "gene_cal", "gene_score", "gene_counts"):
                        assert getattr(example, field) is getattr(draw, field)
                    corrupt_checks += 1
                if j == 0:
                    alternate = y.copy()
                    alternate[score] = np.random.default_rng(9201 + k).permutation(truth)
                    audit = query.draw(cal, score, alternate[cal])
                    flipped = reversed_query.draw(cal, score, alternate[cal])
                    if c:
                        shift = (atlas.corrupt, atlas.shared_shift)[c - 1]
                        audit, flipped = shift(audit, index, j), shift(flipped, index, j)
                    np.testing.assert_array_equal(main.predict(audit), pred_six)
                    actual = reversed_model.predict(flipped)
                    np.testing.assert_allclose(actual, pred_six, atol=1e-12, rtol=0)
                    max_swap_error = max(max_swap_error, float(np.max(np.abs(actual - pred_six))))
                    scale_audit = candidate.query.draw(cal, score, alternate[cal])
                    scale_flipped = reversed_scale.query.draw(cal, score, alternate[cal])
                    if c:
                        scale_audit, scale_flipped = shift(scale_audit, index, j), shift(scale_flipped, index, j)
                    np.testing.assert_array_equal(candidate.predict(scale_audit), pred_scale)
                    actual_scale = reversed_scale.predict(scale_flipped)
                    np.testing.assert_allclose(actual_scale, pred_scale, atol=1e-12, rtol=0)
                    max_scale_swap_error = max(max_scale_swap_error, float(np.max(np.abs(actual_scale - pred_scale))))
            if floor_diagnostics:
                pred_two = matched.predict(draw)[0]
            for name, control in floor_diagnostics.items():
                sensitivity[name][b, j] = atlas.log_losses(np.stack((pred_two, control.predict(draw))), truth, draw.mid)
            for name, (factor, baseline, control) in roster.items():
                altered = baseline.query.draw(cal, score, y[cal] * factor)
                values = np.stack((baseline.predict(altered)[0], control.predict(altered)))
                sensitivity[name][b, j] = atlas.log_losses(values, truth * factor, altered.mid)
            for name, control in scale_diagnostics.items():
                altered = control.query.draw(cal, score, y[cal])
                value = control.predict(altered)
                assert np.isfinite(value).all()
                scale_sensitivity[name][b, j] = [logs[0, b, j, METHODS.index("six_curve")],
                                                atlas.log_losses(value[None], truth, altered.mid)[0]]

    errors = {}
    for name, saved in expected.items():
        actual = logs[0, ..., METHODS.index("kernel")] if name == "kernel_clean" else logs[..., METHODS.index(name)]
        np.testing.assert_allclose(actual, saved, atol=1e-10, rtol=0)
        errors[name] = float(np.max(np.abs(actual - saved)))
    assert np.isfinite(logs).all()
    for values in (*sensitivity.values(), *scale_sensitivity.values()):
        assert np.isfinite(values).all()

    pair_bytes = len(json.dumps((table * (0.5 * fold.fit.s0)).to_dict(), separators=(",", ":")).encode())
    parameters = {"trees": fold.fit.trees.to_dict(), "scales": model.SCALES, "masses": model.SCALE_MASSES,
                  "penalties": model.PENALTIES, "iterations": model.ITERATIONS, "tree_weight": model.TREE_WEIGHT,
                  "pair_scale": model.PAIR_SCALE, "template_coefficients": [1, .75, .875, .625, .5, .75], "min_floor": 1}
    model_bytes = len(json.dumps(parameters, separators=(",", ":")).encode())
    scale_parameters = dict(parameters, penalties=scale.PENALTIES.tolist(), min_floor=0,
                            reference_floor=scale.REFERENCE_FLOOR, location_weight=scale.LOCATION_WEIGHT)
    scale_bytes = len(json.dumps(scale_parameters, separators=(",", ":")).encode())
    counts_by_bin = residual_bins[0]
    residual_summary = {}
    for name, bias, sse in (("six_curve", *residual_bins[1:3]), ("scale", *residual_bins[3:5])):
        residual_summary[name] = {
            "mean_normalized_truth_minus_prediction": [float(r / n) if n else None
                                                       for r, n in zip(bias, counts_by_bin)],
            "normalized_sse_fraction": (sse / sse.sum()).tolist(),
        }
    checks = {
        "matched_draw_max_absolute_log_loss_error": errors,
        "draw_budget_cells_per_condition": len(BUDGETS) * nested.OUTER_DRAWS,
        "orientation_and_score_label_checks_each": len(BUDGETS) * len(CONDITIONS),
        "max_orientation_prediction_error": max_swap_error,
        "max_scale_orientation_prediction_error": max_scale_swap_error,
        "unit_transform": {"max_errors_by_factor": precision, "draws_per_condition_per_factor": shape[1] * shape[2]},
        "clean_residual_bins": {"scored_row_occurrences": counts_by_bin.astype(int).tolist(), **residual_summary},
        "corruption_checks": corrupt_checks, "gene_lookup_checks": gene_lookup_checks,
        "zero_calibration_mid": True, "missing_pair_offset_zero": True,
        "rows_by_support": dict(zip(STRATA, map(int, ((counts == 0).sum(), (counts == 1).sum(),
                                                      (counts == 2).sum(), (counts >= 3).sum(), (counts > 0).sum())))),
        "removed_training_rows_by_study": removed,
        "units": {"min_low": float(low.min()), "max_high": float(high.max()),
                  "six_curve_floor": float(matched.floor), "six_curve_target_scale": float(query.scale),
                  "scale_floor": candidate.floor, "scale_target_scale": candidate.query.scale,
                  "canonical_factor": scale.REFERENCE_FLOOR / candidate.floor,
                  "quantile_floor": float(-np.quantile(low, .001)),
                  "moments_controls": {label: {"floor": scale_diagnostics[label].floor,
                                               "scale": scale_diagnostics[label].query.scale}
                                       for label in roster if label in scale_diagnostics}},
        "atlas_entries": len(table),
        "model_bytes": {"tree_and_six_curve": model_bytes, "atlas_increment": pair_bytes,
                        "six_curve_total": model_bytes + pair_bytes, "tree_and_scale": scale_bytes,
                        "scale_total": scale_bytes + pair_bytes,
                        "comparator_atlas_total": fold.parameter_bytes() + pair_bytes},
        "timing": {"fit_seconds": fit_seconds, "roster_prep_seconds": prep_seconds,
                   "scale_roster_prep_seconds": scale_prep_seconds,
                   "wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu,
                   "milliseconds_p50_p95": {name: np.percentile(values, [50, 95]).tolist()
                                            for name, values in latency.items()}},
    }
    return logs, strata, shortlist, sensitivity, scale_sensitivity, checks


def summarize(logs, methods, studies=STUDIES, conditions=CONDITIONS, references=(), primary="scale"):
    results = {}
    for c, condition in enumerate(conditions):
        values = logs[:, c]
        eligible = np.isfinite(values).all(axis=-1)
        count = eligible.sum(axis=2)
        budget = np.divide(np.where(eligible[..., None], values, 0).sum(axis=2), count[..., None],
                           out=np.full((*count.shape, len(methods)), np.nan), where=count[..., None] > 0)
        present = (count > 0).any(axis=1)
        data = budget[present]
        study = np.nanmean(data, axis=1)
        names = np.asarray(studies)[present]
        budgets = {k: b for b, k in enumerate(BUDGETS) if count[:, b].any()}
        results[condition] = result = {
            "pooled": dict(zip(methods, np.exp(study.mean(axis=0)).tolist())) if len(names) else {},
            "by_study": {name: dict(zip(methods, np.exp(row).tolist())) for name, row in zip(names, study)},
            "by_budget": {k: dict(zip(methods, np.exp(np.nanmean(data[:, b], axis=0)).tolist()))
                          for k, b in budgets.items()},
            "eligible_draw_budget_cells_by_study": dict(zip(studies, eligible.sum(axis=(1, 2)).tolist())),
            "primary_paired": {},
        }
        if not len(names):
            continue
        sample = np.random.default_rng(314159).integers(0, len(names), (4000, len(names)))
        p = methods.index(primary)
        for reference in references:
            r = methods.index(reference)
            delta = study[:, p] - study[:, r]
            study_ratios = dict(zip(names, np.exp(delta).tolist()))
            worst = max(study_ratios, key=study_ratios.get)
            result["primary_paired"][reference] = {
                "ratio": float(np.exp(delta.mean())),
                "bootstrap_95": np.exp(np.quantile(delta[sample].mean(axis=1), [0.025, 0.975])).tolist(),
                "wins": int((delta < 0).sum()), "study_ratios": study_ratios,
                "worst_study": {"study": worst, "ratio": study_ratios[worst]},
                "budget_ratios": {k: float(np.exp(np.nanmean(data[:, b, p] - data[:, b, r])))
                                  for k, b in budgets.items()},
            }
    return results


def check_archive(actual, saved, path):
    if isinstance(saved, dict):
        actual = {str(key): value for key, value in actual.items()}
        assert actual.keys() == saved.keys(), path
        return max((check_archive(actual[key], value, f"{path}/{key}") for key, value in saved.items()), default=0.0)
    if isinstance(saved, (float, list)):
        np.testing.assert_allclose(actual, saved, atol=1e-10, rtol=0, err_msg=path)
        return float(np.max(np.abs(np.asarray(actual) - saved)))
    assert actual == saved, path
    return 0.0


def gates(summary, strata, subset, purged, checks):
    # The inherited gate consumes its original primary name only for the absolute threshold.
    compatible = {name: {**row, "pooled": {"six_curve": row["pooled"]["scale"]}} for name, row in summary.items()}
    inherited = six.gates(compatible, strata, subset, purged)
    specs = {}
    for panel, data, audit in (("standard", summary, checks[False]), ("purged", purged, checks[True])):
        clean = data["clean"]
        paired = clean["primary_paired"]["six_curve"]
        max_candidate = max(row["scale"] for row in clean["by_study"].values())
        max_reference = max(row["six_curve"] for row in clean["by_study"].values())
        specs.update({
            f"{panel}_clean": (paired["ratio"], "<=", .995),
            f"{panel}_bootstrap_upper": (paired["bootstrap_95"][1], "<", 1.0),
            f"{panel}_strict_study_wins": (paired["wins"], ">=", 4),
            f"{panel}_worst_study": (paired["worst_study"]["ratio"], "<=", 1.005),
            f"{panel}_max_absolute_study_mse_mid": (max_candidate, "<=", max_reference),
            **{f"{panel}_budget_{budget}": (ratio, "<=", 1.0)
               for budget, ratio in paired["budget_ratios"].items()},
            **{f"{panel}_{condition}": (data[condition]["primary_paired"]["six_curve"]["ratio"], "<=", 1.0)
               for condition in CONDITIONS[1:]},
            f"{panel}_unit_prediction_error": (
                max(values[key] for fold in audit.values()
                    for values in fold["unit_transform"]["max_errors_by_factor"].values()
                    for key in ("prediction", "zero_calibration_prediction")), "<=", 1e-10),
        })
    specs.update({
        "purged_supported_pairs": (sum(fold["rows_by_support"]["1+"] for fold in checks[True].values()), "<=", 0),
        "standard_novel": (strata["0"]["clean"]["primary_paired"]["six_curve"]["ratio"], "<=", 1.0),
        "standard_recurring": (strata["1+"]["clean"]["primary_paired"]["six_curve"]["ratio"], "<=", 1.0),
        "standard_low_overlap": (subset["clean"]["primary_paired"]["six_curve"]["ratio"], "<=", 1.0),
    })
    ops = {"<=": operator.le, "<": operator.lt, ">=": operator.ge}
    added = {name: {"value": value, "op": op, "limit": limit, "passed": ops[op](value, limit)}
             for name, (value, op, limit) in specs.items()}
    passed = all(item["passed"] for item in added.values())
    return {
        **inherited, "matched_six_curve_and_scale_audits": {"passed": passed, "checks": added},
        "passed": passed and inherited["passed"],
    }


def evaluate(bench, exploratory):
    started, cpu = perf_counter(), process_time()
    if base.sha256(HERE / "LOCK.md") != LOCK_HASH:
        raise ValueError("Scale replay lock hash mismatch")
    for relative, expected in REFERENCES.items():
        if base.sha256(HERE / relative) != expected:
            raise ValueError(f"Replay reference hash mismatch for {relative}")
    kernel = json.loads((HERE / "../opal17_kernel/results.json").read_text(encoding="utf-8"))
    prior = json.loads((HERE / "../opal17_atlas/results.json").read_text(encoding="utf-8"))
    matched = json.loads((HERE / "../opal17_twocurve/results.json").read_text(encoding="utf-8"))
    archived = json.loads((HERE / "../opal17_sixcurve/results.json").read_text(encoding="utf-8"))
    for name, expected in archived["source_sha256"].items():
        if base.sha256(six.HERE / name) != expected:
            raise ValueError(f"Pinned six-curve source hash mismatch for {name}")
    if exploratory is not None:
        if base.sha256(exploratory) != EXPLORATORY_HASH:
            raise ValueError("Exploratory shortlist hash mismatch")
        exploratory = np.load(exploratory, allow_pickle=False)
        if exploratory.shape != (12, 3, 4, 32, 3, 8):
            raise ValueError("Exploratory shortlist has the wrong shape")
    sources, hashes, nested_ref = mixture.load_inputs(bench)
    for record in (kernel, prior, matched, archived, nested_ref):
        if record["input_sha256"] != hashes or tuple(record["studies"]) != STUDIES or tuple(record["budgets"]) != BUDGETS:
            raise ValueError("Expected pinned study tables, feature assets and budget order")
        if record["frozen_weights_sha256"] != nested_ref["frozen_weights_sha256"]:
            raise ValueError("Expected frozen release weights hash")
    assert tuple(prior["conditions"]) == tuple(matched["conditions"]) == tuple(archived["conditions"]) == CONDITIONS
    priors = base.PairPriors.load(nested.DATA)
    cache = nested.DATA / base.CACHE_NAME
    depmap = base.DepMapFeatures.from_cache(cache)
    load_seconds = perf_counter() - started

    logs, strata, shortlist, checks = {}, {}, {}, {}
    sensitivity, scale_sensitivity = {}, {}
    shortlist_errors = {}
    for purge in (False, True):
        digest = hashlib.sha256()
        logs[purge], strata[purge], shortlist[purge], checks[purge] = [], [], [], {}
        reference = prior["pair_purge"] if purge else prior
        for i, name in enumerate(STUDIES):
            target = sources[name]
            frame, y = target.drop(columns="y"), target.y.to_numpy()
            training = {study: source for study, source in sources.items() if study != name}
            saved = np.asarray(reference["per_study_draw_log_loss"][name])
            reference_methods = reference["methods"] if purge else atlas.CORE
            expected = {method: saved[..., reference["methods"].index(label)] for label in reference_methods
                        for method in ("equal_blend" if label == "equal_blend_disabled" else label,)}
            if not purge:
                expected["kernel_clean"] = kernel["per_study_log_loss"][name]["selected"]
            out, split, short, sens, scale_sens, checks[purge][name] = score_fold(
                frame, y, training, kernel["fold_choices"][name], i, digest, expected,
                purge=purge, priors=priors, depmap=depmap,
            )
            logs[purge].append(out)
            strata[purge].append(split)
            shortlist[purge].append(short)
            if not purge:
                for label, losses in sens.items():
                    sensitivity.setdefault(label, []).append(losses)
                for label, losses in scale_sens.items():
                    scale_sensitivity.setdefault(label, []).append(losses)
            old_checks = matched["pair_purge"]["checks"] if purge else matched["fold_checks"]
            assert checks[purge][name]["rows_by_support"] == old_checks[name]["rows_by_support"]
            if exploratory is not None:
                ref = exploratory[i + len(STUDIES) * purge]
                np.testing.assert_array_equal(np.isfinite(short), np.isfinite(ref))
                np.testing.assert_allclose(short, ref, atol=1e-10, rtol=0)
                shortlist_errors[f"{'purged' if purge else 'original'}/{name}"] = float(np.nanmax(np.abs(short - ref)))
            panel = "purged" if purge else "original"
            print(f"{name} {panel} draw replay and audits passed", flush=True)
        assert (digest.hexdigest() == DRAW_HASH == prior["draw_indices_sha256"]
                == matched["draw_indices_sha256"] == archived["draw_indices_sha256"])

    archived_refs = ("two_curve", "kernel", "atlas", "bma")
    refs = ("six_curve", *archived_refs)
    panels = {purge: np.asarray(value) for purge, value in logs.items()}
    support = {purge: np.asarray(value) for purge, value in strata.items()}
    summary = summarize(panels[False], METHODS, references=refs)
    purged = summarize(panels[True], METHODS, references=refs)
    recurrence = {purge: {label: summarize(values[..., j, :], METHODS, references=refs)
                          for j, label in enumerate(STRATA)} for purge, values in support.items()}
    low_names = tuple(name for name in STUDIES if name not in {"DEDE20", "HARLE25"})
    low_panel = panels[False][[STUDIES.index(name) for name in low_names]]
    low = summarize(low_panel, METHODS, studies=low_names, references=refs)
    two_errors = {"standard": six.check_two(summary, matched["summary"]),
                  "purged": six.check_two(purged, matched["pair_purge"]["summary"]),
                  "low_overlap": six.check_two(low, matched["without_dede20_and_harle25"]),
                  **{f"support_{label}": six.check_two(result, matched["recurrence"][label])
                     for label, result in recurrence[False].items()}}
    archival_panels = {
        "standard": (panels[False], STUDIES, archived["summary"]),
        "purged": (panels[True], STUDIES, archived["pair_purge"]["summary"]),
        "low_overlap": (low_panel, low_names, archived["without_dede20_and_harle25"]),
        **{f"support_{label}": (support[False][..., j, :], STUDIES, archived["recurrence"][label])
           for j, label in enumerate(STRATA)},
    }
    archive_errors = {
        label: check_archive(six.summarize(values[..., :-1], six.METHODS, studies=studies,
                                           references=archived_refs), record, label)
        for label, (values, studies, record) in archival_panels.items()
    }
    names = ("two_curve", *SHORTLIST)
    short_summary = {panel: {label: summarize(np.asarray(shortlist[purge])[..., j, :], names,
                                               references=("two_curve",), primary="six_curve")
                             for j, label in enumerate(("all", "novel", "recurring"))}
                     for panel, purge in (("original", False), ("purged", True))}
    sensitivity_summary = {name: summarize(np.asarray(values)[:, None], ("two_curve", "six_curve"),
                                           conditions=("clean",), references=("two_curve",),
                                           primary="six_curve")["clean"]
                           for name, values in sensitivity.items()}
    scale_sensitivity_summary = {name: summarize(np.asarray(values)[:, None], ("six_curve", "scale"),
                                                 conditions=("clean",), references=("six_curve",))["clean"]
                                 for name, values in scale_sensitivity.items()}
    return {
        "scope": "Six public retrospective development studies only",
        "studies": STUDIES, "budgets": BUDGETS, "conditions": CONDITIONS, "draw_indices_sha256": DRAW_HASH,
        "matched_draws_per_condition_and_panel": len(STUDIES) * len(BUDGETS) * nested.OUTER_DRAWS,
        "input_sha256": hashes, "frozen_weights_sha256": nested_ref["frozen_weights_sha256"],
        "reference_sha256": REFERENCES, "source_sha256": {name: base.sha256(HERE / name)
                                                         for name in ("LOCK.md", "model.py", "run.py")},
        "summary": summary, "without_dede20_and_harle25": low, "recurrence": recurrence[False],
        "pair_purge": {"summary": purged, "checks": checks[True], "recurrence": recurrence[True],
                       "zero_support_and_bitwise_atlas_blend_equality": True},
        "clean_residual_bin_edges": BIN_EDGES, "degenerate_rosters_rejected": ["empty", "nonpositive_floor", "constant_mid"],
        "fold_checks": checks[False], "matched_two_curve_aggregate_max_absolute_error": two_errors,
        "archived_six_curve_aggregate_max_absolute_error": archive_errors,
        "exploratory_shortlist_audit": {"verified": exploratory is not None, "expected_sha256": EXPLORATORY_HASH,
                                        "maximum_absolute_log_loss_error_by_fold": shortlist_errors},
        "shortlist_diagnostics": short_summary, "inherited_six_curve_clean_sensitivity": sensitivity_summary,
        "scale_clean_sensitivity": scale_sensitivity_summary,
        "gates": gates(summary, recurrence[False], low, purged, checks),
        "resources": {"wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu,
                      "load_seconds": load_seconds, "peak_process_rss_bytes": atlas.peak_rss_bytes(),
                      "feature_cache_bytes": cache.stat().st_size, "threads": 1},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": atlas.pd.__version__,
                     "scipy": two.scipy.__version__, "sklearn": base.sklearn_version, "torch": mixture.torch.__version__,
                     "os": platform.platform(), "psutil": atlas.psutil.__version__},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path,
                        default=base.ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument("--exploratory-shortlist", type=Path, help="Optional pinned local audit array")
    args = parser.parse_args()
    mixture.torch.set_num_threads(1)
    mixture.torch.set_num_interop_threads(1)
    with base.threadpool_limits(limits=1):
        result = evaluate(args.bench, args.exploratory_shortlist)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
