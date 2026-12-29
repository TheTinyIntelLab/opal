# SPDX-License-Identifier: GPL-3.0-only
"""Replay the frozen six-curve candidate and export only aggregate development metrics."""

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

from experiments.opal17_sixcurve import model

two = model.two
atlas, base, nested, mixture = two.atlas, two.base, two.nested, two.mixture
STUDIES, BUDGETS, CONDITIONS, STRATA = two.STUDIES, two.BUDGETS, two.CONDITIONS, two.STRATA
HERE = Path(__file__).resolve().parent
METHODS = (*two.CORE, "six_curve")
REFERENCES = {
    **two.REFERENCES,
    "../opal17_nested/results.json": "91be102f5034f5b45608765bba2a0c1dc65c58f4764553d77e97218cfc979882",
    "../opal17_twocurve/results.json": "b0998ab1d97ca794580ce3a8eb9688b30500d97eda3ff06a288cf42e775fc926",
    "../opal17_twocurve/LOCK.md": "d737fb0b6b1607095104baf45d5fb39ab33a3d8f03ff01080c45fdbb643b349e",
    "../opal17_twocurve/run.py": "deea40a865cefeec25585ae3ee1220d994df799e36fd7a4d5b6dcf63077d5d8c",
}
EXPLORATORY_HASH = "1bceb10b062f772336e6527c9c7a1c83e83c7e52703093d04151587ac1e04ebc"
DRAW_HASH = "f40ef8a1a05f03b08f040820948adfeff665a90e32169f4c6acd54a912d6b0f3"
SHORTLIST = {
    "six_curve": {},
    "sqrt_tree": {"tree": 0.875, "tree_power": 0.5},
    "full_tree": {"tree_power": 1.0},
    "sparse_scales": {"dense": False},
    "no_gene": {"use_gene": False},
    "extra_pair_coef": {"extra_pair": True},
    "higher_sqrt_tree": {"tree": 1.0, "tree_power": 0.5},
}


def roster_sensitivities(matched, trees, index):
    query = matched.query
    low = query.raw[:, 0]
    rng = np.random.default_rng(123 + index)
    for name, factor, roster in (
        ("half_units", 0.5, np.ones(len(low), dtype=bool)),
        ("double_units", 2.0, np.ones(len(low), dtype=bool)),
        ("drop_minimum_from_roster_moments", 1.0, low > low.min()),
        ("half_roster_moments", 1.0, rng.random(len(low)) < 0.5),
    ):
        raw = query.raw.copy()
        raw[:, :2] *= factor
        lo, hi = raw[:, :2].T
        mid = query.mid * factor
        scale = max(0.05, mid[roster].std())
        slopes = np.column_stack((mid, hi, lo * hi))
        design = np.column_stack((np.ones(len(mid)), (slopes - slopes[roster].mean(axis=0)) / scale))
        warm = trees.predict(raw)
        tree = warm - design @ np.linalg.lstsq(design[roster], warm[roster], rcond=1e-8)[0]
        floor = max(1.0, -lo[roster].min())
        altered = replace(query, raw=raw, z=design, scale=scale, mid=mid)
        templates = np.stack((lo + hi + lo * hi / floor, 0.75 * mid))
        baseline = replace(matched, query=altered, tree=tree, offset=tree + matched.pair,
                           floor=floor, templates=templates)
        yield name, (factor, baseline, model.Response.prepare(baseline))


def score_fold(frame, y, sources, choice, index, digest, expected, *, purge, priors, depmap):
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
    empty = query.draw(np.empty(0, dtype=int), np.arange(20), np.empty(0))
    np.testing.assert_array_equal(main.predict(empty), empty.mid)

    variants = [model.Response.prepare(matched, **options) for options in tuple(SHORTLIST.values())[1:]]
    low, high = query.raw[:, :2].T
    floor_diagnostics = {name: model.Response.prepare(matched, floor=value) for name, value in (
        ("quantile_floor", max(1.0, -np.quantile(low, 0.001))),
        ("half_floor", 0.5 * matched.floor), ("double_floor", 2 * matched.floor),
    )} if not purge else {}
    roster = dict(roster_sensitivities(matched, fold.fit.trees, index)) if not purge else {}
    shape = (len(CONDITIONS), len(BUDGETS), nested.OUTER_DRAWS)
    logs = np.empty((*shape, len(METHODS)))
    strata = np.full((*shape, len(STRATA), len(METHODS)), np.nan)
    shortlist = np.full((*shape, 3, len(SHORTLIST) + 1), np.nan)
    sensitivity = {name: np.empty((*shape[1:], 2)) for name in (*floor_diagnostics, *roster)}
    latency = {name: np.empty(shape) for name in ("six_curve", "two_curve", "atlas", "comparator_matrix")}
    max_swap_error = 0.0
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
                predictions = np.stack((draw.mid, baseline, bma, kernel, blend, atlas_pred, pred_two, pred_six))
                variants_pred = np.stack((pred_two, pred_six, *(candidate.predict(example) for candidate in variants)))
                assert np.isfinite(predictions).all() and np.isfinite(variants_pred).all()
                logs[c, b, j] = atlas.log_losses(predictions, truth, draw.mid)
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
            if floor_diagnostics:
                pred_two = matched.predict(draw)[0]
            for name, candidate in floor_diagnostics.items():
                sensitivity[name][b, j] = atlas.log_losses(np.stack((pred_two, candidate.predict(draw))), truth, draw.mid)
            for name, (factor, baseline, candidate) in roster.items():
                altered = baseline.query.draw(cal, score, y[cal] * factor)
                values = np.stack((baseline.predict(altered)[0], candidate.predict(altered)))
                sensitivity[name][b, j] = atlas.log_losses(values, truth * factor, altered.mid)

    errors = {}
    for name, saved in expected.items():
        actual = logs[0, ..., METHODS.index("kernel")] if name == "kernel_clean" else logs[..., METHODS.index(name)]
        np.testing.assert_allclose(actual, saved, atol=1e-10, rtol=0)
        errors[name] = float(np.max(np.abs(actual - saved)))
    assert np.isfinite(logs).all()
    for values in sensitivity.values():
        assert np.isfinite(values).all()

    pair_bytes = len(json.dumps((table * (0.5 * fold.fit.s0)).to_dict(), separators=(",", ":")).encode())
    parameters = {"trees": fold.fit.trees.to_dict(), "scales": model.SCALES, "masses": model.SCALE_MASSES,
                  "penalties": model.PENALTIES, "iterations": model.ITERATIONS, "tree_weight": model.TREE_WEIGHT,
                  "pair_scale": model.PAIR_SCALE, "template_coefficients": [1, .75, .875, .625, .5, .75], "min_floor": 1}
    model_bytes = len(json.dumps(parameters, separators=(",", ":")).encode())
    checks = {
        "matched_draw_max_absolute_log_loss_error": errors,
        "draw_budget_cells_per_condition": len(BUDGETS) * nested.OUTER_DRAWS,
        "orientation_and_score_label_checks_each": len(BUDGETS) * len(CONDITIONS),
        "max_orientation_prediction_error": max_swap_error,
        "corruption_checks": corrupt_checks, "gene_lookup_checks": gene_lookup_checks,
        "zero_calibration_mid": True, "missing_pair_offset_zero": True,
        "rows_by_support": dict(zip(STRATA, map(int, ((counts == 0).sum(), (counts == 1).sum(),
                                                      (counts == 2).sum(), (counts >= 3).sum(), (counts > 0).sum())))),
        "removed_training_rows_by_study": removed,
        "units": {"min_low": float(low.min()), "max_high": float(high.max()),
                  "floor": float(matched.floor), "target_scale": float(query.scale)},
        "atlas_entries": len(table),
        "model_bytes": {"tree_and_six_curve": model_bytes, "atlas_increment": pair_bytes,
                        "six_curve_total": model_bytes + pair_bytes, "comparator_atlas_total": fold.parameter_bytes() + pair_bytes},
        "timing": {"fit_seconds": fit_seconds, "roster_prep_seconds": prep_seconds,
                   "wall_seconds": perf_counter() - started, "cpu_seconds": process_time() - cpu,
                   "milliseconds_p50_p95": {name: np.percentile(values, [50, 95]).tolist()
                                            for name, values in latency.items()}},
    }
    return logs, strata, shortlist, sensitivity, checks


def summarize(logs, methods, studies=STUDIES, conditions=CONDITIONS, references=()):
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
        p = methods.index("six_curve")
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


def check_two(actual, saved):
    errors = []
    for condition in CONDITIONS:
        new, old = actual[condition], saved[condition]
        assert new["eligible_draw_budget_cells_by_study"] == old["eligible_draw_budget_cells_by_study"]
        assert new["by_study"].keys() == old["by_study"].keys()
        assert set(map(str, new["by_budget"])) == old["by_budget"].keys()
        if not old["pooled"]:
            continue
        values = [(new["pooled"], old["pooled"])]
        values.extend((row, old["by_study"][study]) for study, row in new["by_study"].items())
        values.extend((row, old["by_budget"][str(k)]) for k, row in new["by_budget"].items())
        for a, b in values:
            np.testing.assert_allclose(a["two_curve"], b["two_curve"], atol=1e-10, rtol=0)
            errors.append(abs(a["two_curve"] - b["two_curve"]))
    return max(errors, default=0.0)


def gates(summary, strata, subset, purge):
    # The round-two gate function consumes its own primary name in the pooled entry.
    compatible = {name: {**row, "pooled": {"two_curve": row["pooled"]["six_curve"]}}
                  for name, row in summary.items()}
    inherited = two.gates(compatible, strata, subset, purge)
    clean = summary["clean"]["primary_paired"]["two_curve"]
    purged = purge["clean"]["primary_paired"]["two_curve"]
    specs = {
        "clean": (clean["ratio"], "<=", .95),
        "clean_bootstrap_upper": (clean["bootstrap_95"][1], "<", 1.0),
        "novel": (strata["0"]["clean"]["primary_paired"]["two_curve"]["ratio"], "<=", .95),
        "low_overlap": (subset["clean"]["primary_paired"]["two_curve"]["ratio"], "<=", .97),
        "recurring": (strata["1+"]["clean"]["primary_paired"]["two_curve"]["ratio"], "<=", 1.0),
        "purged": (purged["ratio"], "<=", .99),
        "worst_purged_study": (purged["worst_study"]["ratio"], "<=", 1.05),
        **{condition: (summary[condition]["primary_paired"]["two_curve"]["ratio"], "<=", .97)
           for condition in CONDITIONS[1:]},
    }
    ops = {"<=": operator.le, "<": operator.lt}
    checks = {name: {"value": value, "op": op, "limit": limit, "passed": ops[op](value, limit)}
              for name, (value, op, limit) in specs.items()}
    added = {"passed": all(item["passed"] for item in checks.values()), "checks": checks}
    return {**inherited, "matched_two_curve": added,
            "passed": added["passed"] and all(group["passed"] for group in inherited.values())}


def evaluate(bench, exploratory):
    started, cpu = perf_counter(), process_time()
    for relative, expected in REFERENCES.items():
        if base.sha256(HERE / relative) != expected:
            raise ValueError(f"Replay reference hash mismatch for {relative}")
    kernel = json.loads((HERE / "../opal17_kernel/results.json").read_text(encoding="utf-8"))
    prior = json.loads((HERE / "../opal17_atlas/results.json").read_text(encoding="utf-8"))
    matched = json.loads((HERE / "../opal17_twocurve/results.json").read_text(encoding="utf-8"))
    if exploratory is not None:
        if base.sha256(exploratory) != EXPLORATORY_HASH:
            raise ValueError("Exploratory shortlist hash mismatch")
        exploratory = np.load(exploratory, allow_pickle=False)
        if exploratory.shape != (12, 3, 4, 32, 3, 8):
            raise ValueError("Exploratory shortlist has the wrong shape")
    sources, hashes, nested_ref = mixture.load_inputs(bench)
    for record in (kernel, prior, matched, nested_ref):
        if record["input_sha256"] != hashes or tuple(record["studies"]) != STUDIES or tuple(record["budgets"]) != BUDGETS:
            raise ValueError("Expected pinned study tables, feature assets and budget order")
        if record["frozen_weights_sha256"] != nested_ref["frozen_weights_sha256"]:
            raise ValueError("Expected frozen release weights hash")
    assert tuple(prior["conditions"]) == tuple(matched["conditions"]) == CONDITIONS
    priors = base.PairPriors.load(nested.DATA)
    cache = nested.DATA / base.CACHE_NAME
    depmap = base.DepMapFeatures.from_cache(cache)
    load_seconds = perf_counter() - started

    logs, strata, shortlist, checks = {}, {}, {}, {}
    sensitivity = {}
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
            out, split, short, sens, checks[purge][name] = score_fold(
                frame, y, training, kernel["fold_choices"][name], i, digest, expected,
                purge=purge, priors=priors, depmap=depmap,
            )
            logs[purge].append(out)
            strata[purge].append(split)
            shortlist[purge].append(short)
            if not purge:
                for label, losses in sens.items():
                    sensitivity.setdefault(label, []).append(losses)
            old_checks = matched["pair_purge"]["checks"] if purge else matched["fold_checks"]
            assert checks[purge][name]["rows_by_support"] == old_checks[name]["rows_by_support"]
            if exploratory is not None:
                ref = exploratory[i + len(STUDIES) * purge]
                np.testing.assert_array_equal(np.isfinite(short), np.isfinite(ref))
                np.testing.assert_allclose(short, ref, atol=1e-10, rtol=0)
                shortlist_errors[f"{'purged' if purge else 'original'}/{name}"] = float(np.nanmax(np.abs(short - ref)))
            panel = "purged" if purge else "original"
            print(f"{name} {panel} draw replay and audits passed", flush=True)
        assert digest.hexdigest() == DRAW_HASH == prior["draw_indices_sha256"] == matched["draw_indices_sha256"]

    refs = ("two_curve", "kernel", "atlas", "bma")
    summary = summarize(np.asarray(logs[False]), METHODS, references=refs)
    purged = summarize(np.asarray(logs[True]), METHODS, references=refs)
    recurrence = {label: summarize(np.asarray(strata[False])[..., j, :], METHODS, references=refs)
                  for j, label in enumerate(STRATA)}
    low_names = tuple(name for name in STUDIES if name not in {"DEDE20", "HARLE25"})
    low = summarize(np.asarray(logs[False])[[STUDIES.index(name) for name in low_names]], METHODS,
                    studies=low_names, references=refs)
    two_errors = {"original": check_two(summary, matched["summary"]),
                  "purged": check_two(purged, matched["pair_purge"]["summary"]),
                  "low_overlap": check_two(low, matched["without_dede20_and_harle25"]),
                  **{f"support_{label}": check_two(result, matched["recurrence"][label])
                     for label, result in recurrence.items()}}
    names = ("two_curve", *SHORTLIST)
    short_summary = {panel: {label: summarize(np.asarray(shortlist[purge])[..., j, :], names,
                                               references=("two_curve",))
                             for j, label in enumerate(("all", "novel", "recurring"))}
                     for panel, purge in (("original", False), ("purged", True))}
    sensitivity_summary = {name: summarize(np.asarray(values)[:, None], ("two_curve", "six_curve"),
                                           conditions=("clean",), references=("two_curve",))["clean"]
                           for name, values in sensitivity.items()}
    return {
        "scope": "Six public retrospective development studies only",
        "studies": STUDIES, "budgets": BUDGETS, "conditions": CONDITIONS, "draw_indices_sha256": DRAW_HASH,
        "matched_draws_per_condition_and_panel": len(STUDIES) * len(BUDGETS) * nested.OUTER_DRAWS,
        "input_sha256": hashes, "frozen_weights_sha256": nested_ref["frozen_weights_sha256"],
        "reference_sha256": REFERENCES, "source_sha256": {name: base.sha256(HERE / name)
                                                         for name in ("LOCK.md", "model.py", "run.py")},
        "summary": summary, "without_dede20_and_harle25": low, "recurrence": recurrence,
        "pair_purge": {"summary": purged, "checks": checks[True], "zero_support_and_bitwise_atlas_blend_equality": True},
        "fold_checks": checks[False], "matched_two_curve_aggregate_max_absolute_error": two_errors,
        "exploratory_shortlist_audit": {"verified": exploratory is not None, "expected_sha256": EXPLORATORY_HASH,
                                        "maximum_absolute_log_loss_error_by_fold": shortlist_errors},
        "shortlist_diagnostics": short_summary, "clean_sensitivity": sensitivity_summary,
        "gates": gates(summary, recurrence, low, purged),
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
