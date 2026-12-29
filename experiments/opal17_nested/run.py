# SPDX-License-Identifier: GPL-3.0-only
"""Nested calibration experiments for retrospective cancer-cell-line growth."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "opal17"))
import run as original

from opal.fewshot import GF_DEFAULT, _default_bma

ROOT = original.ROOT
STUDIES = original.STUDIES
BUDGETS = original.BUDGETS
DATA = ROOT / "src" / "data"
INNER_DRAWS = 8
OUTER_DRAWS = 32
FEATURES = {"residual17": original.DEFAULT_BUILTIN, "gf9": GF_DEFAULT}
FORMAT = "opal-experimental-nested-calibration-v1"
SIMPLE = [0, 1, 4]
NO_TREE = [0, 1, 2, 3]


@dataclass(frozen=True)
class Settings:
    stabilize: bool = False
    slopes: float = 1.0
    amplitude: float = 1.0
    amplitude_penalty: float = 2.0
    simple_blend: bool = False


BASE = Settings()
GRID = (
    BASE,
    *(Settings(True, q, a, p) for q, (a, p) in product(
        (1.0, 0.5, 3.0), ((1.0, 2.0), (1.0, 12.0), (0.6, 12.0))
    )),
)


@dataclass
class Draw:
    cal: np.ndarray
    score: np.ndarray
    residual: np.ndarray
    truth: np.ndarray
    mid: np.ndarray
    scale: float
    gene_cal: np.ndarray
    gene_score: np.ndarray
    gene_counts: np.ndarray

    def log_loss(self, prediction, mask=slice(None)):
        observed = self.truth[mask]
        return float(np.log(
            np.mean((prediction[mask] - observed) ** 2)
            / np.mean((self.mid[mask] - observed) ** 2)
        ))


def make_draw(target, mid, y, scale, genes, cal, score):
    pair = genes[cal].ravel()
    present, inverse, counts = np.unique(pair, return_inverse=True, return_counts=True)
    scored = genes[score]
    indices = np.minimum(np.searchsorted(present, scored), len(present) - 1)
    matched = np.where(present[indices] == scored, indices, len(present))
    return Draw(cal, score, target[cal], y[score], mid[score], scale, inverse, matched, counts)


def prepare_screen(frame):
    z, scale = original.screen_design(frame)
    mid, y = frame.MID.to_numpy(), frame.y.to_numpy()
    target = (y - mid) / scale
    _, genes = np.unique(frame[["a", "b"]].to_numpy(), return_inverse=True)
    return z, (target, mid, y, scale, genes.reshape(-1, 2))


def huber(z, target, center, penalty, s0):
    if s0 is None:
        return original.robust_ridge(z, target, center, penalty)
    k = len(target)
    diagonal, rhs = np.diag(penalty), penalty * center
    coef = center
    for _ in range(6):
        residual = target - z @ coef
        local = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)
        cutoff = 1.5 * np.sqrt((k * local**2 + 10 * s0**2) / (k + 10))
        weights = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-12))
        weighted = z.T * weights
        coef = np.linalg.solve(weighted @ z + diagonal, weighted @ target + rhs)
    return coef, cutoff


def gene_effect(draw, residual):
    sums = np.bincount(draw.gene_cal, weights=np.repeat(residual, 2))
    effects = np.r_[sums / (draw.gene_counts + 3.0), 0.0]
    return effects[draw.gene_score].sum(axis=1)


def calibrate(zc, ze, draw, center, penalty, s0, use_genes):
    coef, cutoff = huber(zc, draw.residual, center, penalty, s0)
    correction = ze @ coef
    if use_genes:
        correction += gene_effect(draw, np.clip(draw.residual - zc @ coef, -cutoff, cutoff))
    return draw.mid + draw.scale * correction


def candidate(zc, ze, draw, fit, settings, *, use_genes=True, use_tree=True):
    k = len(draw.cal)
    taper = max(0.0, (20 - k) / 15)
    q = 1 + taper * (settings.slopes - 1)
    center = np.r_[fit.center, 1 + taper * (settings.amplitude - 1)]
    penalty = original.WARM_PENALTY * [1, q, q, q, 1]
    penalty[-1] += taper * (settings.amplitude_penalty - 2)
    s0 = fit.s0 if settings.stabilize else None
    if not use_tree:
        return calibrate(zc[:, NO_TREE], ze[:, NO_TREE], draw, center[NO_TREE],
                         penalty[NO_TREE], s0, use_genes)
    full = calibrate(zc, ze, draw, center, penalty, s0, use_genes)
    if not settings.simple_blend or k >= 20:
        return full
    weight = 0.5 if k == 5 else 0.25
    simple = calibrate(zc[:, SIMPLE], ze[:, SIMPLE], draw, center[SIMPLE],
                       penalty[SIMPLE], s0, use_genes)
    return (1 - weight) * full + weight * simple


def robust_bma(zc, ze, draw, fit):
    """Average full and simpler fits over equally weighted training-study centers."""
    centers = np.column_stack((fit.study_centers, np.ones(len(fit.study_centers))))
    blocks = []
    for cols in (list(range(5)), SIMPLE):
        precision = original.WARM_PENALTY[cols]
        blocks.append((zc[:, cols], centers[:, cols],
                       np.full(len(centers), -np.log(2 * len(centers))),
                       np.diag(precision), -np.log(precision).sum()))
    weights = np.ones(len(draw.cal))
    for _ in range(3):
        coefficients, noise_var, estimate = _default_bma(
            blocks, draw.residual, fit.s0**2, 1.0 / weights,
        )
        cutoff = 1.5 * np.sqrt(noise_var)
        residual = draw.residual - estimate
        weights = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-12))
    prediction = ze @ coefficients[0] + ze[:, SIMPLE] @ coefficients[1]
    prediction += gene_effect(draw, np.clip(residual, -cutoff, cutoff))
    return draw.mid + draw.scale * prediction


@dataclass
class Fit:
    center: np.ndarray
    trees: original.TreeEnsemble
    s0: float
    study_centers: np.ndarray


def fit_fold(blocks, noise, training):
    selected = {name: blocks[name] for name in training}
    center, trees = original.fit_model(selected)
    return Fit(center, trees, float(np.median([noise[name] for name in training])),
               np.asarray([block[0] for block in selected.values()]))


def design(z, x, trees):
    warm = trees.predict(x)
    warm -= z @ np.linalg.lstsq(z, warm, rcond=1e-8)[0]
    return np.column_stack((z, warm))


def select(score, options):
    best = min(score(option) for option in options)
    return next(option for option in options if score(option) <= best + 0.002)


def objective(logs):
    return float(0.6 * logs.mean() + 0.4 * logs[:, 0].mean())


def inner_scores(z, draws, fit):
    grid = np.empty((len(BUDGETS), INNER_DRAWS, len(GRID), 2))
    bma = np.empty((len(BUDGETS), INNER_DRAWS, 2))
    for j, budget_draws in enumerate(draws):
        for i, draw in enumerate(budget_draws[:INNER_DRAWS]):
            zc, ze = z[draw.cal], z[draw.score]
            for h, settings in enumerate(GRID):
                full = candidate(zc, ze, draw, fit, settings)
                grid[j, i, h, 0] = draw.log_loss(full)
                mixed = candidate(zc, ze, draw, fit, replace(settings, simple_blend=True)) if j < 2 else full
                grid[j, i, h, 1] = draw.log_loss(mixed)
            alternate = 0.5 * (candidate(zc, ze, draw, fit, BASE) + robust_bma(zc, ze, draw, fit))
            bma[j, i] = grid[j, i, 0, 0], draw.log_loss(alternate)
    return grid, bma


def choose(inner):
    grid, bma = (np.asarray(values) for values in zip(*inner))
    best = select(lambda h: objective(grid[..., h, 0]), range(len(GRID)))
    blend = select(lambda b: objective(grid[..., best, b]), (0, 1))
    bma_blend = select(lambda b: objective(bma[..., b]), (0, 1))
    scores = {
        "grid_without_blend": [objective(grid[..., h, 0]) for h in range(len(GRID))],
        "chosen_grid_with_simple_blend": objective(grid[..., best, 1]),
        "half_bma_blend": objective(bma[..., 1]),
    }
    return replace(GRID[best], simple_blend=bool(blend)), bool(bma_blend), scores


def outer_scores(z, draws, fit, settings, bma_blend):
    results = {}
    overlap = {}
    for j, budget_draws in enumerate(draws):
        for i, draw in enumerate(budget_draws):
            zc, ze = z[draw.cal], z[draw.score]
            baseline = candidate(zc, ze, draw, fit, BASE)
            primary = candidate(zc, ze, draw, fit, settings)
            bma = robust_bma(zc, ze, draw, fit)
            predictions = {
                "baseline": baseline, "selected": primary,
                "noise_only": candidate(zc, ze, draw, fit, Settings(stabilize=True)),
                "slope_only": candidate(zc, ze, draw, fit, Settings(slopes=3.0)),
                "amplitude_only": candidate(zc, ze, draw, fit, Settings(amplitude_penalty=12.0)),
                "no_tree": candidate(zc, ze, draw, fit, settings, use_tree=False),
                "gene_off": candidate(zc, ze, draw, fit, settings, use_genes=False),
                "bma_half": 0.5 * (baseline + bma),
                "bma_selected": 0.5 * (baseline + bma) if bma_blend else baseline,
            }
            for name, prediction in predictions.items():
                if name not in results:
                    results[name] = np.empty((len(BUDGETS), OUTER_DRAWS))
                results[name][j, i] = draw.log_loss(prediction)
            if BUDGETS[j] == 20:
                shared = (draw.gene_score < len(draw.gene_counts)).any(axis=1)
                for label, mask in (("shared", shared), ("unshared", ~shared)):
                    if mask.sum() >= 20 and np.any((draw.truth - draw.mid)[mask]):
                        overlap.setdefault(label, []).append({
                            name: draw.log_loss(prediction, mask) for name, prediction in predictions.items()
                        })
    return results, overlap


def evaluate_feature_set(screens, noise, blocks, matrices, draws):
    pairs = {}
    for excluded in combinations(STUDIES, 2):
        fit = fit_fold(blocks, noise, [name for name in STUDIES if name not in excluded])
        for validation in excluded:
            z = design(screens[validation], matrices[validation], fit.trees)
            pairs[excluded, validation] = inner_scores(z, draws[validation], fit)
        print(f"Scored inner fold {' / '.join(excluded)}", flush=True)

    outer, full_validation, choices, overlaps = {}, [], {}, {}
    for held in STUDIES:
        training = [name for name in STUDIES if name != held]
        selected, bma_blend, scores = choose([
            pairs[tuple(sorted((held, validation))), validation] for validation in training
        ])
        choices[held] = {"settings": asdict(selected), "bma_blend": bma_blend, "inner_objectives": scores}
        fit = fit_fold(blocks, noise, training)
        z = design(screens[held], matrices[held], fit.trees)
        outer[held], overlaps[held] = outer_scores(z, draws[held], fit, selected, bma_blend)
        full_validation.append(inner_scores(z, draws[held], fit))
        print(f"Scored outer fold {held}: {selected}, BMA blend={bma_blend}", flush=True)
    settings, bma_blend, scores = choose(full_validation)
    fit = fit_fold(blocks, noise, STUDIES)
    artifact = {
        "settings": asdict(settings), "bma_blend": bma_blend, "refit_objectives": scores,
        "center": fit.center.tolist(), "ensemble": fit.trees.to_dict(),
        "s0": fit.s0, "study_centers": fit.study_centers.tolist(),
    }
    return outer, choices, overlaps, artifact


def summarize(logs):
    rng = np.random.default_rng(314159)
    resampled = rng.integers(0, len(STUDIES), (4000, len(STUDIES)))
    summary = {}
    for label, j in (("pooled", slice(None)), *zip(map(str, BUDGETS), range(len(BUDGETS)))):
        values = {name: matrix[:, j].reshape(len(STUDIES), -1).mean(axis=1) for name, matrix in logs.items()}
        row = {"mse_over_mid": {}, "paired_vs_residual17": {}, "paired_vs_frozen_v2": {}}
        for name, study in values.items():
            row["mse_over_mid"][name] = float(np.exp(study.mean()))
            for reference in ("residual17", "frozen_v2"):
                if name == reference:
                    continue
                paired = study - values[reference]
                row[f"paired_vs_{reference}"][name] = {
                    "ratio": float(np.exp(paired.mean())),
                    "study_bootstrap_95": np.exp(np.quantile(paired[resampled].mean(axis=1), [0.025, 0.975])).tolist(),
                    "studies_improved": int((paired < 0).sum()),
                    "study_ratios": dict(zip(STUDIES, np.exp(paired).tolist())),
                }
        summary[label] = row
    return summary


def promotion_gate(summary, name):
    pooled = summary["pooled"]["paired_vs_residual17"][name]
    k5 = summary["5"]["paired_vs_residual17"][name]
    checks = {
        "pooled_improvement_at_least_1_percent": pooled["ratio"] <= 0.99,
        "k5_improvement_at_least_3_percent": k5["ratio"] <= 0.97,
        "k5_wins_at_least_four_studies": k5["studies_improved"] >= 4,
        "no_budget_regresses_over_1_percent": all(
            summary[str(k)]["paired_vs_residual17"][name]["ratio"] <= 1.01 for k in BUDGETS
        ),
        "no_study_pooled_regresses_over_5_percent": max(pooled["study_ratios"].values()) <= 1.05,
    }
    return {"passed": all(checks.values()), "checks": checks}


def evaluate(bench):
    reference = json.loads((HERE.parent / "opal17" / "results.json").read_text(encoding="utf-8"))
    paths = [DATA / name for name in ("gene_pair_priors.csv.gz", "gene_synonyms.csv.gz", original.CACHE_NAME)]
    paths.extend(bench / "by_source" / f"{study}.csv.gz" for study in STUDIES)
    for path in paths:
        if original.sha256(path) != reference["input_sha256"][path.name]:
            raise ValueError(f"Original input hash mismatch for {path.name}")
    frozen_path = ROOT / "src" / "weights" / "default.json"
    if original.sha256(frozen_path) != original.FROZEN_SHA:
        raise ValueError("Frozen v2 weights hash mismatch")
    frozen = original.OpalDefault.from_json(frozen_path)
    sources, hashes = original.load_studies(bench, DATA, frozen)
    blocks = original.prepare_training(sources)
    screens, noise, draws = {}, {}, {}
    for study, frame in sources.items():
        z, inputs = prepare_screen(frame)
        screens[study] = z
        residual = inputs[0] - z @ blocks[study][0]
        noise[study] = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)
        orders = [np.random.default_rng(np.random.SeedSequence(
            [20261229, STUDIES.index(study), draw]
        )).permutation(len(frame)) for draw in range(OUTER_DRAWS)]
        draws[study] = [[make_draw(*inputs, order[:k], order[k:k + original.MAX_EVAL])
                         for order in orders] for k in BUDGETS]

    logs, frozen_logs = {}, []
    for study, frame in sources.items():
        study_logs = np.empty((len(BUDGETS), OUTER_DRAWS))
        for j, budget_draws in enumerate(draws[study]):
            for i, draw in enumerate(budget_draws):
                frozen.calibrate(frame.iloc[draw.cal], technology="CRISPRi" if study in original.CRISPRI else "KO")
                study_logs[j, i] = draw.log_loss(frozen.predict(frame.iloc[draw.score]))
        frozen_logs.append(study_logs)
    logs["frozen_v2"] = np.asarray(frozen_logs)
    versions = {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": original.sklearn_version}
    report = {"format": FORMAT, "versions": versions, "input_sha256": hashes,
              "frozen_v2_overlaps_all_studies": sorted(set(STUDIES) & set(frozen.labs)),
              "frozen_weights_sha256": original.FROZEN_SHA,
              "studies": list(STUDIES), "budgets": list(BUDGETS),
              "inner_draws": INNER_DRAWS, "outer_draws": OUTER_DRAWS,
              "max_scored_pairs_per_draw": original.MAX_EVAL,
              "max_training_pairs_per_study": original.MAX_TRAIN,
              "grid": [asdict(settings) for settings in GRID], "feature_sets": {}}
    weights = {"format": FORMAT, "versions": versions, "input_sha256": hashes,
               "training_studies": list(STUDIES), "models": {}}
    for label, features in FEATURES.items():
        print(f"Evaluating {label} with {len(features)} features", flush=True)
        columns = [original.DEFAULT_BUILTIN.index(feature) for feature in features]
        selected_blocks = {study: (coef, x[:, columns], y) for study, (coef, x, y) in blocks.items()}
        matrices = {study: frame[features].to_numpy() for study, frame in sources.items()}
        outer, choices, overlaps, artifact = evaluate_feature_set(screens, noise, selected_blocks, matrices, draws)
        for name in outer[STUDIES[0]]:
            method = label if name == "baseline" else f"{label}_{name}"
            logs[method] = np.asarray([outer[study][name] for study in STUDIES])
        report["feature_sets"][label] = {
            "features": features, "fold_choices": choices,
            "k20_gene_overlap": {
                study: {
                    subgroup: {"draws": len(values), "mse_over_mid": {
                        method: float(np.exp(np.mean([value[method] for value in values])))
                        for method in values[0]
                    }}
                    for subgroup, values in subgroups.items()
                } for study, subgroups in overlaps.items()
            },
        }
        weights["models"][label] = {"features": features, **artifact}
        if label == "residual17":
            for lab in ("pooled", *map(str, BUDGETS)):
                actual = logs[label] if lab == "pooled" else logs[label][:, BUDGETS.index(int(lab))]
                expected = reference["summary"][lab]["mse_over_mid"][label]
                np.testing.assert_allclose(np.exp(actual.mean()), expected, rtol=0, atol=1e-10)
            print("Reproduced original Residual17 at all four budgets and pooled", flush=True)
    report["summary"] = summarize(logs)
    report["gates"] = {name: promotion_gate(report["summary"], name) for name in (
        "residual17_selected", "residual17_bma_selected", "gf9", "gf9_selected", "gf9_bma_selected",
    )}
    return report, weights


def predict(screen, artifact, label, method):
    model = artifact["models"][label]
    if artifact["format"] != FORMAT or model["features"] != FEATURES[label]:
        raise ValueError("Expected a matching experimental nested calibration artifact")
    screen = screen.copy()
    for column in ("a", "b"):
        screen[column] = screen[column].astype("string").str.strip().str.upper()
    a, b = screen.a, screen.b
    screen["key"] = a.where(a < b, b) + "|" + b.where(a < b, a)
    cal, score = np.flatnonzero(screen.y.notna()), np.flatnonzero(screen.y.isna())
    if (screen.key.isna().any() or a.eq("").any() or b.eq("").any() or a.eq(b).any()
        or screen.key.duplicated().any() or not np.isfinite(screen[["sa", "sb"]]).all().all()
        or len(cal) not in BUDGETS or not len(score) or not np.isfinite(screen.y.iloc[cal]).all()):
        raise ValueError("Provide unique pairs, finite singles, and finite y for exactly 5, 10, 20 or 50 pairs")
    for name in ("gene_pair_priors.csv.gz", "gene_synonyms.csv.gz", original.CACHE_NAME):
        if original.sha256(DATA / name) != artifact["input_sha256"][name]:
            raise ValueError(f"Feature input hash mismatch for {name}")
    frame = original.builtin_features(
        screen, original.PairPriors.load(DATA), original.DepMapFeatures.from_cache(DATA / original.CACHE_NAME),
    )
    fit = Fit(np.asarray(model["center"]), original.TreeEnsemble(**model["ensemble"]),
              model["s0"], np.asarray(model["study_centers"]))
    z, inputs = prepare_screen(frame)
    draw = make_draw(*inputs, cal, score)
    z = design(z, frame[model["features"]].to_numpy(), fit.trees)
    zc, ze = z[cal], z[score]
    settings = Settings(**model["settings"]) if method == "selected" else BASE
    prediction = candidate(zc, ze, draw, fit, settings)
    if method == "bma" and model["bma_blend"]:
        prediction = 0.5 * (prediction + robust_bma(zc, ze, draw, fit))
    return screen.iloc[score][["a", "b"]].assign(prediction=prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "predict"))
    parser.add_argument("--bench", type=Path, default=ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--features", choices=FEATURES, default="residual17")
    parser.add_argument("--method", choices=("selected", "bma"), default="selected")
    args = parser.parse_args()
    with original.threadpool_limits(limits=1):
        if args.mode == "predict":
            if args.screen is None:
                parser.error("predict requires --screen")
            artifact = json.loads(args.model.read_text(encoding="utf-8"))
            predict(pd.read_csv(args.screen), artifact, args.features, args.method).to_csv(args.out, index=False)
        else:
            report, weights = evaluate(args.bench)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            args.model.write_text(json.dumps(weights, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
