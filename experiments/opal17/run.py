"""Development-only comparison for a compact Opal residual warm start."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.depmap import CACHE_NAME, CACHE_SHA256, DepMapFeatures, extended_pair_features
from opal.fewshot import (
    DEFAULT_BUILTIN, OpalDefault, TreeEnsemble, _add_dm, add_basic,
    default_gene_propensity, default_predict_epistasis, prior_feats,
)
from opal.priors import PairPriors

STUDIES = (
    "DEDE20", "HARLE25", "HORLBECK18", "IN4MER24", "SLC25", "WONG16",
)
CRISPRI = {"HORLBECK18"}
BUDGETS = (5, 10, 20, 50)
METHODS = ("frozen_v2", "robust_mid", "study_ridge", "residual17")
MID_PRIOR = np.zeros(4)
RIDGE_PENALTY = np.array([2.0, 6.0, 10.0, 14.0])
WARM_PENALTY = np.r_[RIDGE_PENALTY, 2.0]
FROZEN_SHA = "3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7"
FORMAT = "opal-experimental-residual17-v1"
MAX_TRAIN = 4000
MAX_EVAL = 8000


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def builtin_features(frame, priors, dm):
    frame = prior_feats(add_basic(frame), priors.for_pairs(frame.a, frame.b))
    frame = _add_dm(frame, dm)
    for name, values in extended_pair_features(dm, frame.a, frame.b).items():
        frame[name] = values
    frame["ADD"] = frame.lo + frame.hi
    frame["para_frac"] = float(frame.par20.mean())
    return frame


def load_studies(bench, data_dir, frozen):
    cache = data_dir / CACHE_NAME
    if sha256(cache) != CACHE_SHA256:
        raise ValueError("DepMap cache differs from the pinned public release asset")
    priors = PairPriors.load(data_dir)
    dm = DepMapFeatures.from_cache(cache)
    sources = {}
    hashes = {name: sha256(data_dir / name) for name in (
        "gene_pair_priors.csv.gz", "gene_synonyms.csv.gz",
    )}
    hashes[CACHE_NAME] = CACHE_SHA256
    for study in STUDIES:
        path = bench / "by_source" / f"{study}.csv.gz"
        columns = ["lab", "key", "a", "b", "sa", "sb", "y"]
        frame = pd.read_csv(path, usecols=columns)
        if (
            not frame.lab.eq(study).all()
            or frame[columns].isna().any().any()
            or frame.key.duplicated().any()
            or not np.isfinite(frame[["sa", "sb", "y"]]).all().all()
            or len(frame) <= max(BUDGETS)
        ):
            raise ValueError(f"Invalid development study table: {path}")
        frame = builtin_features(frame, priors, dm)
        if frozen is not None:
            full = frame.reindex(columns=frozen.features, fill_value=0.0)
            frame["e_c"] = default_predict_epistasis(frozen.art, full)
        sources[study] = frame
        hashes[path.name] = sha256(path)
        print(f"Featurized {study}: {len(frame):,} pairs", flush=True)
    return sources, hashes


def screen_design(frame):
    # Target-screen singles are available at prediction time. They set the units
    # and center the three slopes, including when calibration is very small.
    mid = frame.MID.to_numpy()
    scale = max(float(np.std(mid)), 0.05)
    slopes = np.column_stack((mid, frame.hi, frame.lo * frame.hi))
    return np.column_stack((np.ones(len(mid)), (slopes - slopes.mean(axis=0)) / scale)), scale


def robust_ridge(z, target, center, penalty, iterations=6):
    penalty_matrix = np.diag(penalty)
    rhs = penalty * center
    coef = center.copy()
    for _ in range(iterations):
        residual = target - z @ coef
        mad = np.median(np.abs(residual - np.median(residual)))
        cutoff = 1.5 * max(1.4826 * mad, 0.08)
        weights = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-12))
        weighted_design = z.T * weights
        coef = np.linalg.solve(weighted_design @ z + penalty_matrix, weighted_design @ target + rhs)
    return coef, cutoff


def prepare_training(sources):
    blocks = {}
    for study, frame in sources.items():
        z, scale = screen_design(frame)
        target = (frame.y.to_numpy() - frame.MID.to_numpy()) / scale
        penalty = len(frame) * np.array([0.002, 0.015, 0.03, 0.05])
        coef, _ = robust_ridge(z, target, MID_PRIOR, penalty)
        residual = target - z @ coef
        bound = 3.0 * max(1.4826 * np.median(np.abs(residual - np.median(residual))), 0.08)
        index = np.random.default_rng(2718 + STUDIES.index(study)).choice(
            len(frame), min(len(frame), MAX_TRAIN), replace=False,
        )
        x = frame[DEFAULT_BUILTIN].to_numpy()[index]
        blocks[study] = (coef, x, np.clip(residual[index], -bound, bound))
    return blocks


def fit_model(blocks):
    coefficients, features, targets = zip(*blocks.values())
    center = np.median(coefficients, axis=0)
    weights = np.concatenate([np.full(len(y), MAX_TRAIN / len(y)) for y in targets])
    model = HistGradientBoostingRegressor(
        max_iter=60, learning_rate=0.05, max_leaf_nodes=7,
        min_samples_leaf=80, l2_regularization=10.0, early_stopping=False,
        random_state=2718,
    )
    x = np.vstack(features)
    model.fit(x, np.concatenate(targets), sample_weight=weights)
    trees = TreeEnsemble.from_sklearn(model)
    np.testing.assert_allclose(trees.predict(x[::13]), model.predict(x[::13]), atol=1e-12, rtol=0)
    return center, trees


def residual_design(frame, z, trees):
    # Remove the four directions already handled by calibration using features
    # alone. In particular, the warm start cannot change the screen intercept.
    warm = trees.predict(frame[DEFAULT_BUILTIN].to_numpy())
    warm -= z @ np.linalg.lstsq(z, warm, rcond=1e-8)[0]
    return np.column_stack((z, warm))


def predict_ridge(frame, z, scale, cal, score, center, penalty):
    mid = frame.MID.to_numpy()
    target = (frame.y.to_numpy()[cal] - mid[cal]) / scale
    coef, cutoff = robust_ridge(z[cal], target, center, penalty)
    residual = np.clip(target - z[cal] @ coef, -cutoff, cutoff)
    a, b = frame.a.to_numpy(), frame.b.to_numpy()
    gene = default_gene_propensity(a[cal], b[cal], residual, a[score], b[score], kappa=3.0)
    return mid[score] + scale * (z[score] @ coef + gene)


def predict_screen(screen, model, data_dir):
    """Predict unmeasured rows of a screen with normalized singles and sparse y."""
    if model["format"] != FORMAT or model["features"] != DEFAULT_BUILTIN:
        raise ValueError("Expected a residual17 artifact with the built-in feature order")
    screen = screen.copy()
    for column in ("a", "b"):
        screen[column] = screen[column].astype("string").str.strip().str.upper()
    a, b = screen.a, screen.b
    screen["key"] = a.where(a < b, b) + "|" + b.where(a < b, a)
    if (
        screen.key.isna().any() or a.eq("").any() or b.eq("").any()
        or a.eq(b).any() or screen.key.duplicated().any()
        or not np.isfinite(screen[["sa", "sb"]]).all().all()
    ):
        raise ValueError("Expected unique gene pairs with finite normalized single effects")
    cal = np.flatnonzero(screen.y.notna())
    score = np.flatnonzero(screen.y.isna())
    if len(cal) not in BUDGETS or not len(score) or not np.isfinite(screen.y.iloc[cal]).all():
        raise ValueError("Provide finite y for one supported calibration budget and blank y for prediction rows")
    cache = data_dir / CACHE_NAME
    if sha256(cache) != CACHE_SHA256:
        raise ValueError("DepMap cache differs from the pinned public release asset")
    frame = builtin_features(screen, PairPriors.load(data_dir), DepMapFeatures.from_cache(cache))
    z, scale = screen_design(frame)
    trees = TreeEnsemble(**model["ensemble"])
    design = residual_design(frame, z, trees)
    prediction = predict_ridge(frame, design, scale, cal, score, np.r_[model["center"], 1.0], WARM_PENALTY)
    return screen.iloc[score][["a", "b"]].assign(prediction=prediction)


def evaluate_study(study, frame, frozen, center, trees, draws):
    z, scale = screen_design(frame)
    warm = residual_design(frame, z, trees)
    y = frame.y.to_numpy()
    mid = frame.MID.to_numpy()
    logs = np.empty((len(BUDGETS), draws, len(METHODS)))
    overlap_logs = {label: [] for label in ("shared_calibration_gene", "no_shared_calibration_gene")}
    for draw in range(draws):
        rng = np.random.default_rng(np.random.SeedSequence([20261229, STUDIES.index(study), draw]))
        order = rng.permutation(len(frame))
        for j, k in enumerate(BUDGETS):
            cal, score = order[:k], order[k:k + MAX_EVAL]
            frozen.calibrate(frame.iloc[cal], technology="CRISPRi" if study in CRISPRI else "KO")
            p_mid = predict_ridge(frame, z[:, :2], scale, cal, score, MID_PRIOR[:2], np.array([2.0, 6.0]))
            p_ridge = predict_ridge(frame, z, scale, cal, score, center, RIDGE_PENALTY)
            p_warm = predict_ridge(frame, warm, scale, cal, score, np.r_[center, 1.0], WARM_PENALTY)
            predictions = np.vstack((frozen.predict(frame.iloc[score]), p_mid, p_ridge, p_warm))
            error = (predictions - y[score]) ** 2
            mid_error = (mid[score] - y[score]) ** 2
            logs[j, draw] = np.log(error.mean(axis=1) / mid_error.mean())
            if k == 20:
                genes = set(frame.a.iloc[cal]) | set(frame.b.iloc[cal])
                shared = (frame.a.iloc[score].isin(genes) | frame.b.iloc[score].isin(genes)).to_numpy()
                for label, mask in zip(overlap_logs, (shared, ~shared)):
                    if mask.sum() >= 20 and mid_error[mask].mean() > 0:
                        ratios = np.log(error[:, mask].mean(axis=1) / mid_error[mask].mean())
                        overlap_logs[label].append((mask.mean(), ratios))
    overlap = {}
    for label, values in overlap_logs.items():
        if values:
            fraction, ratios = zip(*values)
            overlap[label] = {
                "eligible_draws": len(values),
                "mean_row_fraction_in_eligible_draws": float(np.mean(fraction)),
                "mse_over_mid": dict(zip(METHODS, np.exp(np.mean(ratios, axis=0)))),
            }
    return logs, overlap


def summarize(logs):
    # Pair the two predictions within each draw before averaging. Resample only
    # whole studies, preserving every method, budget and draw within a cluster.
    rng = np.random.default_rng(314159)
    resampled = rng.integers(0, len(logs), (4000, len(logs)))
    summaries = {}
    for label, values in [("pooled", logs.mean(axis=1)), *zip(map(str, BUDGETS), logs.swapaxes(0, 1))]:
        by_study = values.mean(axis=1)
        row = {"mse_over_mid": dict(zip(METHODS, np.exp(by_study.mean(axis=0))))}
        for j, comparator in enumerate(METHODS[:-1]):
            paired = by_study[:, -1] - by_study[:, j]
            ratio_by_study = np.exp(paired)
            row[f"residual17_vs_{comparator}"] = {
                "ratio": float(np.exp(paired.mean())),
                "study_bootstrap_95": np.exp(np.quantile(paired[resampled].mean(axis=1), [0.025, 0.975])).tolist(),
                "studies_improved": int((paired < 0).sum()),
                "regressions": {
                    study: float(ratio) for study, ratio in zip(STUDIES, ratio_by_study) if ratio > 1
                },
            }
        summaries[label] = row
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "fit", "predict"))
    parser.add_argument("--bench", type=Path, default=ROOT.parent / "opal-bench" / "opal-bench" / "data" / "redistributable")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")

    data_dir = ROOT / "src" / "data"
    with threadpool_limits(limits=1):
        if args.mode == "predict":
            if args.screen is None or args.model is None:
                parser.error("predict requires --screen and --model")
            model = json.loads(args.model.read_text(encoding="utf-8"))
            predict_screen(pd.read_csv(args.screen), model, data_dir).to_csv(args.out, index=False)
            print(f"Wrote {args.out}", flush=True)
            return
        frozen = None
        if args.mode == "evaluate":
            path = ROOT / "src" / "weights" / "default.json"
            if sha256(path) != FROZEN_SHA:
                raise ValueError("Frozen default weights differ from f111dc2")
            frozen = OpalDefault.from_json(path)
        sources, hashes = load_studies(args.bench, data_dir, frozen)
        blocks = prepare_training(sources)
        versions = {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn_version}
        if args.mode == "fit":
            center, trees = fit_model(blocks)
            result = {
                "format": FORMAT, "versions": versions, "input_sha256": hashes,
                "training_studies": list(STUDIES), "features": DEFAULT_BUILTIN,
                "center": center.tolist(), "ensemble": trees.to_dict(),
            }
        else:
            logs, labs = [], {}
            for study, frame in sources.items():
                fold = {name: block for name, block in blocks.items() if name != study}
                center, trees = fit_model(fold)
                scores, overlap = evaluate_study(study, frame, frozen, center, trees, args.draws)
                logs.append(scores)
                labs[study] = {
                    "pairs": len(frame),
                    "k20_calibration_gene_overlap": overlap,
                    "mse_over_mid": {
                        k: dict(zip(METHODS, np.exp(scores[j].mean(axis=0))))
                        for j, k in enumerate(BUDGETS)
                    },
                }
                print(f"Scored development fold {study}", flush=True)
            result = {
                "format": FORMAT, "versions": versions, "input_sha256": hashes,
                "frozen_weights_sha256": FROZEN_SHA, "features": DEFAULT_BUILTIN,
                "draws_per_study_budget": args.draws, "budgets": list(BUDGETS),
                "max_training_pairs_per_study": MAX_TRAIN,
                "max_scored_pairs_per_draw": MAX_EVAL,
                "subset": "clean public development, one whole source held out per fold",
                "frozen_v2_overlaps_all_development_studies": sorted(set(STUDIES) & set(frozen.labs)),
                "summary": summarize(np.asarray(logs)), "per_study": labs,
            }
    if args.mode == "fit":
        output = json.dumps(result, separators=(",", ":"), allow_nan=False)
    else:
        output = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(output + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
