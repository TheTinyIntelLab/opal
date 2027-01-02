#!/usr/bin/env python3
# Copyright (c) 2026 The Tiny Intelligence Lab
# SPDX-License-Identifier: GPL-3.0-only
"""Train Opal v2 weights with the research box's training recipe.

Trains the 7-member epistasis ensemble (3x LightGBM-L2 + 2x HistGradientBoosting +
2x LightGBM-ExtraTrees) and the 9-block hierarchical empirical-Bayes calibration prior
on the 16 open-licence clean16 labs, exports compact JSON for NumPy inference, and
checks that the export matches the fitted ensemble's predictions within 1e-8.
Training requires LightGBM, scikit-learn and the research training cache.

Usage:
  python tools/train_c8.py --cache PATH/TO/clean16_cache_84.pkl --out release-assets/fewshot/opal-fewshot.json

Expected cache format (pickle dict):
  {
    "labs": list[str],           # exact 16 open-licence labs
    "features_84": list[str],    # exact 84 feature names in model order
    "data": {
      lab: {
        "D": pandas.DataFrame    # columns: a, b, sa, sb, y, lo, hi, MID, ADD, par20, epi_std, + features_84
      }, ...
    }
  }

Definition of the epi_std training target (one row per pair, computed per lab over all rows
of that lab, i.e. train_df[train_df["lab"] == lab]):

    resid   = D["y"].to_numpy(dtype=np.float64) - D["MID"].to_numpy(dtype=np.float64)
    sd      = float(np.std(resid))
    epi_std = (resid / (sd if sd > 1e-8 else 1.0)).astype(np.float32)

MID is lo + 0.5 * hi, that is min(sa, sb) + 0.5 * max(sa, sb), as add_basic builds it in
src/fewshot.py. The divisor is the population standard deviation (np.std, ddof=0), guarded
against a degenerate lab, and the result is cast to float32. Standardising per lab is what
makes the target comparable across cohorts with different epistasis scales.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import time

if __name__ == "__main__":
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np

CRISPRI_LABS = {"HORLBECK18", "SPIDR25"}
RESTRICTED_LABS = {"DU17", "ABBVIE25", "KLINGBEIL24", "SCHEMATIC25", "HAN17", "PARPI25", "RAS+", "ChemoGenix"}
EXPECTED_CLEAN16 = sorted([
    "CHYMERA20", "DEDE20", "DIEHL21", "HARLE25", "HORLBECK18", "IN4MER24",
    "ITO21", "NAJM18", "PARRISH21", "SHEN17", "SLC25", "SPIDR25",
    "TANG22", "THOMPSON21", "WONG16", "ZHAO18",
])

ROBUST_TAU = [0.05, 0.2, 0.6, 2.0, 5.0]
ROBUST_S2 = [2.0 ** p for p in range(-5, 3)]
K0_GAIN_MULT = 0.25
K0_SD_CAP = 0.03
K0_DEPL_MARGIN = 0.40


def _z4(df) -> np.ndarray:
    lo = df["lo"].values.astype(np.float64)
    hi = df["hi"].values.astype(np.float64)
    return np.c_[np.ones(len(df), dtype=np.float64), lo, hi, lo * hi]


def _compact_lgb_node(node: dict):
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 9)
    return [
        int(node["split_feature"]),
        float(node["threshold"]),
        _compact_lgb_node(node["left_child"]),
        _compact_lgb_node(node["right_child"]),
    ]


def _export_lgb(model) -> list:
    dump = model.booster_.dump_model()
    return [_compact_lgb_node(t["tree_structure"]) for t in dump["tree_info"]]


def _export_hgbr(model) -> dict:
    trees = []
    for pred in model._predictors:
        nodes = pred[0].nodes
        trees.append(dict(
            feature=[int(n["feature_idx"]) for n in nodes],
            threshold=[float(n["num_threshold"]) for n in nodes],
            left=[int(n["left"]) for n in nodes],
            right=[int(n["right"]) for n in nodes],
            is_leaf=[int(n["is_leaf"]) for n in nodes],
            value=[round(float(n["value"]), 9) for n in nodes],
            missing_left=[int(n["missing_go_to_left"]) for n in nodes],
        ))
    return dict(
        baseline=round(float(np.asarray(model._baseline_prediction).flat[0]), 9),
        trees=trees,
    )


def _eval_compact_lgb(trees: list, X: np.ndarray) -> np.ndarray:
    out = np.zeros(X.shape[0], dtype=np.float64)

    def walk(node, mask):
        if not isinstance(node, list):
            out[mask] += float(node)
            return
        f, thr, l_child, r_child = node
        go_l = X[mask, f] <= thr
        if go_l.any():
            walk(l_child, mask[go_l])
        if (~go_l).any():
            walk(r_child, mask[~go_l])

    idx_all = np.arange(X.shape[0], dtype=np.int32)
    for tr in trees:
        walk(tr, idx_all)
    return out


def _eval_compact_hgbr(hgbr: dict, X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    out = np.full(n, float(hgbr["baseline"]), dtype=np.float64)
    rows = np.arange(n, dtype=np.int32)
    for tr in hgbr["trees"]:
        f = np.asarray(tr["feature"], dtype=np.int32)
        t = np.asarray(tr["threshold"], dtype=np.float64)
        l = np.asarray(tr["left"], dtype=np.int32)
        r = np.asarray(tr["right"], dtype=np.int32)
        il = np.asarray(tr["is_leaf"], dtype=np.int8)
        v = np.asarray(tr["value"], dtype=np.float64)
        ml = np.asarray(tr["missing_left"], dtype=np.int8)
        node = np.zeros(n, dtype=np.int32)
        for _ in range(64):
            leaf = il[node] != 0
            if leaf.all():
                break
            xv = X[rows, np.maximum(f[node], 0)]
            go_l = np.where(np.isnan(xv), ml[node] != 0, xv <= t[node])
            node = np.where(leaf, node, np.where(go_l, l[node], r[node]))
        out += v[node]
    return out


def _predict_artifact_raw(artifact: dict, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    out = np.zeros(X.shape[0], dtype=np.float64)
    for member in artifact["trees"]:
        w = float(member["weight"])
        if member["type"] == "hgbr":
            out += w * _eval_compact_hgbr(member["compact"], X)
        else:
            out += w * _eval_compact_lgb(member["compact"], X)
    return out


def _sample_balanced(lab_data: dict, sub_labs: list[str], n_per_lab: int = 2500, seed: int = 0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for lab in sub_labs:
        X = lab_data[lab]["X84"]
        y = lab_data[lab]["epi_std"]
        idx = rng.choice(len(X), size=n_per_lab, replace=len(X) < n_per_lab)
        Xs.append(X[idx])
        ys.append(y[idx])
    return np.vstack(Xs), np.concatenate(ys)


def fit_ens7(lab_data: dict, sub_labs: list[str], seed_offset: int = 0):
    import lightgbm as lgb
    from sklearn.ensemble import HistGradientBoostingRegressor

    ml2, mhgb, met = [], [], []
    for s in range(3):
        X, y = _sample_balanced(lab_data, sub_labs, 2500, seed=seed_offset + s)
        ml2.append(lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=80,
            subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=3.0, reg_lambda=15.0, random_state=42 + seed_offset + s,
            n_jobs=1, verbose=-1,
        ).fit(X, y))
    for s in range(2):
        X, y = _sample_balanced(lab_data, sub_labs, 2500, seed=100 + seed_offset + s)
        mhgb.append(HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=80,
            l2_regularization=10.0, max_features=0.45, random_state=142 + seed_offset + s,
        ).fit(X, y))
    for s in range(2):
        X, y = _sample_balanced(lab_data, sub_labs, 2500, seed=200 + seed_offset + s)
        met.append(lgb.LGBMRegressor(
            n_estimators=120, learning_rate=0.04, num_leaves=15, min_child_samples=80,
            extra_trees=True, subsample=0.75, subsample_freq=1, colsample_bytree=0.45,
            reg_alpha=3.0, reg_lambda=15.0, random_state=242 + seed_offset + s,
            n_jobs=1, verbose=-1,
        ).fit(X, y))
    return (ml2, mhgb, met)


def pred_ens7(ens, X: np.ndarray) -> np.ndarray:
    ml2, mhgb, met = ens
    p = (
        0.15 * sum(g.predict(X) for g in ml2)
        + 0.175 * sum(g.predict(X) for g in mhgb)
        + 0.10 * sum(g.predict(X) for g in met)
    )
    return p - float(np.mean(p))


def train_and_export(cache_path: str, out_path: str, seed_offset: int = 0) -> dict:
    t0 = time.time()
    with open(cache_path, "rb") as f:
        # Only unpickle the training cache downloaded from the official source.
        cache = pickle.load(f)

    clean_labs = sorted(cache["labs"])
    restricted = set(clean_labs) & RESTRICTED_LABS
    if restricted:
        raise ValueError(f"Restricted labs found: {sorted(restricted)}")
    if clean_labs != EXPECTED_CLEAN16:
        raise ValueError(f"Expected exact clean16 cohort, got {clean_labs}")
    feats_84 = list(cache["features_84"])
    if len(feats_84) != 84:
        raise ValueError(f"Expected 84 features, got {len(feats_84)}")

    lab_data = {}
    for lab in clean_labs:
        D = cache["data"][lab]["D"]
        lab_data[lab] = dict(
            X84=np.nan_to_num(D[feats_84].to_numpy(dtype=np.float32)),
            Z4=_z4(D),
            y=D["y"].values.astype(np.float64),
            mid=D["MID"].values.astype(np.float64),
            add=D["ADD"].values.astype(np.float64),
            lo=D["lo"].values.astype(np.float64),
            epi_std=D["epi_std"].values.astype(np.float32),
            para_frac=float(D["par20"].mean()),
        )

    print("1. Computing 4-fold internal OOF across clean16...", flush=True)
    oof = {}
    for grp in [clean_labs[i::4] for i in range(4)]:
        sub_tr = [l for l in clean_labs if l not in grp]
        ens = fit_ens7(lab_data, sub_tr, seed_offset=seed_offset)
        for l in grp:
            oof[l] = pred_ens7(ens, lab_data[l]["X84"])

    B_e, B_para_e, B_gen_e, B_cri_e, S2 = [], [], [], [], []
    for l in clean_labs:
        Z = np.c_[lab_data[l]["Z4"], oof[l]]
        y = lab_data[l]["y"]
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        B_e.append(b)
        S2.append(float(np.mean((y - Z @ b) ** 2)))
        if l in CRISPRI_LABS:
            B_cri_e.append(b)
        if lab_data[l]["para_frac"] >= 0.10:
            B_para_e.append(b)
        else:
            B_gen_e.append(b)

    B_e = np.array(B_e)
    mu_e = np.median(B_e, 0)
    para_mu_e = np.median(np.array(B_para_e), 0)
    gen_mu_e = np.median(np.array(B_gen_e), 0)
    cri_mu_e = (len(B_cri_e) * np.median(np.array(B_cri_e), 0) + mu_e) / (len(B_cri_e) + 1.0)
    alpha = float(max(mu_e[4], 0.05))
    s2med = float(np.median(S2))
    S_emp = np.cov(B_e.T) + 1e-6 * np.eye(5)
    S_iso = np.diag([0.06, 0.09, 0.10, 0.12, 0.05])

    B_m, B_para_m, B_gen_m, B_cri_m = [], [], [], []
    B_a2, B_m2, B_n2, B_a3, B_m3, B_n3 = [], [], [], [], [], []
    for l in clean_labs:
        ld = lab_data[l]
        y = ld["y"]
        e = oof[l]
        ones = np.ones(len(y), dtype=np.float64)
        Zm = np.c_[ld["Z4"], ld["mid"] + alpha * e]
        bm = np.linalg.lstsq(Zm, y, rcond=None)[0]
        B_m.append(bm)
        if l in CRISPRI_LABS:
            B_cri_m.append(bm)
        if ld["para_frac"] >= 0.10:
            B_para_m.append(bm)
        else:
            B_gen_m.append(bm)
        B_a2.append(np.linalg.lstsq(np.c_[ones, ld["add"]], y, rcond=None)[0])
        B_m2.append(np.linalg.lstsq(np.c_[ones, ld["mid"]], y, rcond=None)[0])
        B_n2.append(np.linalg.lstsq(np.c_[ones, ld["lo"]], y, rcond=None)[0])
        B_a3.append(np.linalg.lstsq(np.c_[ones, ld["add"], e], y, rcond=None)[0])
        B_m3.append(np.linalg.lstsq(np.c_[ones, ld["mid"], e], y, rcond=None)[0])
        B_n3.append(np.linalg.lstsq(np.c_[ones, ld["lo"], e], y, rcond=None)[0])

    B_m = np.array(B_m)
    mu_m = np.median(B_m, 0)
    para_mu_m = np.median(np.array(B_para_m), 0)
    gen_mu_m = np.median(np.array(B_gen_m), 0)
    cri_mu_m = (len(B_cri_m) * np.median(np.array(B_cri_m), 0) + mu_m) / (len(B_cri_m) + 1.0)
    S_m = np.cov(B_m.T) + 1e-6 * np.eye(5)

    print("2. Fitting final 7-member ensemble on all 16 clean labs...", flush=True)
    ml2, mhgb, met = fit_ens7(lab_data, clean_labs, seed_offset=seed_offset)

    trees_json = []
    for g in ml2:
        trees_json.append(dict(type="lgb_l2", weight=0.15, compact=_export_lgb(g)))
    for g in mhgb:
        trees_json.append(dict(type="hgbr", weight=0.175, compact=_export_hgbr(g)))
    for g in met:
        trees_json.append(dict(type="lgb_et", weight=0.10, compact=_export_lgb(g)))

    artifact = dict(
        format="opal_v2_cycle7_het_dof_bma_safek0_v1",
        model_id="C8_HYB15_CANON10_B5X8_SAFEK0_CLEAN16",
        license="GPL-3.0-only",
        training_labs=clean_labs,
        excluded_labs=["DU17"],
        features=feats_84,
        calibration=dict(
            fm_ko=0.15,
            fm_cri=0.10,
            p_low=0.10,
            w_base_iso=0.15,
            p_iso_formula="0.15 + 0.35 * exp(-n_tech)",
            k0_anchor="MID_sign_gated",
            k0_gain_mult=K0_GAIN_MULT,
            k0_sd_cap=K0_SD_CAP,
            k0_depl_margin=K0_DEPL_MARGIN,
            robust_tau=ROBUST_TAU,
            robust_s2=ROBUST_S2,
            huber_iters=2,
            huber_c=1.5,
            tukey_c=4.685,
            gene_prop_kappa=3.0,
            para_ramp_cap=0.15,
            crispri_b4_scale=0.60,
        ),
        state=dict(
            alpha=alpha,
            s2med=s2med,
            n_cri=len(B_cri_e),
            n_ko=len(clean_labs) - len(B_cri_e),
            mu_e=[float(x) for x in mu_e],
            para_mu_e=[float(x) for x in para_mu_e],
            gen_mu_e=[float(x) for x in gen_mu_e],
            cri_mu_e=[float(x) for x in cri_mu_e],
            S_emp=[[float(v) for v in row] for row in S_emp],
            S_iso=[[float(v) for v in row] for row in S_iso],
            mu_m=[float(x) for x in mu_m],
            para_mu_m=[float(x) for x in para_mu_m],
            gen_mu_m=[float(x) for x in gen_mu_m],
            cri_mu_m=[float(x) for x in cri_mu_m],
            S_m=[[float(v) for v in row] for row in S_m],
            mu_a2=[float(x) for x in np.median(np.array(B_a2), 0)],
            mu_m2=[float(x) for x in np.median(np.array(B_m2), 0)],
            mu_n2=[float(x) for x in np.median(np.array(B_n2), 0)],
            mu_a3=[float(x) for x in np.median(np.array(B_a3), 0)],
            mu_m3=[float(x) for x in np.median(np.array(B_m3), 0)],
            mu_n3=[float(x) for x in np.median(np.array(B_n3), 0)],
            S_2=[[0.08, 0.0], [0.0, 0.12]],
            S_3=[[0.08, 0.0, 0.0], [0.0, 0.12, 0.0], [0.0, 0.0, 0.08]],
        ),
        trees=trees_json,
    )

    X_test = np.vstack([lab_data[l]["X84"][:350] for l in clean_labs]).astype(np.float64)
    p_sk = (
        0.15 * sum(g.predict(X_test) for g in ml2)
        + 0.175 * sum(g.predict(X_test) for g in mhgb)
        + 0.10 * sum(g.predict(X_test) for g in met)
    )
    p_np = _predict_artifact_raw(artifact, X_test)
    max_diff = float(np.max(np.abs(p_sk - p_np)))
    if not max_diff < 1e-8:
        raise ValueError(f"Export prediction parity mismatch: {max_diff}")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw_bytes = json.dumps(artifact, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    sha = hashlib.sha256(raw_bytes).hexdigest()

    print(
        f"Exported {out_path} in {time.time() - t0:.1f}s: "
        f"{len(raw_bytes):,} bytes ({len(raw_bytes)/1024:.1f} KB), "
        f"gzip {len(gz_bytes):,} bytes ({len(gz_bytes)/1024:.1f} KB), "
        f"sha256={sha}, parity={max_diff:.3e}",
        flush=True,
    )
    return artifact


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train and export Opal v2 default weights (GPL-3.0-only).")
    ap.add_argument("--cache", required=True, help="Path to the official clean16_cache_84.pkl (16 open-licence labs).")
    ap.add_argument("--out", default="release-assets/fewshot/opal-fewshot.json", help="Output JSON weights path.")
    ap.add_argument("--seed-offset", type=int, default=0, help="Offset for the research training seeds (default: 0).")
    args = ap.parse_args(argv)
    train_and_export(args.cache, args.out, seed_offset=args.seed_offset)


if __name__ == "__main__":
    main()
