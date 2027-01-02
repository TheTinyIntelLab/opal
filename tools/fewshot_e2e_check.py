"""End-to-end check of the Opal v2 9-feature baseline (run from the repository root).
  python tools/fewshot_e2e_check.py --bench ../opal-bench [--calibration robust|classic] [--tukey on|off] [--dev-only] [--write-expected]
  (The baseline uses robust calibration and Tukey's bad-pair step by default.
   --calibration classic must reproduce the original-calibration numbers in tests/fixtures/expected_e2e_classic.json;
   --tukey off must reproduce the no-Tukey numbers in tests/fixtures/expected_e2e_tukey_off.json;
   the default expectation (tests/fixtures/expected_e2e.json) is DEV-ONLY (--dev-only: PARRISH21 LOLO), because SHEN26 is a spent holdout
   and the default was never scored on it.)
1) loads the PUBLIC 9-feature single-tree baseline weights (release-assets/fewshot/nine-feature-baseline.json; no pickle, no sklearn needed for inference),
2) predicts the fresh 2026 screen SHEN26 (opal-bench data/fresh) at k = 20 measured pairs (the 50 registered draws of #32-#39),
   with intervals and the strong-negative score,
3) retrains the baseline recipe (the one `opal train` implements) on the shipped opal-bench data with PARRISH21 held out and scores PARRISH21 at k = 20
   (reproduces the research LOLO value in final/clean_results, CLEAN arm),
4) compares every number with tests/fixtures/expected_e2e.json (relative tolerance 1e-6)."""
import argparse, hashlib, json, os, runpy, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); runpy.run_path(os.path.join(HERE, "tools", "use_checkout.py"))
from opal.fewshot import Opal, DepMapFeatures, PairPriors, DATA_DIR, TUKEY_C
FEWSHOT_WEIGHTS = os.path.join(HERE, "release-assets", "fewshot")
def mseed(*a): return int(hashlib.md5("|".join(map(str, a)).encode()).hexdigest()[:8], 16)
def rz(x): med = np.median(x); mad = np.median(np.abs(x - med)) * 1.4826; return (x - med) / max(mad, 1e-9)
def auroc(y, s):
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1; return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def score_unit(M, D, seedfn, k=20, draws=20, extras=False):
    lr = []; cov = []; covsn = []; au = []; aum = []
    sn = rz((D.y - D.ADD).values) <= -2
    for r in range(draws):
        rng = np.random.default_rng(seedfn(r)); ci = rng.choice(len(D), min(k, len(D)), replace=False); m = np.zeros(len(D), bool); m[ci] = True
        Dc, De = D[m], D[~m]; M.calibrate(Dc); p = M.predict(De)
        lr.append(np.log(np.mean((p - De.y.values) ** 2) / np.mean((De.MID.values - De.y.values) ** 2)))
        if extras:
            lo, hi = M.interval(De); c = (De.y.values >= lo) & (De.y.values <= hi); s = sn[~m]; cov.append(c.mean()); covsn.append(c[s].mean() if s.any() else np.nan)
            if 5 <= s.sum() <= len(s) - 5:
                au.append(auroc(s, M.strong_negative_score(De))); aum.append(auroc(s, -(De.MID.values - De.ADD.values)))
    out = dict(ratio_vs_MID=float(np.exp(np.mean(lr))))
    if extras: out.update(coverage=float(np.mean(cov)), coverage_strong_neg=float(np.nanmean(covsn)), auroc_strong_negative_score=float(np.mean(au)), auroc_MID=float(np.mean(aum)))
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", required=True); ap.add_argument("--write-expected", action="store_true"); ap.add_argument("--calibration", default="robust", choices=["robust", "classic"])
    ap.add_argument("--tukey", default="on", choices=["on", "off"]); ap.add_argument("--dev-only", action="store_true"); a = ap.parse_args()
    TK = TUKEY_C if a.tukey == "on" else None
    t0 = time.time(); res = {}
    M = Opal.from_json(os.path.join(FEWSHOT_WEIGHTS, "nine-feature-baseline.json"), calibration=a.calibration, tukey=TK); res["baseline_n_params"] = M.n_params()["total"]
    dm = DepMapFeatures.from_cache(); PP = PairPriors.load(DATA_DIR)
    T = None if a.dev_only else pd.read_csv(os.path.join(a.bench, "data", "fresh", "SHEN26.csv.gz"))
    for mode in (() if a.dev_only else ("registered_priors", "genome_wide_priors")):
        per = {}
        for u, D in T.groupby("unit"):
            D = D.reset_index(drop=True)
            pri = D.drop_duplicates("key").set_index("key")[["string", "para_id"]] if mode == "registered_priors" else PP.for_pairs(D.a, D.b)
            X = M.featurize(D[["lab", "unit", "key", "a", "b", "sa", "sb", "y"]], pri, depmap=dm)
            per[u] = score_unit(M, X, lambda r: mseed("conf32", u, 20, r), draws=50, extras=(mode == "registered_priors"))
        res[f"SHEN26_k20_{mode}"] = dict(per_unit=per, geo_ratio_vs_MID=float(np.exp(np.mean([np.log(v["ratio_vs_MID"]) for v in per.values()]))))
    # LOLO retrain on the shipped benchmark data (needs scikit-learn)
    sys.path.insert(0, a.bench); from opal_bench.data import load_pairs, load_priors
    P = load_pairs(os.path.join(a.bench, "data", "redistributable")); PR = load_priors(os.path.join(a.bench, "data", "redistributable")).set_index("key")
    L = "PARRISH21"; R = Opal("default", calibration=a.calibration, tukey=TK).train(P[P.lab != L][["lab", "key", "a", "b", "sa", "sb", "y"]], PR, depmap=dm)
    D = R.featurize(P[P.lab == L][["lab", "key", "a", "b", "sa", "sb", "y"]].reset_index(drop=True), PR, depmap=dm)
    res["PARRISH21_LOLO_k20"] = score_unit(R, D, lambda r: mseed(L, 20, "random", r))
    res["train_labs_LOLO"] = len(R.labs); res["wall_s"] = round(time.time() - t0, 1)
    exp_name = "expected_e2e_classic.json" if a.calibration == "classic" else ("expected_e2e.json" if a.tukey == "on" else "expected_e2e_tukey_off.json")
    if a.calibration == "robust" and a.tukey == "on" and not a.dev_only: raise SystemExit("default: run with --dev-only (SHEN26 is a spent holdout; no SHEN26 expectation exists)")
    exp_path = os.path.join(HERE, "tests", "fixtures", exp_name)
    if a.write_expected:
        json.dump(res, open(exp_path, "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0)
    E = json.load(open(exp_path)); bad = []
    def cmp(x, y, path):
        if isinstance(y, dict):
            for kk in y:
                if kk != "wall_s" and not (a.dev_only and kk.startswith("SHEN26")): cmp(x.get(kk), y[kk], path + "/" + kk)
        elif isinstance(y, (int, float)) and not np.isclose(x, y, rtol=1e-6, atol=1e-9): bad.append((path, x, y))
    cmp(res, E, ""); print(json.dumps(res, indent=1))
    print("E2E", "PASS" if not bad else f"FAIL {bad}")
    sys.exit(1 if bad else 0)
