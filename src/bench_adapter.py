"""Run the rejected zero-shot candidate (opal.zeroshot_atlas) on every opal-bench task with nested leave-one-lab-out; writes preds.csv (+ decisions JSON, footprint).
python -m opal.bench_adapter --out preds.csv [--data DIR]"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, argparse, numpy as np, pandas as pd
from pathlib import Path
try: import resource
except ImportError: resource = None   # Unix-only; peak RSS is not reported without it
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "opal-bench"))
from opal_bench.data import load_pairs, load_priors, calibration_mask, gene_split_rows, gene_split_train_mask, K_FEWSHOT
from .zeroshot_atlas import (lab_stats, mse_alpha, alpha_star, lab_features, AlphaModel, select_alpha_model, Atlas, corr_features,
                    fit_corr, apply_corr, CORR_SETS, M_GRID, GATE)

def lab_w(D):
    return 1.0 / D.groupby("lab").key.transform("size").values

class ZeroShot:
    """Fit on training labs only. Gates (alpha-model, correction set) chosen by inner LOLO over those labs."""
    def fit(self, Ptr, F, PR):
        self.S = lab_stats(Ptr); self.F = F; labs = list(self.S.index)
        self.lam, self.lam_scores, self.inner_alpha = select_alpha_model(self.S, F)
        self.am = AlphaModel().fit(self.S, F, self.lam); self.atlas = Atlas(Ptr)
        a_tr = Ptr.lab.map(self.inner_alpha).values; e = Ptr.y.values - (Ptr.lo.values + a_tr * Ptr.hi.values)
        own = np.zeros(len(Ptr)); labv = Ptr.lab.values
        for l in labs:
            m = labv == l; own[m] = self.atlas.lookup(Ptr.key.values[m], exclude=(l,))
        X_own = corr_features(Ptr, PR, own); w = lab_w(Ptr); score = {k: [] for k in CORR_SETS}
        for j in labs:
            tr = labv != j; te = ~tr; atl_ij = np.zeros(tr.sum()); kv = Ptr.key.values[tr]; lv = labv[tr]
            for l in labs:
                if l == j: continue
                m = lv == l; atl_ij[m] = self.atlas.lookup(kv[m], exclude=(l, j))
            Xtr = X_own[tr].copy(); Xtr["atl"] = atl_ij; Xte = X_own[te]
            for k, cols in CORR_SETS.items():
                b = fit_corr(Xtr, e[tr], w[tr], cols); r = e[te] - apply_corr(Xte, b, cols)
                score[k].append(np.log(max(np.mean(r ** 2), 1e-12)))
        self.corr_scores = {k: float(np.mean(v)) for k, v in score.items()}
        best = min(self.corr_scores, key=self.corr_scores.get)
        self.corr = best if self.corr_scores[best] <= self.corr_scores["none"] - GATE else "none"
        self.cols = CORR_SETS[self.corr]; self.beta = fit_corr(X_own, e, w, self.cols)
        # few-shot pseudo-count m, inner LOLO on training labs' calibration pairs (anchor only)
        cal = Ptr.is_cal.values; ms = {}
        for m_ in M_GRID:
            ls = []
            for j in labs:
                cj = (labv == j) & cal; ej = (labv == j) & ~cal
                ac = float(alpha_star(lab_stats(Ptr[cj])).iloc[0]); az = self.inner_alpha[j]
                a = az if np.isinf(m_) else (K_FEWSHOT * ac + m_ * az) / (K_FEWSHOT + m_)
                ls.append(np.log(max(float(mse_alpha(lab_stats(Ptr[ej]), a).iloc[0]), 1e-12)))
            ms[m_] = float(np.mean(ls))
        bm = min(ms, key=ms.get); self.m = bm if ms[bm] <= ms[np.inf] - GATE else np.inf; self.m_scores = ms
        return self
    def alpha(self, lab):
        return float(self.am.predict(self.F.loc[[lab]])[0])
    def predict(self, D, PR, alpha=None):
        a = self.alpha(D.lab.iloc[0]) if alpha is None else alpha
        X = corr_features(D, PR, self.atlas.lookup(D.key.values))
        return D.lo.values + a * D.hi.values + apply_corr(X, self.beta, self.cols)
    def fewshot_alpha(self, Dcal, lab):
        az = self.alpha(lab)
        if np.isinf(self.m): return az
        ac = float(alpha_star(lab_stats(Dcal)).iloc[0]); return (K_FEWSHOT * ac + self.m * az) / (K_FEWSHOT + self.m)
    def n_params(self):
        return {"alpha_model": self.am.n_params(), "corrections": len(self.cols), "fewshot_m": 0 if np.isinf(self.m) else 1}

def lin5_X(D):
    lo, hi = D.lo.values, D.hi.values; return np.c_[np.ones(len(D)), lo, hi, lo + hi, lo * hi, np.abs(hi - lo)]

def inlab_anchor(kind, Ttr, Tev, a_zs):
    if kind == "zs": return Tev.lo.values + a_zs * Tev.hi.values, Ttr.lo.values + a_zs * Ttr.hi.values
    if kind == "alpha_inlab":
        a = float(alpha_star(lab_stats(Ttr)).iloc[0]); return Tev.lo.values + a * Tev.hi.values, Ttr.lo.values + a * Ttr.hi.values
    X = lin5_X(Ttr); w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(6), X.T @ Ttr.y.values); return lin5_X(Tev) @ w, X @ w

def task_b_lab_fold(P, L, f, zs, PR):
    T = P[gene_split_train_mask(P, L, f)]; te = P[(P.lab == L) & (P.fa == f) & (P.fb == f)]; a_zs = zs.alpha(L)
    atl = lambda D: zs.atlas.lookup(D.key.values)   # atlas from the other labs only (zs was fit without L)
    inner = [g for g in range(5) if g != f]; cand = {}
    for kind in ("zs", "alpha_inlab", "lin5"):
        for k, cols in CORR_SETS.items():
            se = 0.0; n = 0
            for g in inner:
                V = T[(T.fa == g) & (T.fb == g)]; Tg = T[(T.fa != g) & (T.fb != g)]
                if len(V) < 5 or len(Tg) < 50: continue
                pv, pt = inlab_anchor(kind, Tg, V, a_zs)
                b = fit_corr(corr_features(Tg, PR, atl(Tg)), Tg.y.values - pt, np.ones(len(Tg)), cols)
                r = V.y.values - pv - apply_corr(corr_features(V, PR, atl(V)), b, cols); se += (r ** 2).sum(); n += len(V)
            if n: cand[(kind, k)] = se / n
    if not cand: choice = ("zs", "none")
    else:   # stage 1: anchor (default zs) ; stage 2: correction set (default none); each needs >= GATE relative MSE gain
        anc = {k: cand[(k, "none")] for k in ("zs", "alpha_inlab", "lin5") if (k, "none") in cand}
        ka = min(anc, key=anc.get); ka = ka if anc[ka] <= anc.get("zs", np.inf) * (1 - GATE) else "zs"
        cs = {c: cand[(ka, c)] for c in CORR_SETS if (ka, c) in cand}; kc = min(cs, key=cs.get)
        kc = kc if cs[kc] <= cs["none"] * (1 - GATE) else "none"; choice = (ka, kc)
    pv, pt = inlab_anchor(choice[0], T, te, a_zs); cols = CORR_SETS[choice[1]]
    b = fit_corr(corr_features(T, PR, atl(T)), T.y.values - pt, np.ones(len(T)), cols)
    return te.key.values, pv + apply_corr(corr_features(te, PR, atl(te)), b, cols), choice

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--data"); ap.add_argument("--labs")
    a = ap.parse_args(argv); T0 = time.time(); C0 = time.process_time()
    output = a.out
    stem = output.stem if output.suffix.lower() == ".csv" else output.name
    decisions = output.with_name(f"{stem}_decisions.json")
    if output.resolve() == decisions.resolve() or (
            output.exists() and decisions.exists() and output.samefile(decisions)):
        ap.error("predictions and decisions must use distinct output files")
    P = load_pairs(a.data); PR = load_priors(a.data).set_index("key"); P["is_cal"] = calibration_mask(P); F = lab_features(P)
    labs = sorted(P.lab.unique()) if not a.labs else a.labs.split(","); rows = []; dec = {}
    G = gene_split_rows(P); blabs = set(G.lab)
    for L in labs:
        t = time.time(); Ptr = P[P.lab != L]; D = P[P.lab == L]
        zs = ZeroShot().fit(Ptr, F, PR); pa = zs.predict(D, PR)
        rows.append(pd.DataFrame({"task": "a", "lab": L, "key": D.key.values, "pred": pa}))
        rows.append(pd.DataFrame({"task": "c", "lab": L, "key": D.key.values, "pred": D.ADD.values - pa}))
        afs = zs.fewshot_alpha(D[D.is_cal], L); pfs = zs.predict(D, PR, alpha=afs)
        rows.append(pd.DataFrame({"task": "a_fs20", "lab": L, "key": D.key.values, "pred": pfs}))
        d = {"alpha_model_lambda": zs.lam, "alpha0": zs.am.a0, "alpha_target": zs.alpha(L), "alpha_fewshot": afs, "fewshot_m": zs.m,
             "corr_set": zs.corr, "beta": dict(zip(zs.cols, map(float, zs.beta))), "corr_scores": zs.corr_scores,
             "lam_scores": {str(k): v for k, v in zs.lam_scores.items()}, "n_params": zs.n_params()}
        if L in blabs:
            d["task_b"] = {}
            for f in sorted(G[G.lab == L].fold.unique()):
                k, p, ch = task_b_lab_fold(P, L, f, zs, PR); rows.append(pd.DataFrame({"task": "b", "lab": L, "key": k, "pred": p})); d["task_b"][int(f)] = list(ch)
        d["cpu_s"] = round(time.time() - t, 1); dec[L] = d
        print(L, {k: d[k] for k in ("alpha_model_lambda", "alpha0", "alpha_target", "fewshot_m", "corr_set")}, d.get("task_b"), d["cpu_s"], "s", flush=True)
    out = pd.concat(rows, ignore_index=True); out.to_csv(output, index=False)
    foot = {"wall_s": round(time.time() - T0, 1), "cpu_s": round(time.process_time() - C0, 1),
            "peak_rss_mb": None if resource is None else round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), "threads": 1}
    with decisions.open("w", encoding="utf-8") as handle:
        json.dump({"decisions": dec, "footprint": foot}, handle, indent=1, default=str)
    print(foot)

if __name__ == "__main__":
    main()
