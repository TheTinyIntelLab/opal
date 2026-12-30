"""Opal v2 (few-shot): hierarchical empirical-Bayes calibration of pair-growth predictions from ~20 measured pairs.

Units: normalised scores (y/c, c = -(5th percentile of the screen's single-gene LFCs)). lo/hi = more/less negative single.
Pair model (per target line):  y ~ Zg @ b + gene propensity,   Zg = [1, lo, hi, lo*hi, gbm]
  gbm  = MID + HistGradientBoosting warm start trained on the training labs (features lo, hi, cross-lab atlas, STRING>=700, paralog>=20, paralog identity)
  b    ~ N(mu, tau * S): cross-lab prior = median / covariance of per-lab OLS coefficients over the training labs
  tau, noise multiplier: type-II maximum marginal likelihood on the k measured pairs (grids below)
  gene propensity: shrunk mean posterior residual per gene among the measured pairs (pseudo-count kappa; None = off)
Intervals: leave-one-out split-conformal on the measured pairs.
This file re-implements fewshot/fs_core.py + fs_models.py + opal_fs.py of the research code; tests/test_fewshot_equivalence.py checks it."""
import numpy as np, pandas as pd, pickle, json

class TreeEnsemble:
    """Pure-numpy predictor for an exported HistGradientBoostingRegressor (no sklearn needed at inference).
    Each tree: arrays feature, threshold, left, right, is_leaf, value, missing_left (sklearn semantics: x <= threshold -> left)."""
    def __init__(self, baseline, trees): self.baseline = float(baseline); self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in trees]
    @classmethod
    def from_sklearn(cls, g):
        trees = []
        for (pr,) in g._predictors:
            n = pr.nodes; trees.append(dict(feature=n["feature_idx"].astype(int).tolist(), threshold=n["num_threshold"].astype(float).tolist(),
                left=n["left"].astype(int).tolist(), right=n["right"].astype(int).tolist(), is_leaf=n["is_leaf"].astype(int).tolist(),
                value=n["value"].astype(float).tolist(), missing_left=n["missing_go_to_left"].astype(int).tolist()))
        return cls(np.ravel(g._baseline_prediction)[0], trees)
    def predict(self, X):
        X = np.asarray(X, float); out = np.full(len(X), self.baseline)
        for t in self.trees:
            node = np.zeros(len(X), int)
            for _ in range(64):
                leaf = t["is_leaf"][node].astype(bool)
                if leaf.all(): break
                x = X[np.arange(len(X)), t["feature"][node]]
                go_left = np.where(np.isnan(x), t["missing_left"][node].astype(bool), x <= t["threshold"][node])
                node = np.where(leaf, node, np.where(go_left, t["left"][node], t["right"][node]))
            out += t["value"][node]
        return out
    def n_params(self):
        sp = sum(int((1 - t["is_leaf"]).sum()) for t in self.trees); lv = sum(int(t["is_leaf"].sum()) for t in self.trees)
        return dict(trees=len(self.trees), splits=sp, leaves=lv, scalars=2 * sp + lv)
    def to_dict(self): return dict(baseline=self.baseline, trees=[{k: v.tolist() for k, v in t.items()} for t in self.trees])

def _Atlas(P):
    from .model import Atlas
    return Atlas(P)

TAU_GRID = (1, 3, 10, 30, 100, 300)
S2_GRID = (0.25, 0.5, 1, 2, 4)
GF = ["lo", "hi", "atl", "str7", "par20", "pid"]
DMF = ["dmcor", "dmlo", "dmhi", "dmce"]
GF_DEFAULT = ["lo", "hi", "str7", "par20", "pid"] + DMF      # atlas-free + DepMap (generality programme G1b, parsimony rule)
KAPPA_BY_K = {5: None, 10: None, 20: 3.0, 30: 3.0, 50: 3.0, 100: 3.0}   # chosen by inner LOLO on the 18 dev labs (frozen_recipe.json)
# Robust calibration (without the Tukey step) (C_HPBH; PREREG_CEILING / PREREG_DATAHUNT2): Bayesian model averaging over a wider (tau, noise) grid with a
# log-normal hyperprior on the noise multiplier (sd 1.5 log2 units), Huber IRLS on the measured pairs (c = 1.5 noise sd, 2 steps),
# Huber-clipped residuals in the gene-propensity term, kappa = 3 at every k. No learned parameters are added.
ROBUST_TAU = (0.3, 1, 3, 10, 30, 100, 300, 1000)
ROBUST_S2 = tuple(2.0 ** np.arange(-8, 3))
ROBUST_S2_HP = 1.5
ROBUST_HUBER = 1.5
ROBUST_KAPPA = 3.0
CALIBRATIONS = ("robust", "classic")   # "classic" = original behaviour (type-II ML over TAU_GRID x S2_GRID, KAPPA_BY_K)

def add_basic(D):
    D = D.copy()
    if "lo" not in D: D["lo"] = np.minimum(D.sa, D.sb); D["hi"] = np.maximum(D.sa, D.sb)
    D["MID"] = D.lo + 0.5 * D.hi
    return D

def prior_feats(D, priors_map):
    pr = priors_map.reindex(D.key.values)
    D["par20"] = (pr.para_id.fillna(0).values >= 20).astype(float); D["str7"] = (pr.string.fillna(0).values >= 700).astype(float)
    D["pid"] = pr.para_id.fillna(0).values / 100
    return D

def Zg(D): return np.c_[np.ones(len(D)), D.lo.values, D.hi.values, D.lo.values * D.hi.values, D.gbm.values]
def Z4(D): return np.c_[np.ones(len(D)), D.lo.values, D.hi.values, D.lo.values * D.hi.values]

PRESETS = {"default": dict(trees=25, leaves=7, feats=GF_DEFAULT, atlas=False),   # Opal v2 (default): atlas-free, DepMap features
           "compact": dict(trees=25, leaves=7, feats=GF, atlas=True),            # Opal v2 (compact)
           "full": dict(trees=200, leaves=15, feats=GF, atlas=True),             # Opal v2 (full): the model confirmed in #19-#31
           "prior_only": dict(trees=0, leaves=0, feats=[], atlas=False)}          # 15-scalar prior on Z4 = [1, lo, hi, lo*hi] (shrink study)             # Opal v2 (full): the model confirmed in #19-#31
# learning rate = min(0.3, 10/trees)
def _cfg(c): return dict(trees=c["trees"], leaves=c["leaves"], feats=c.get("feats", GF), atlas=c.get("atlas", True))

def _fit_gbm(P, seed=0, trees=200, leaves=15, feats=GF, atlas=True):
    from sklearn.ensemble import HistGradientBoostingRegressor
    S = pd.concat([d.sample(min(len(d), 4000), random_state=seed) for _, d in P.groupby("lab")])
    g = HistGradientBoostingRegressor(max_iter=trees, learning_rate=min(0.3, 10 / trees), max_leaf_nodes=leaves, min_samples_leaf=50, random_state=seed)
    return g.fit(S[feats].values, (S.y - S.MID).values)

def _add_dm(D, depmap):
    f = depmap.pair_features(D.a.values, D.b.values)
    for c in DMF: D[c] = f[c].values
    return D

def _rank01(x): return pd.Series(x).rank().values / len(x)

def gene_prop(Dc, rc, De, kappa):
    if kappa is None or not np.isfinite(kappa) or len(Dc) == 0: return np.zeros(len(De))
    s = pd.concat([pd.Series(rc, index=Dc.a.values), pd.Series(rc, index=Dc.b.values)]); g = s.groupby(level=0); u = g.sum() / (g.size() + kappa)
    return pd.Series(De.a.values).map(u).fillna(0).values + pd.Series(De.b.values).map(u).fillna(0).values

class OpalV2:
    """Train once on public screens (`train`), then per target line: `featurize` -> `calibrate(measured)` -> `predict` / `interval`.
    preset="default" (atlas-free warm start with DepMap features; 25 trees x 7 leaves; adopted by the generality-programme parsimony rule, dev + descriptive test),
    "compact" (25 x 7 with the cross-lab atlas) or "full" (200 x 15 with the atlas: the model confirmed in #19-#31).
    The default preset needs a DepMapFeatures object (opal_v2.depmap) at train and featurize time; it contains no screen data from other labs."""
    def __init__(self, preset="default", calibration="robust"):
        if calibration not in CALIBRATIONS: raise ValueError(f"calibration must be one of {CALIBRATIONS}")
        self.preset = preset; self.gbm_cfg = _cfg(PRESETS[preset]); self.calibration = calibration
    def _Z(self, D): return Z4(D) if self.gbm_cfg["trees"] == 0 else Zg(D)
    def train(self, P, priors_map, depmap=None, seed=0):
        """P: training pair table (lab, key, a, b, sa, sb, y). priors_map: DataFrame indexed by key with columns string, para_id.
        depmap: opal_v2.depmap.DepMapFeatures (required for preset "default"; optional for compact/full, where it enables interval(method="het"))."""
        cfg = self.gbm_cfg = _cfg(self.gbm_cfg)
        labs = sorted(P.lab.unique()); self.mode = "eb"
        if len(labs) < 4 and self.gbm_cfg["trees"] > 0:
            # Classic calibration: the 4-group out-of-fold warm start needs >= 4 training labs. With fewer (e.g. opal-bench task b, held-out genes
            # within one lab) fall back to a 4-coefficient least-squares rule [1, lo, hi, lo*hi] instead of raising.
            D = add_basic(P); self.b_fb = np.linalg.lstsq(Z4(D), D.y.values, rcond=None)[0]; self.mode = "fallback"
            self.labs = labs; self.atlas = None; self.gbm = None; self.scale = None; return self
        P = prior_feats(add_basic(P), priors_map).reset_index(drop=True)
        if any(f in DMF for f in cfg["feats"]) and depmap is None: raise ValueError("preset needs depmap=DepMapFeatures(...)")
        if depmap is not None: P = _add_dm(P, depmap)
        self.atlas = _Atlas(P) if cfg["atlas"] else None
        atl = np.zeros(len(P))
        if cfg["atlas"]:
            for l in labs:
                m = (P.lab == l).values; atl[m] = self.atlas.lookup(P.key.values[m], exclude=[l])
        P["atl"] = atl
        # out-of-fold warm start for the training labs (4 groups), full-data warm start for new targets
        gb = np.zeros(len(P))
        if cfg["trees"] > 0:
            for grp in [labs[i::4] for i in range(4)]:
                te = P.lab.isin(grp).values; gb[te] = P.MID.values[te] + _fit_gbm(P[~te], seed=seed, **cfg).predict(P.loc[te, cfg["feats"]].values)
        P["gbm"] = gb; self.gbm = _fit_gbm(P, seed=seed, **cfg) if cfg["trees"] > 0 else None; self.seed = int(seed)
        self.scale = None
        if depmap is not None and cfg["atlas"]:
            # heteroscedastic conformal scale model (G3 C_HET; passed its declared rule with the compact preset on dev; NOT with the default preset)
            S2 = pd.concat([d.sample(min(len(d), 4000), random_state=1) for _, d in P.groupby("lab")]); fs = GF + DMF
            from sklearn.ensemble import HistGradientBoostingRegressor
            self.scale = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=50, random_state=0).fit(S2[fs].values, np.abs(S2.y - S2.gbm).values)
            self.scale_floor = float(np.quantile(self.scale.predict(S2[fs].values), 0.05))
        B = []; S2 = []
        for l in labs:
            d = P[P.lab == l]; Z = self._Z(d); b = np.linalg.lstsq(Z, d.y.values, rcond=None)[0]; B.append(b); S2.append(np.mean((d.y.values - Z @ b) ** 2))
        B = np.array(B); self.B = B; self.mu = np.median(B, 0); self.S = np.cov(B.T) + 1e-6 * np.eye(B.shape[1]); self.s2med = float(np.median(S2)); self.labs = labs
        return self
    def featurize(self, D, priors_map, depmap=None):
        if getattr(self, "mode", "eb") == "fallback": return add_basic(D)
        cfg = self.gbm_cfg = _cfg(self.gbm_cfg)
        D = prior_feats(add_basic(D), priors_map)
        D["ADD"] = D.lo + D.hi
        if depmap is not None: D = _add_dm(D, depmap)
        elif any(f in DMF for f in cfg["feats"]): raise ValueError("preset needs depmap=DepMapFeatures(...)")
        D["atl"] = self.atlas.lookup(D.key.values) if cfg["atlas"] else 0.0
        D["gbm"] = D.MID.values + self.gbm.predict(D[cfg["feats"]].values) if self.gbm is not None else D.MID.values
        if getattr(self, "scale", None) is not None and "dmcor" in D:
            D["het_scale"] = np.maximum(self.scale.predict(D[GF + DMF].values), self.scale_floor)
        return D
    def _s2_hat(self, Dc, k0=5.0):
        r = Dc.y.values - self._Z(Dc) @ self.mu; return (np.sum(r ** 2) + k0 * self.s2med) / (len(Dc) + k0)
    def _fit(self, Dc):
        if getattr(self, "calibration", "classic") == "robust": return self._fit_robust(Dc)
        Z = self._Z(Dc); y = Dc.y.values; s2b = self._s2_hat(Dc); r = y - Z @ self.mu; ZSZ = Z @ self.S @ Z.T; best = None
        for t in TAU_GRID:
            for sm in S2_GRID:
                C = s2b * sm * np.eye(len(y)) + t * ZSZ; _, ld = np.linalg.slogdet(C); ll = -0.5 * (ld + r @ np.linalg.solve(C, r))
                if best is None or ll > best[0]: best = (ll, t, sm)
        _, t, sm = best; s2 = s2b * sm; Si = np.linalg.inv(t * self.S)
        A = Z.T @ Z / s2 + Si; b = np.linalg.solve(A, Z.T @ y / s2 + Si @ self.mu)
        self._s2used = s2
        return b, t, sm
    def _fit_bma(self, Z, y, s2b, Wi):
        """BMA over (ROBUST_TAU x ROBUST_S2) with per-pair noise inflation Wi (1 = full weight). Returns b, (tau, mult) of the mode, s2 at the mode."""
        mu = self.mu; S = self.S; r = y - Z @ mu; ZSZ = Z @ S @ Z.T; res = []
        for t in ROBUST_TAU:
            for sm in ROBUST_S2:
                C = s2b * sm * np.diag(Wi) + t * ZSZ; _, ld = np.linalg.slogdet(C); ll = -0.5 * (ld + r @ np.linalg.solve(C, r))
                ll += -0.5 * (np.log2(sm) / ROBUST_S2_HP) ** 2; res.append((ll, t, sm))
        lls = np.array([x[0] for x in res]); j = int(np.argmax(lls)); w = np.exp(lls - lls.max()); w /= w.sum()
        def post(t, sm):
            s2 = s2b * sm; Si = np.linalg.inv(t * S); Zw = Z / Wi[:, None]; A = Z.T @ Zw / s2 + Si
            return np.linalg.solve(A, Zw.T @ y / s2 + Si @ mu)
        b = sum(wi * post(t, sm) for wi, (_, t, sm) in zip(w, res) if wi > 1e-6)
        return b, res[j][1], res[j][2], s2b * res[j][2]
    def _fit_robust(self, Dc):
        Z = self._Z(Dc); y = Dc.y.values; s2b = self._s2_hat(Dc); Wi = np.ones(len(y))
        b, t, sm, s2u = self._fit_bma(Z, y, s2b, Wi)
        for _ in range(2):   # Huber IRLS: pairs with |residual| > c * noise sd get their noise variance inflated by |r| / (c sd)
            r = y - Z @ b; w = np.minimum(1.0, ROBUST_HUBER * np.sqrt(s2u) / np.maximum(np.abs(r), 1e-12)); Wi = 1.0 / w
            b, t, sm, s2u = self._fit_bma(Z, y, s2b, Wi)
        self._s2used = s2u
        return b, t, sm
    def _resid(self, Dc, b):
        rc = Dc.y.values - self._Z(Dc) @ b
        if getattr(self, "calibration", "classic") == "robust":
            c = ROBUST_HUBER * np.sqrt(self._s2used); rc = np.clip(rc, -c, c)
        return rc
    def calibrate(self, measured, kappa="auto", technology=None):
        """measured: featurized pairs of the target line with observed y (recommended k >= 20).
        k = 0 (empty table or None): zero-shot mode. predict() then returns MID, or MIN = min(sa, sb) when technology="CRISPRi"
        (rule TZ1: dev k=0 0.934x MID with no lab worse; confirmed on the PARPI25 CRISPRi holdout, MIN/MID 0.770).
        technology only affects k = 0. In fallback mode (< 4 training labs) predict() always returns the Z4 rule."""
        self.technology = technology
        if getattr(self, "mode", "eb") == "fallback":
            self.Dc = None; self.zero_shot = False; return self
        if measured is None or len(measured) == 0:
            self.Dc = None; self.zero_shot = True; return self
        self.zero_shot = False
        self.Dc = measured.copy(); k = len(measured)
        if kappa == "auto":
            self.kappa = ROBUST_KAPPA if getattr(self, "calibration", "classic") == "robust" else KAPPA_BY_K[min(KAPPA_BY_K, key=lambda kk: abs(kk - k))]
        else: self.kappa = kappa
        self.b, self.tau, self.s2mult = self._fit(self.Dc); self.rc = self._resid(self.Dc, self.b)
        return self
    def predict(self, D):
        if getattr(self, "mode", "eb") == "fallback": return Z4(add_basic(D)) @ self.b_fb
        if getattr(self, "zero_shot", False):
            return np.minimum(D.sa.values, D.sb.values).astype(float) if getattr(self, "technology", None) == "CRISPRi" else D.MID.values.copy()
        return self._Z(D) @ self.b + gene_prop(self.Dc, self.rc, D, self.kappa)
    def strong_negative_score(self, D):
        """Score in (0, 1]; higher = more likely a strong negative interaction (robust z of y - additive <= -2).
        Mean of the ranks of the model's and MID's predicted interaction (G3/G3b rank rule passed on dev, AUROC 0.749 vs MID 0.720;
        on the seen locked test 0.647 vs MID 0.658 - so MID ranking alone is an equally defensible choice)."""
        add = (D.lo + D.hi).values
        return (_rank01(-(self.predict(D) - add)) + _rank01(-(D.MID.values - add))) / 2
    def _predict_from(self, Dc, De):
        b, _, _ = self._fit(Dc); rc = self._resid(Dc, b); return self._Z(De) @ b + gene_prop(Dc, rc, De, self.kappa)
    def interval(self, D, alpha=0.1, method="conformal"):
        """LOO split-conformal (1-alpha) interval; locked-test coverage ~0.9 overall but low on strong negative interactions (~0.34).
        method="het" (compact/full presets trained with depmap only): normalised conformal with a learned scale; dev coverage 0.905 overall,
        0.52 on strong negatives (vs 0.42), width 1.15x (G3). It did not pass its rule with the default preset (G3b), so it is not offered there."""
        if getattr(self, "zero_shot", False): raise ValueError("intervals need k >= 2 measured pairs")
        het = method == "het"
        if het and (getattr(self, "scale", None) is None or "het_scale" not in D or "het_scale" not in self.Dc):
            raise ValueError("method='het' needs a compact/full model trained and featurized with depmap")
        Dc = self.Dc; loo = []
        for j in range(len(Dc)):
            m = np.ones(len(Dc), bool); m[j] = False; e = abs(Dc.y.values[j] - self._predict_from(Dc[m], Dc.iloc[[j]])[0])
            loo.append(e / Dc.het_scale.values[j] if het else e)
        q = float(np.sort(loo)[min(len(loo) - 1, int(np.ceil((len(loo) + 1) * (1 - alpha))) - 1)])
        p = self.predict(D); w = q * D.het_scale.values if het else q
        return p - w, p + w
    # ---------------- portable weights (JSON; no pickle, no sklearn at inference) ----------------
    def n_params(self):
        if getattr(self, "mode", "eb") == "fallback": return dict(prior=0, gbm=dict(trees=0, splits=0, leaves=0, scalars=0), total=4, atlas_entries=0)
        d = len(self.mu); prior = d + d * (d + 1) // 2 + 1
        g = self.gbm.n_params() if isinstance(self.gbm, TreeEnsemble) else (TreeEnsemble.from_sklearn(self.gbm).n_params() if self.gbm is not None else dict(trees=0, splits=0, leaves=0, scalars=0))
        return dict(prior=prior, gbm=g, total=prior + g["scalars"], atlas_entries=0 if self.atlas is None else int(len(getattr(self.atlas, "tab", getattr(self.atlas, "m", [])))))
    def to_json(self, path, meta=None):
        if self.atlas is not None: raise ValueError("JSON export is for atlas-free presets (default, prior_only); atlas presets carry screen data")
        g = self.gbm if (self.gbm is None or isinstance(self.gbm, TreeEnsemble)) else TreeEnsemble.from_sklearn(self.gbm)
        d = dict(format="opal-v2-weights/1", preset=self.preset, gbm_cfg=self.gbm_cfg, mu=list(map(float, self.mu)), S=np.asarray(self.S).tolist(), s2med=self.s2med,
                 labs=list(self.labs), gbm=None if g is None else g.to_dict(), n_params=self.n_params(), meta=meta or {})
        json.dump(d, open(path, "w"))
    @classmethod
    def from_json(cls, path, calibration="robust"):
        d = json.load(open(path)); o = cls(d["preset"], calibration=calibration); o.gbm_cfg = _cfg(d["gbm_cfg"]); o.mu = np.array(d["mu"]); o.S = np.array(d["S"]); o.s2med = float(d["s2med"])
        o.labs = d["labs"]; o.atlas = None; o.scale = None; o.gbm = None if d["gbm"] is None else TreeEnsemble(d["gbm"]["baseline"], d["gbm"]["trees"]); o.meta = d.get("meta", {}); return o
    def save(self, path):
        keys = ("preset", "gbm_cfg", "atlas", "gbm", "B", "mu", "S", "s2med", "labs", "scale", "scale_floor")
        pickle.dump({k: getattr(self, k) for k in keys if hasattr(self, k)}, open(path, "wb"))
    @classmethod
    def load(cls, path):
        d = pickle.load(open(path, "rb")); o = cls(d.get("preset", "full")); o.__dict__.update(d); o.gbm_cfg = _cfg(o.gbm_cfg)
        if "calibration" not in d: o.calibration = "robust"
        return o


class OpalV2Ensemble:
    """Optional seed ensemble: N OpalV2 models that differ ONLY in the warm-start random_state (each member is a full 496-parameter model).
    Every method mirrors OpalV2 and averages the members' predictions. k = 0 predictions are identical to a single model (MID / MIN rule).
    Xs = ens.featurize(screen, priors_map, depmap)   -> list of per-member feature tables (the gbm column differs per member)
    ens.calibrate([X[mask] for X in Xs]) ; ens.predict(Xs)"""
    def __init__(self, members): self.members = list(members)
    @classmethod
    def from_json(cls, paths, calibration="robust"): return cls([OpalV2.from_json(p, calibration=calibration) for p in paths])
    def featurize(self, D, priors_map, depmap=None): return [m.featurize(D, priors_map, depmap=depmap) for m in self.members]
    def calibrate(self, measured, kappa="auto", technology=None):
        if measured is None or (not isinstance(measured, list)): measured = [measured] * len(self.members)
        for m, Xc in zip(self.members, measured): m.calibrate(Xc, kappa=kappa, technology=technology)
        return self
    def predict(self, Xs):
        if not isinstance(Xs, list): Xs = [Xs] * len(self.members)
        if getattr(self.members[0], "zero_shot", False) or len(self.members) == 1: return self.members[0].predict(Xs[0])   # k = 0 rule: byte-identical to one model
        return np.mean([m.predict(X) for m, X in zip(self.members, Xs)], 0)
    def interval(self, Xs, alpha=0.1):
        """LOO split-conformal around the ensemble mean (same recipe as OpalV2.interval, conformal method only)."""
        m0 = self.members[0]
        if getattr(m0, "zero_shot", False): raise ValueError("intervals need k >= 2 measured pairs")
        n = len(m0.Dc); loo = []
        for j in range(n):
            keep = np.ones(n, bool); keep[j] = False
            p = np.mean([m._predict_from(m.Dc[keep], m.Dc.iloc[[j]])[0] for m in self.members]); loo.append(abs(m0.Dc.y.values[j] - p))
        q = float(np.sort(loo)[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]); p = self.predict(Xs); return p - q, p + q
    def n_params(self):
        per = [m.n_params()["total"] for m in self.members]; return dict(members=len(per), per_member=per, total=int(sum(per)))
