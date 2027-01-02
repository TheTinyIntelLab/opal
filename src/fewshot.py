"""Opal v2 (few-shot): hierarchical empirical-Bayes calibration of pair-growth predictions from ~20 measured pairs.

Units: normalised scores (y/c, c = -(5th percentile of the screen's single-gene LFCs)). lo/hi = more/less negative single.
Pair model (per target line):  y ~ Zg @ b + gene propensity,   Zg = [1, lo, hi, lo*hi, gbm]
  gbm  = MID + HistGradientBoosting warm start trained on the training labs (features lo, hi, cross-lab atlas, STRING>=700, paralog>=20, paralog identity)
  b    ~ N(mu, tau * S): cross-lab prior = median / covariance of per-lab OLS coefficients over the training labs
  tau, noise multiplier: type-II maximum marginal likelihood on the k measured pairs (grids below)
  gene propensity: shrunk mean posterior residual per gene among the measured pairs (pseudo-count kappa; None = off)
Intervals: leave-one-out split-conformal on the measured pairs.
This file re-implements fewshot/fs_core.py + fs_models.py + opal_fs.py of the research code (the equivalence check against that code is not in this repository).

Loading release-assets/fewshot/opal-fewshot.json with Opal.from_json returns an OpalFewShot, a 7-member ensemble over 84
open-licence pair features with a 9-block robust Bayesian model averaging calibrator and NumPy inference. The pair model above
describes the trainable 9-feature baseline (release-assets/fewshot/nine-feature-baseline.json, 496 learned parameters), which
also offers the classic, no-Tukey and CRISPRi-centre options. No weights ship inside the package; pass a path."""
import numpy as np, pandas as pd, pickle, json
from . import BUILD_ID, DATA_DIR
from .depmap import DepMapFeatures
from .priors import PairPriors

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
    from .zeroshot_atlas import Atlas
    return Atlas(P)

TAU_GRID = (1, 3, 10, 30, 100, 300)
S2_GRID = (0.25, 0.5, 1, 2, 4)
GF = ["lo", "hi", "atl", "str7", "par20", "pid"]
DMF = ["dmcor", "dmlo", "dmhi", "dmce"]
GF_DEFAULT = ["lo", "hi", "str7", "par20", "pid"] + DMF      # atlas-free + DepMap (generality programme G1b, parsimony rule)
KAPPA_BY_K = {5: None, 10: None, 20: 3.0, 30: 3.0, 50: 3.0, 100: 3.0}   # chosen by inner LOLO on the 18 dev labs (frozen_recipe.json)
# Robust calibration (C_HPBH; PREREG_CEILING / PREREG_DATAHUNT2): Bayesian model averaging over a wider (tau, noise) grid with a
# log-normal hyperprior on the noise multiplier (sd 1.5 log2 units), Huber IRLS on the measured pairs (c = 1.5 noise sd, 2 steps),
# Huber-clipped residuals in the gene-propensity term, kappa = 3 at every k. No learned parameters are added.
ROBUST_TAU = (0.3, 1, 3, 10, 30, 100, 300, 1000)
ROBUST_S2 = tuple(2.0 ** np.arange(-8, 3))
ROBUST_S2_HP = 1.5
ROBUST_HUBER = 1.5
ROBUST_KAPPA = 3.0
# Tukey bad-pair step (round 2, PREREG_R2E / R2G): one redescending Tukey-biweight re-weighting after the Huber steps (c = 4.685 x fitted noise sd,
# weight floor 1e-4, BMA re-fit), and pairs with weight <= 0.01 are left out of the gene-propensity residuals. ON by default in the robust
# calibration (tukey=None turns it off = exact robust calibration without the step). +0 learned parameters. Dev: clean 0.9993x without the step, 10% gross-corrupted pairs 0.953x (17/17 labs).
TUKEY_C = 4.685
# OPT-IN, OFF by default: CRISPRi technology-pooled prior centre (round-2 B3). DEV CANDIDATE, UNCONFIRMED, n = 3 dev labs (PARPI25 holdout spent).
# For technology="CRISPRi" lines only, the prior centre mu is replaced by (n_g * median(CRISPRi training-lab coefficient rows) + 1 * mu) / (n_g + 1),
# stored in the weights as crispri_mu (5 numbers, derived from the redistributable CRISPRi training labs only: HORLBECK18, SPIDR25).
CRISPRI_KAPPA = 1.0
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

PRESETS = {"default": dict(trees=25, leaves=7, feats=GF_DEFAULT, atlas=False),   # atlas-free, DepMap features; a preset name, not a default model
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

class Opal:
    """Train once on public screens (`train`), then per target line: `featurize` -> `calibrate(measured)` -> `predict` / `interval`.
    preset="default" (atlas-free warm start with DepMap features; 25 trees x 7 leaves; adopted by the generality-programme parsimony rule, dev + descriptive test),
    "compact" (25 x 7 with the cross-lab atlas) or "full" (200 x 15 with the atlas: the model confirmed in #19-#31).
    "default" names one of those four feature presets. It is not a default model: no model in this release is a default. The string is fixed by the
    weights format and by the hash-locked reference implementation in tests/fixtures, so renaming it would break published artifacts.
    The default preset needs a DepMapFeatures object (opal.depmap) at train and featurize time; it contains no screen data from other labs."""
    def __init__(self, preset="default", calibration="robust", tukey=TUKEY_C, crispri_centre=False):
        """tukey: Tukey-biweight constant for the bad-pair step (robust calibration only; None = off = exact robust calibration without the step).
        crispri_centre: opt-in DEV CANDIDATE (unconfirmed, n = 3 dev labs): technology-pooled prior centre for technology="CRISPRi" lines."""
        if calibration not in CALIBRATIONS: raise ValueError(f"calibration must be one of {CALIBRATIONS}")
        self.preset = preset; self.gbm_cfg = _cfg(PRESETS[preset]); self.calibration = calibration
        self.tukey = tukey if tukey else None; self.crispri_centre = bool(crispri_centre)
    def _Z(self, D): return Z4(D) if self.gbm_cfg["trees"] == 0 else Zg(D)
    def train(self, P, priors_map, depmap=None, seed=0):
        """P: training pair table (lab, key, a, b, sa, sb, y). priors_map: DataFrame indexed by key with columns string, para_id.
        depmap: opal.depmap.DepMapFeatures (required for preset "default"; optional for compact/full, where it enables interval(method="het"))."""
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
    def _mu_now(self):
        """prior centre in use: crispri_mu for CRISPRi lines when the opt-in flag is set, else the cross-lab mu"""
        if getattr(self, "crispri_centre", False) and getattr(self, "technology", None) == "CRISPRi":
            if getattr(self, "crispri_mu", None) is None: raise ValueError("crispri_centre=True needs weights with crispri_mu (set_crispri_centre or a weights JSON that has it)")
            return np.asarray(self.crispri_mu, float)
        return self.mu
    def set_crispri_centre(self, crispri_labs=("HORLBECK18", "SPIDR25", "DU17", "PARPI25"), kappa=CRISPRI_KAPPA):
        """derive crispri_mu from the per-lab coefficient rows B of the CRISPRi labs present in the training set (needs a trained model)."""
        ix = [i for i, l in enumerate(self.labs) if l in crispri_labs]
        if not ix: raise ValueError("no CRISPRi training labs")
        self.crispri_mu = (len(ix) * np.median(np.asarray(self.B)[ix], 0) + kappa * self.mu) / (len(ix) + kappa); self.crispri_labs = [self.labs[i] for i in ix]; return self
    def _s2_hat(self, Dc, k0=5.0):
        r = Dc.y.values - self._Z(Dc) @ self._mu_now(); return (np.sum(r ** 2) + k0 * self.s2med) / (len(Dc) + k0)
    def _fit(self, Dc):
        if getattr(self, "calibration", "classic") == "robust": return self._fit_robust(Dc)
        mu = self._mu_now(); Z = self._Z(Dc); y = Dc.y.values; s2b = self._s2_hat(Dc); r = y - Z @ mu; ZSZ = Z @ self.S @ Z.T; best = None
        for t in TAU_GRID:
            for sm in S2_GRID:
                C = s2b * sm * np.eye(len(y)) + t * ZSZ; _, ld = np.linalg.slogdet(C); ll = -0.5 * (ld + r @ np.linalg.solve(C, r))
                if best is None or ll > best[0]: best = (ll, t, sm)
        _, t, sm = best; s2 = s2b * sm; Si = np.linalg.inv(t * self.S)
        A = Z.T @ Z / s2 + Si; b = np.linalg.solve(A, Z.T @ y / s2 + Si @ mu)
        self._s2used = s2
        return b, t, sm
    def _fit_bma(self, Z, y, s2b, Wi):
        """BMA over (ROBUST_TAU x ROBUST_S2) with per-pair noise inflation Wi (1 = full weight). Returns b, (tau, mult) of the mode, s2 at the mode."""
        mu = self._mu_now(); S = self.S; r = y - Z @ mu; ZSZ = Z @ S @ Z.T; res = []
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
        self._tkw = None
        if getattr(self, "tukey", None):   # bad-pair step: one Tukey-biweight re-weighting, then BMA re-fit
            r = y - Z @ b; u = r / (self.tukey * np.sqrt(s2u)); w = np.maximum(np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0), 1e-4)
            b, t, sm, s2u = self._fit_bma(Z, y, s2b, 1.0 / w); self._tkw = w
        self._s2used = s2u
        return b, t, sm
    def _resid(self, Dc, b):
        rc = Dc.y.values - self._Z(Dc) @ b
        if getattr(self, "calibration", "classic") == "robust":
            c = ROBUST_HUBER * np.sqrt(self._s2used); rc = np.clip(rc, -c, c)
            if getattr(self, "_tkw", None) is not None: rc = rc * (self._tkw > 0.01)   # rejected pairs do not feed the gene-propensity term
        return rc
    def calibrate(self, measured, kappa="auto", technology=None):
        """measured: featurized pairs of the target line with observed y (recommended k >= 20).
        k = 0 (empty table or None): zero-shot mode. predict() then returns MID, or MIN = min(sa, sb) when technology="CRISPRi"
        (rule TZ1: dev k=0 0.934x MID with no lab worse; confirmed on the PARPI25 CRISPRi holdout, MIN/MID 0.770).
        technology affects k = 0 and, only with the opt-in crispri_centre flag, the k > 0 prior centre. In fallback mode (< 4 training labs) predict() always returns the Z4 rule."""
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
        Dc = getattr(self, "Dc", None)
        if Dc is None or len(Dc) < 2: raise ValueError("intervals need k >= 2 measured pairs")
        het = method == "het"
        if het and (getattr(self, "scale", None) is None or "het_scale" not in D or "het_scale" not in self.Dc):
            raise ValueError("method='het' needs a compact/full model trained and featurized with depmap")
        loo = []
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
        if getattr(self, "mode", "eb") == "fallback":
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(dict(format="opal-v2-weights/1", mode="fallback", preset=self.preset,
                               b_fb=self.b_fb.tolist(), labs=list(self.labs), meta=meta or {}), handle)
            return
        g = self.gbm if (self.gbm is None or isinstance(self.gbm, TreeEnsemble)) else TreeEnsemble.from_sklearn(self.gbm)
        d = dict(format="opal-v2-weights/1", preset=self.preset, gbm_cfg=self.gbm_cfg, mu=list(map(float, self.mu)), S=np.asarray(self.S).tolist(), s2med=self.s2med,
                 labs=list(self.labs), gbm=None if g is None else g.to_dict(), n_params=self.n_params(), meta=meta or {})
        if getattr(self, "crispri_mu", None) is not None: d["crispri_mu"] = list(map(float, self.crispri_mu)); d["crispri_labs"] = list(self.crispri_labs)
        json.dump(d, open(path, "w"))
    @classmethod
    def from_json(cls, path, calibration="robust", tukey=TUKEY_C, crispri_centre=False):
        """Load a weights file. Opal-FewShot (format DEFAULT_FORMAT) gives an OpalFewShot; the 9-feature single-tree baseline files give an Opal."""
        d = json.load(open(path))
        if d.get("format") == DEFAULT_FORMAT:
            if calibration != "robust" or crispri_centre: raise ValueError("Opal-FewShot always uses the robust calibration and takes the CRISPRi centre from technology=\"CRISPRi\"; use nine-feature-baseline.json for calibration=\"classic\" or crispri_centre")
            if tukey != TUKEY_C: raise ValueError("Opal-FewShot always uses the Tukey step (tukey=4.685); use nine-feature-baseline.json for tukey=None")
            return OpalFewShot.from_dict(d)
        o = cls(d["preset"], calibration=calibration, tukey=tukey, crispri_centre=crispri_centre)
        if d.get("mode") == "fallback":
            o.mode = "fallback"
            o.b_fb = np.asarray(d["b_fb"], dtype=float)
            o.labs = d["labs"]
            o.meta = d.get("meta", {})
            o.atlas = o.gbm = o.scale = None
            return o
        o.crispri_mu = np.array(d["crispri_mu"]) if "crispri_mu" in d else None; o.crispri_labs = d.get("crispri_labs"); o.gbm_cfg = _cfg(d["gbm_cfg"]); o.mu = np.array(d["mu"]); o.S = np.array(d["S"]); o.s2med = float(d["s2med"])
        o.labs = d["labs"]; o.atlas = None; o.scale = None; o.gbm = None if d["gbm"] is None else TreeEnsemble(d["gbm"]["baseline"], d["gbm"]["trees"]); o.meta = d.get("meta", {}); return o
    def save(self, path):
        keys = ("preset", "gbm_cfg", "atlas", "gbm", "B", "mu", "S", "s2med", "labs", "scale", "scale_floor", "crispri_mu", "crispri_labs", "mode", "b_fb")
        pickle.dump({k: getattr(self, k) for k in keys if hasattr(self, k)}, open(path, "wb"))
    @classmethod
    def load(cls, path):
        d = pickle.load(open(path, "rb")); o = cls(d.get("preset", "full")); o.__dict__.update(d); o.gbm_cfg = _cfg(o.gbm_cfg)
        if "calibration" not in d: o.calibration = "robust"
        if "tukey" not in d: o.tukey = TUKEY_C
        if "crispri_centre" not in d: o.crispri_centre = False
        return o


class OpalEnsemble:
    """Optional seed ensemble: N Opal models that differ ONLY in the warm-start random_state (each member is a full 496-parameter model).
    Every method mirrors Opal and averages the members' predictions. k = 0 predictions are identical to a single model (MID / MIN rule).
    Xs = ens.featurize(screen, priors_map, depmap)   -> list of per-member feature tables (the gbm column differs per member)
    ens.calibrate([X[mask] for X in Xs]) ; ens.predict(Xs)"""
    def __init__(self, members): self.members = list(members)
    @classmethod
    def from_json(cls, paths, calibration="robust", tukey=TUKEY_C, crispri_centre=False):
        return cls([Opal.from_json(p, calibration=calibration, tukey=tukey, crispri_centre=crispri_centre) for p in paths])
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
        """LOO split-conformal around the ensemble mean (same recipe as Opal.interval, conformal method only)."""
        m0 = self.members[0]
        if getattr(m0, "zero_shot", False): raise ValueError("intervals need k >= 2 measured pairs")
        n = len(m0.Dc); loo = []
        for j in range(n):
            keep = np.ones(n, bool); keep[j] = False
            p = np.mean([m._predict_from(m.Dc[keep], m.Dc.iloc[[j]])[0] for m in self.members]); loo.append(abs(m0.Dc.y.values[j] - p))
        q = float(np.sort(loo)[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]); p = self.predict(Xs); return p - q, p + q
    def n_params(self):
        per = [m.n_params()["total"] for m in self.members]; return dict(members=len(per), per_member=per, total=int(sum(per)))


# =====================================================================================================================
# Opal v2 default weights: 7-member tree ensemble (three families) over 84 open-licence pair features + a 9-block heterogeneous-DOF Bayesian-model-averaged
# calibrator. Pure numpy (no scikit-learn / LightGBM at inference). tests/test_fewshot.py checks it against the frozen reference outputs
# (tests/fixtures/parity_fixture.json) to < 1e-8.
# =====================================================================================================================
DEFAULT_FORMAT = "opal_v2_cycle7_het_dof_bma_safek0_v1"      # format string stored in the shipped weights file
DEFAULT_TAU = (0.05, 0.2, 0.6, 2.0, 5.0)
DEFAULT_S2 = tuple(2.0 ** i for i in range(-5, 3))
DEFAULT_BUILTIN = ["lo", "hi", "str7", "par20", "pid", "dmcor", "dmlo", "dmhi", "dmce", "dm_gls", "dm_abs_gls", "dm_skew_lo", "dm_q05_sum", "dm_min_lo", "dm_kurt_hi", "dm_emb_cos", "dm_cond_tail"]
# the 67 optional external open-licence features; a column that is not supplied is filled with 0.0 (tools/build_open_priors.py builds 12 of them)
EXTERNAL_FEATURES = ["str_comb", "str_exp", "str_db", "react_jacc", "react_inv_sz", "corum_any", "para_inv_fam", "para_closest", "para_min_id", "str_aa", "str_2hop_jacc",
                     "go_bp_ic", "go_cc_ic", "go_mf_ic", "str_deg_lo", "str_deg_hi", "path_emb_cos", "str_emb_cos", "bg_phys_cnt", "bg_phys_ltp",
                     "bg_phys_aa", "bg_phys_deg_lo", "yeast_neg_gi", "gn_loeuf_lo", "gn_loeuf_hi", "gn_pli_sum", "gn_mis_lo", "gn_mis_hi", "ipr_jacc",
                     "ipr_ic", "pfam_ic", "subcell_jacc", "sh_ppi_n_ess05", "sh_ppi_sum_neg", "sh_ppi_n_ess08", "sh_ppi_ess_jacc", "sh_ppi_min_dep",
                     "sh_ppi_mean_dep", "un_ppi_mean_dep", "diff_p2_cos", "diff_p2", "diff_ppr_cos", "diff_ppr", "comb_spec_cos", "dm_abs_pcor",
                     "dm_pcor_05", "dm_pcor_20", "dm_w40", "dm_w15", "dm_clr_w15", "dm_clr_pos", "genept_wcos", "genept_cos", "gf_cos", "scgpt_cos",
                     "wikipw_ic", "wikipw_jacc", "tft_ic", "hallmark_ic", "same_band", "same_arm", "expr_coexp", "expr_dep_buf_max",
                     "expr_dep_buf_mean", "expr_lo", "expr_hi", "expr_abs_diff"]
_D_TAU = np.array(DEFAULT_TAU, dtype=float); _D_S2 = np.array(DEFAULT_S2, dtype=float)
_GRID_TAU = np.repeat(_D_TAU, len(_D_S2)); _GRID_SM = np.tile(_D_S2, len(_D_TAU))
_GRID_SM_OVER_TAU = _GRID_SM / _GRID_TAU; _GRID_LOG_TAU = np.log(_GRID_TAU); _GRID_HP = -0.5 * (np.log2(_GRID_SM) / ROBUST_S2_HP) ** 2
K0_GAIN_MULT = 0.25; K0_SD_CAP = 0.03; K0_DEPL_MARGIN = 0.40

def _eval_lgb_tree(node, X):
    """One compact LightGBM tree: [feature index, threshold, left, right] or a float leaf (x <= threshold goes left)."""
    if not isinstance(node, list): return np.full(len(X), float(node), dtype=np.float64)
    feat, thresh, left, right = node; go_left = X[:, feat] <= thresh; out = np.empty(len(X), dtype=np.float64)
    if np.any(go_left): out[go_left] = _eval_lgb_tree(left, X[go_left])
    if np.any(~go_left): out[~go_left] = _eval_lgb_tree(right, X[~go_left])
    return out

def default_predict_epistasis(art, X, *, center=True):
    """Score the rows of X in artifact feature order, subtracting the screen-wide mean by default."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(art["features"]): raise ValueError(f"expected X of shape (N, {len(art['features'])}), got {X.shape}")
    out = np.zeros(len(X), dtype=np.float64)
    for m in art["trees"]:
        if m["type"] == "hgbr": p = TreeEnsemble(m["compact"]["baseline"], m["compact"]["trees"]).predict(X)
        elif m["type"] in ("lgb_l2", "lgb_et"):
            p = np.zeros(len(X), dtype=np.float64)
            for tr in m["compact"]: p += _eval_lgb_tree(tr, X)
        else: raise ValueError(f"unknown tree type {m['type']!r}")
        out += float(m["weight"]) * p
    if center and out.size:
        out -= out.mean()
    return out

def _prep_S(S): S = np.asarray(S, dtype=np.float64); return (S, np.linalg.inv(S), float(np.linalg.slogdet(S)[1]))

def default_state(art):
    """Unpack art["state"] and art["calibration"] into the arrays the calibrator uses."""
    s = art["state"]; cal = art["calibration"]; v = lambda k: np.array(s[k], dtype=np.float64)
    return dict(alpha=float(s["alpha"]), s2med=float(s["s2med"]), n_cri=int(s["n_cri"]), n_ko=int(s["n_ko"]), mu_e=v("mu_e"), para_mu_e=v("para_mu_e"), gen_mu_e=v("gen_mu_e"),
                cri_mu_e=v("cri_mu_e"), S_emp=_prep_S(s["S_emp"]), S_iso=_prep_S(s["S_iso"]), mu_m=v("mu_m"), para_mu_m=v("para_mu_m"), gen_mu_m=v("gen_mu_m"), cri_mu_m=v("cri_mu_m"),
                S_m=_prep_S(s["S_m"]), mu_a2=v("mu_a2"), mu_m2=v("mu_m2"), mu_n2=v("mu_n2"), mu_a3=v("mu_a3"), mu_m3=v("mu_m3"), mu_n3=v("mu_n3"), S_2=_prep_S(s["S_2"]), S_3=_prep_S(s["S_3"]),
                fm_ko=float(cal["fm_ko"]), fm_cri=float(cal["fm_cri"]), p_low=float(cal["p_low"]), k0_gain_mult=float(cal.get("k0_gain_mult", K0_GAIN_MULT)),
                k0_sd_cap=float(cal.get("k0_sd_cap", K0_SD_CAP)), k0_depl_margin=float(cal.get("k0_depl_margin", K0_DEPL_MARGIN)))

def default_gene_propensity(g1c, g2c, rc, g1e, g2e, kappa=ROBUST_KAPPA):
    """Shrunken mean calibration residual of each gene (sum / (count + kappa)), added for both genes of every evaluated pair."""
    if len(rc) == 0: return np.zeros(len(g1e), dtype=np.float64)
    sums = {}; cnts = {}
    for a, b, r in zip(g1c, g2c, rc):
        for g in (a, b): sums[g] = sums.get(g, 0.0) + float(r); cnts[g] = cnts.get(g, 0) + 1
    eff = {g: sums[g] / (cnts[g] + kappa) for g in sums}
    return np.array([eff.get(a, 0.0) + eff.get(b, 0.0) for a, b in zip(g1e, g2e)], dtype=np.float64)

def _default_bma(blocks, y, s2b, Wi):
    """Exact marginal-likelihood model averaging over the 5 x 8 (tau, noise) grid and every prior component of every design block. Returns per-block coefficients, the noise level at the mode, and the fit."""
    k = len(y); inv_w = 1.0 / Wi; ld_W = float(np.sum(np.log(Wi))); s2_vec = s2b * _GRID_SM; log_s2 = np.log(s2_vec); coeff = s2b * _GRID_SM_OVER_TAU
    cache = []; flat_max = -np.inf; best_ll = -np.inf; best_s2 = s2b
    for bi, (Zc, mus, log_pis, S_inv, ld_S) in enumerate(blocks):
        p = Zc.shape[1]; R = y[:, None] - Zc @ mus.T; Z_W = Zc * inv_w[:, None]; R_W = R * inv_w[:, None]
        Gmat = Zc.T @ Z_W; Tmat = Zc.T @ R_W; RR_W = np.einsum("im,im->m", R, R_W)
        H = coeff[:, None, None] * S_inv[None, :, :] + Gmat[None, :, :]; sg, ld_H = np.linalg.slogdet(H)
        db = np.linalg.solve(H, np.broadcast_to(Tmat[None, :, :], (len(s2_vec), p, mus.shape[0])))
        quad = (RR_W[None, :] - np.einsum("pm,gpm->gm", Tmat, db)) / s2_vec[:, None]
        ld_C = (k - p) * log_s2 + p * _GRID_LOG_TAU + ld_W + ld_S + ld_H
        ll = -0.5 * (ld_C[:, None] + quad) + _GRID_HP[:, None] + log_pis[None, :]
        if not np.all(sg > 0): ll = np.where(sg[:, None] > 0, ll, -np.inf)
        mx = float(ll.max()); flat_max = max(flat_max, mx)
        if mx > best_ll: best_ll = mx; best_s2 = float(s2_vec[int(np.argmax(ll.max(axis=1)))])
        cache.append((bi, ll, db, mus))
    w_sum = 0.0; b_per = [np.zeros(b[0].shape[1], dtype=np.float64) for b in blocks]
    for bi, ll, db, mus in cache:
        w = np.exp(ll - flat_max); sw = float(w.sum())
        if sw < 1e-12: continue
        w_sum += sw; b_per[bi] += w.sum(axis=0) @ mus + np.einsum("gm,gpm->p", w, db)
    b_list = [b / w_sum for b in b_per]
    return b_list, best_s2, sum(blocks[bi][0] @ b_list[bi] for bi in range(len(blocks)))

def default_k0(st, mide, e_e, mu_e4):
    """Use pure MID at k = 0 unless the depletion gate allows a bounded epistasis correction."""
    base = np.asarray(mide, dtype=np.float64).copy(); sd_b = float(np.std(base))
    if sd_b <= 1e-6: return base
    q05, q95 = np.percentile(base, [5.0, 95.0])
    if float(np.mean(base)) >= -st["k0_depl_margin"] * sd_b or (float(q05) + float(q95)) >= 0.0: return base
    e0 = np.asarray(e_e, dtype=np.float64) - float(np.mean(e_e)); sd_e = float(np.std(e0))
    if sd_e <= 1e-8: return base
    return base + min(st["k0_gain_mult"] * float(max(mu_e4, 0.0)), st["k0_sd_cap"] * sd_b / max(sd_e, 1e-6)) * e0

def default_calibrate_and_predict(st, g1c, g2c, g1e, g2e, Z4c, Z4e, midc, mide, addc, adde, loc, loe, yc, e_c, e_e, tech="KO", para_frac=0.0, kappa=ROBUST_KAPPA):
    """Calibrate on the k measured pairs (c) and predict the evaluated pairs (e); k = 0 (empty yc) gives the zero-shot rule. Z4 = [1, lo, hi, lo*hi]; MID = lo + 0.5 hi; ADD = lo + hi."""
    w_p = float(np.clip(para_frac / 0.15, 0.0, 1.0)); yc = np.asarray(yc, dtype=np.float64)
    if tech == "CRISPRi": mu_reg_e = st["cri_mu_e"].copy(); mu_reg_e[4] *= 0.60; mu_reg_m = st["cri_mu_m"].copy()
    else: mu_reg_e = w_p * st["para_mu_e"] + (1.0 - w_p) * st["gen_mu_e"]; mu_reg_m = w_p * st["para_mu_m"] + (1.0 - w_p) * st["gen_mu_m"]
    k = len(yc)
    if k == 0: return default_k0(st, mide, e_e, mu_reg_e[4])
    ne = len(mide); a = st["alpha"]; one_c = np.ones(k); one_e = np.ones(ne)
    Ze_c = np.c_[Z4c, e_c]; Ze_e = np.c_[Z4e, e_e]; Zm_c = np.c_[Z4c, midc + a * e_c]; Zm_e = np.c_[Z4e, mide + a * e_e]
    Za2_c = np.c_[one_c, addc]; Za2_e = np.c_[one_e, adde]; Zm2_c = np.c_[one_c, midc]; Zm2_e = np.c_[one_e, mide]; Zn2_c = np.c_[one_c, loc]; Zn2_e = np.c_[one_e, loe]
    Za3_c = np.c_[one_c, addc, e_c]; Za3_e = np.c_[one_e, adde, e_e]; Zm3_c = np.c_[one_c, midc, e_c]; Zm3_e = np.c_[one_e, mide, e_e]; Zn3_c = np.c_[one_c, loc, e_c]; Zn3_e = np.c_[one_e, loe, e_e]
    b4 = float(max(mu_reg_e[4], 0.0))
    c6_e = np.array([[0.0, 1.0, 1.0, 0.0, b4], [0.0, 0.5, 0.5, 0.0, b4], [0.0, 1.0, 0.0, 0.0, b4], [0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    c_ood_e = np.array([[0.0, 0.65, 0.60, 0.35, b4], [0.0, 1.0, 0.5, 0.0, b4], [0.0, 1.0, 1.0, 0.0, b4], [0.0, 1.0, 0.0, 0.0, b4], [0.0, 1.0, 0.5, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    c6_m = np.array([[0.0, 0.0, 0.5, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -0.5, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
    if tech == "CRISPRi":
        mus_id_e = np.vstack([mu_reg_e[None, :], c6_e]); mus_id_m = np.vstack([mu_reg_m[None, :], c6_m]); w_id = np.array([0.70, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    else:
        mus_id_e = np.vstack([st["para_mu_e"][None, :], st["gen_mu_e"][None, :], st["mu_e"][None, :], c6_e]); mus_id_m = np.vstack([st["para_mu_m"][None, :], st["gen_mu_m"][None, :], st["mu_m"][None, :], c6_m])
        w_id = np.array([0.05 + 0.45 * w_p, 0.05 + 0.45 * (1.0 - w_p), 0.15, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    mus_iso_e = np.vstack([mu_reg_e[None, :], c_ood_e]); w_iso = np.array([0.30, 0.15, 0.10, 0.10, 0.05, 0.10, 0.10, 0.10])
    n_tech = st["n_cri"] if tech == "CRISPRi" else st["n_ko"]; p_iso = 0.15 + 0.35 * float(np.exp(-n_tech)); p_low = st["p_low"]; p_5 = 1.0 - p_low
    fm = st["fm_cri"] if tech == "CRISPRi" else st["fm_ko"]
    mus_a2 = np.array([st["mu_a2"], [0.0, 1.0], [0.0, 0.65]]); mus_m2 = np.array([st["mu_m2"], [0.0, 1.0], [0.0, 0.65]]); mus_n2 = np.array([st["mu_n2"], [0.0, 1.0], [0.0, 0.65]]); w_2 = np.array([0.35, 0.40, 0.25])
    mus_a3 = np.array([st["mu_a3"], [0.0, 1.0, b4], [0.0, 0.65, b4], [0.0, 1.0, 0.0]]); mus_m3 = np.array([st["mu_m3"], [0.0, 1.0, b4], [0.0, 0.65, b4], [0.0, 1.0, 0.0]])
    mus_n3 = np.array([st["mu_n3"], [0.0, 1.0, b4], [0.0, 0.65, b4], [0.0, 1.0, 0.0]]); w_3 = np.array([0.35, 0.30, 0.20, 0.15]); w2 = p_low * 0.40 / 3.0; w3 = p_low * 0.60 / 3.0
    blocks = [(Zm_c, mus_id_m, np.log(fm * p_5 * (1.0 - p_iso) * w_id), st["S_m"][1], st["S_m"][2]), (Ze_c, mus_id_e, np.log((1.0 - fm) * p_5 * (1.0 - p_iso) * w_id), st["S_emp"][1], st["S_emp"][2]),
              (Ze_c, mus_iso_e, np.log(p_5 * p_iso * w_iso), st["S_iso"][1], st["S_iso"][2]), (Za2_c, mus_a2, np.log(w2 * w_2), st["S_2"][1], st["S_2"][2]),
              (Zm2_c, mus_m2, np.log(w2 * w_2), st["S_2"][1], st["S_2"][2]), (Zn2_c, mus_n2, np.log(w2 * w_2), st["S_2"][1], st["S_2"][2]),
              (Za3_c, mus_a3, np.log(w3 * w_3), st["S_3"][1], st["S_3"][2]), (Zm3_c, mus_m3, np.log(w3 * w_3), st["S_3"][1], st["S_3"][2]), (Zn3_c, mus_n3, np.log(w3 * w_3), st["S_3"][1], st["S_3"][2])]
    Zes = [Zm_e, Ze_e, Ze_e, Za2_e, Zm2_e, Zn2_e, Za3_e, Zm3_e, Zn3_e]
    s2b = (float(np.sum((yc - Ze_c @ mu_reg_e) ** 2)) + 5.0 * st["s2med"]) / (k + 5.0)
    b_list, s2u, pc = _default_bma(blocks, yc, s2b, np.ones(k))
    for _ in range(2):
        w = np.minimum(1.0, ROBUST_HUBER * np.sqrt(s2u) / np.maximum(np.abs(yc - pc), 1e-12)); b_list, s2u, pc = _default_bma(blocks, yc, s2b, 1.0 / w)
    uv = (yc - pc) / (TUKEY_C * np.sqrt(s2u)); tkw = np.maximum(np.where(np.abs(uv) < 1.0, (1.0 - uv ** 2) ** 2, 0.0), 1e-4)
    b_list, s2u, pc = _default_bma(blocks, yc, s2b, 1.0 / tkw)
    rc = np.clip(yc - pc, -ROBUST_HUBER * np.sqrt(s2u), ROBUST_HUBER * np.sqrt(s2u)) * (tkw > 0.01)
    return sum(Zes[bi] @ b_list[bi] for bi in range(len(blocks))) + default_gene_propensity(g1c, g2c, rc, g1e, g2e, kappa)

class OpalFewShot:
    """The default Opal v2 model. Same workflow as Opal:  X = featurize(screen, priors, depmap) -> calibrate(measured) -> predict / interval.
    Featurize the whole screen together with a DepMapFeatures object so the epistasis score is centred across all pairs.
    As in the research code, para_frac is the mean of the paralog flag par20 over the screen passed to featurize.
    It builds the 17 built-in features (lo, hi, STRING >= 700, paralog >= 20 / identity, 4 DepMap features, 8 extended DepMap features). The other 67 features
    come from optional external open-licence tables (tools/build_open_priors.py builds 12 of them): pass them as external=DataFrame indexed by key ('a|b', sorted) with any of
    EXTERNAL_FEATURES as columns; every column that is missing is 0.0. The reported gains were measured with all 84 features; without the external tables the model runs on the 17 built-in ones."""
    calibration = "robust"; crispri_centre = False
    def __init__(self, art):
        self.art = art; self.features = list(art["features"]); self.labs = list(art.get("training_labs", [])); self.excluded_labs = list(art.get("excluded_labs", []))
        self.st = default_state(art); self.tukey = TUKEY_C; self.technology = None; self.zero_shot = True; self.Dc = None; self.kappa = ROBUST_KAPPA
    @classmethod
    def from_dict(cls, d): return cls(d)
    @classmethod
    def from_json(cls, path): return cls(json.load(open(path, encoding="utf-8")))
    def featurize(self, D, priors_map, depmap=None, external=None):
        if depmap is None: raise ValueError("the default weights need depmap=DepMapFeatures(...)")
        from .depmap import extended_pair_features
        D = prior_feats(add_basic(D), priors_map); D["ADD"] = D.lo + D.hi; D = _add_dm(D, depmap); a = D.a.values; b = D.b.values
        for k, v in extended_pair_features(depmap, a, b).items(): D[k] = v
        if external is not None:
            ex = external.reindex(D.key.values)
            for c in EXTERNAL_FEATURES:
                if c in ex.columns: D[c] = ex[c].fillna(0.0).values
        for c in EXTERNAL_FEATURES:
            if c not in D: D[c] = 0.0
        D["e_c"] = default_predict_epistasis(self.art, D[self.features].to_numpy(dtype=np.float64))
        D["para_frac"] = float(D.par20.mean()) if len(D) else 0.0
        return D
    def _tech(self): return "CRISPRi" if self.technology == "CRISPRi" else "KO"
    def _run(self, Dc, De):
        """Calibrate on Dc (None or empty = k 0) and predict De."""
        if De.empty:
            return np.empty(0, dtype=np.float64)
        k = 0 if Dc is None else len(Dc); c = Dc if k else De.iloc[:0]
        return default_calibrate_and_predict(self.st, c.a.values, c.b.values, De.a.values, De.b.values, Z4(c), Z4(De), c.MID.values, De.MID.values, c.ADD.values, De.ADD.values, c.lo.values, De.lo.values,
                                             c.y.values if k else np.zeros(0), c.e_c.values, De.e_c.values, tech=self._tech(), para_frac=float(De.para_frac.iloc[0]), kappa=self.kappa)
    def calibrate(self, measured, kappa="auto", technology=None):
        """measured: featurized pairs of the target line with observed y (recommended k >= 20). Empty or None selects the gated zero-shot MID rule. technology="CRISPRi" switches the prior centre
        (and the k = 0 correction centre) to the CRISPRi one."""
        self.technology = technology; self.kappa = ROBUST_KAPPA if kappa == "auto" else kappa
        if measured is None or len(measured) == 0: self.Dc = None; self.zero_shot = True
        else: self.zero_shot = False; self.Dc = measured.copy()
        return self
    def predict(self, D): return self._run(self.Dc, D)
    def strong_negative_score(self, D):
        """Score in (0, 1]; higher = more likely a strong negative interaction: mean rank of the model's and MID's predicted interaction."""
        add = (D.lo + D.hi).values; return (_rank01(-(self.predict(D) - add)) + _rank01(-(D.MID.values - add))) / 2
    def interval(self, D, alpha=0.1, method="conformal"):
        """Leave-one-out split-conformal (1 - alpha) interval around predict(D) (needs k >= 2 measured pairs)."""
        if self.zero_shot or len(self.Dc) < 2: raise ValueError("intervals need k >= 2 measured pairs")
        if method != "conformal": raise ValueError("the default weights offer method='conformal' only")
        Dc = self.Dc; loo = []
        for j in range(len(Dc)):
            m = np.ones(len(Dc), bool); m[j] = False; loo.append(abs(Dc.y.values[j] - self._run(Dc[m], Dc.iloc[[j]])[0]))
        q = float(np.sort(loo)[min(len(loo) - 1, int(np.ceil((len(loo) + 1) * (1 - alpha))) - 1)]); p = self.predict(D); return p - q, p + q
    def n_params(self):
        """Learned scalars: the calibrator's stored state (centres, covariances, noise level, alpha) + 2 per tree split + 1 per leaf."""
        def lgb(node): return (0, 1) if not isinstance(node, list) else tuple(x + y + z for x, y, z in zip((1, 0), lgb(node[2]), lgb(node[3])))
        sp = lv = 0
        for m in self.art["trees"]:
            if m["type"] == "hgbr": n = TreeEnsemble(m["compact"]["baseline"], m["compact"]["trees"]).n_params(); sp += n["splits"]; lv += n["leaves"]
            else:
                for tr in m["compact"]: a_, b_ = lgb(tr); sp += a_; lv += b_
        prior = 2 + sum(len(v) for k, v in self.art["state"].items() if k.startswith(("mu", "para_mu", "gen_mu", "cri_mu"))) + sum(len(v) * (len(v) + 1) // 2 for k, v in self.art["state"].items() if k.startswith("S_"))
        return dict(prior=prior, gbm=dict(trees=sum(len(m["compact"]) if m["type"] != "hgbr" else len(m["compact"]["trees"]) for m in self.art["trees"]), splits=sp, leaves=lv, scalars=2 * sp + lv),
                    total=prior + 2 * sp + lv, features=len(self.features), atlas_entries=0)
