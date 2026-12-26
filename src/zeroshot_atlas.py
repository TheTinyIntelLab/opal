"""Zero-shot rule-anchored candidate: FAILED its test (1.247x MID) and kept as a published negative; not the released model (that is
opal.fewshot). Its cross-lab Atlas is still used by the full/compact few-shot presets. Units: normalised scores (y/c). Anchor family: y = lo + alpha * hi  (alpha 0 = min, 0.5 = MID, 1 = additive),
lo/hi = more/less negative single. Learned parts, each kept only if nested LOLO says it helps:
  1. alpha-model: alpha_lab = alpha0 + w . f(lab singles), ridge; f = 4 summaries of the target lab's single-gene scores.
  2. pair corrections: e = y - anchor ~ b1*atlas + b2*paralog20 + b3*para_id + b4*string700 (lab-weighted least squares).
  3. few-shot track: alpha shrunk toward the zero-shot alpha with pseudo-count m, from k calibration pairs.
"""
import numpy as np, pandas as pd

GRID = np.round(np.linspace(0, 1, 101), 2)
LAMBDAS = (1.0, 10.0, 100.0)
CORR_SETS = {"none": [], "atlas": ["atl"], "priors": ["par20", "pid", "str7"], "atlas+priors": ["atl", "par20", "pid", "str7"]}
M_GRID = (0.0, 5.0, 20.0, 80.0, np.inf)
GATE = 0.01   # a learned part is kept only if it improves inner-LOLO mean log-MSE by >= 0.01 (about 1% MSE)

# ---------- lab-level sufficient statistics ----------
def lab_stats(P):
    d = pd.DataFrame({"lab": P.lab.values, "hh": P.hi.values ** 2, "hr": P.hi.values * (P.y.values - P.lo.values),
                      "rr": (P.y.values - P.lo.values) ** 2, "n": 1.0})
    return d.groupby("lab")[["hh", "hr", "rr", "n"]].sum()

def mse_alpha(S, alpha):
    a = np.asarray(alpha, float)
    return (S.rr - 2 * a * S.hr + a * a * S.hh) / S.n

def alpha_star(S):
    return np.clip(S.hr / S.hh.clip(lower=1e-12), 0, 1)

def best_const_alpha(S):
    v = [np.mean(np.log(mse_alpha(S, a).clip(lower=1e-12))) for a in GRID]
    return float(GRID[int(np.argmin(v))])

def lab_features(P):
    g = pd.concat([pd.DataFrame({"lab": P.lab, "g": P.a, "s": P.sa}), pd.DataFrame({"lab": P.lab, "g": P.b, "s": P.sb})])
    s = g.groupby(["lab", "g"]).s.mean()
    f = s.groupby(level=0).agg(med="median", q10=lambda v: np.quantile(v, 0.1), fneg=lambda v: np.mean(v < -0.5), sd="std")
    return f

class AlphaModel:
    def fit(self, S, F, lam):
        self.a0 = best_const_alpha(S); self.lam = lam
        if lam is None: self.w = None; return self
        X = F.loc[S.index].values; self.mu = X.mean(0); self.sd = X.std(0) + 1e-9; Z = (X - self.mu) / self.sd
        t = alpha_star(S).values - self.a0; self.w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ t); return self
    def predict(self, Frows):
        if self.w is None: return np.full(len(Frows), self.a0)
        return np.clip(self.a0 + ((Frows.values - self.mu) / self.sd) @ self.w, 0, 1)
    def n_params(self):
        return 1 if self.w is None else 1 + 3 * len(self.w)

def select_alpha_model(S, F):
    """Inner LOLO over the training labs: constant alpha vs ridge alpha-model (3 lambdas). Ties -> constant."""
    labs = list(S.index); score = {}; inner_alpha = {}
    for lam in (None,) + LAMBDAS:
        ls = []; al = {}
        for j in labs:
            o = [l for l in labs if l != j]; m = AlphaModel().fit(S.loc[o], F, lam)
            al[j] = float(m.predict(F.loc[[j]])[0]); ls.append(np.log(max(float(mse_alpha(S.loc[[j]], al[j]).iloc[0]), 1e-12)))
        score[lam] = float(np.mean(ls)); inner_alpha[lam] = al
    best = min(score, key=score.get)
    if score[best] > score[None] - GATE: best = None   # not clearly better -> constant alpha (the default rule)
    return best, score, inner_alpha[best]

# ---------- pair corrections ----------
class Atlas:
    """Lab-level mean of (y - MID) per pair over a set of labs; supports leave-labs-out lookups."""
    def __init__(self, P):
        g = (P.y - P.MID).groupby([P.lab.values, P.key.values]).mean()
        self.g = g; self.sum = g.groupby(level=1).sum(); self.cnt = g.groupby(level=1).size()
        self.by_lab = {l: g.xs(l, level=0) for l in g.index.get_level_values(0).unique()}
    def lookup(self, keys, exclude=(), shrink=1.0):
        keys = pd.Series(keys); s = keys.map(self.sum).fillna(0.0).values; c = keys.map(self.cnt).fillna(0).values.astype(float)
        for l in exclude:
            if l in self.by_lab:
                v = keys.map(self.by_lab[l]); has = v.notna().values; s = s - np.where(has, v.fillna(0).values, 0); c = c - has
        out = np.where(c > 0, s / np.maximum(c, 1), 0.0)
        return out * c / (c + shrink)

def corr_features(D, priors_map, atl):
    pr = priors_map.reindex(D.key.values)
    return pd.DataFrame({"atl": atl, "par20": (pr.para_id.fillna(0).values >= 20).astype(float),
                         "pid": pr.para_id.fillna(0).values / 100.0, "str7": (pr.string.fillna(0).values >= 700).astype(float)}, index=D.index)

def fit_corr(X, e, w, cols, ridge=1e-3):
    if not cols: return np.zeros(0)
    A = X[cols].values; return np.linalg.solve(A.T @ (A * w[:, None]) + ridge * np.eye(len(cols)), A.T @ (w * e))

def apply_corr(X, beta, cols):
    return X[cols].values @ beta if cols else np.zeros(len(X))
