"""DepMap pair features for the Opal v2 default preset (atlas-free).
Source: DepMap 24Q4 Public (figshare article 27993248, CC BY 4.0): CRISPRGeneEffect.csv + CRISPRInferredCommonEssentials.csv.
Features per gene pair (a, b):
  dmcor = Pearson correlation of the two genes' gene-effect profiles over the 1,178 DepMap lines (NaN -> gene mean; 0 if a gene is missing)
  dmlo / dmhi = min / max of the two genes' mean gene effect (0 if missing)
  dmce = number of DepMap common-essential genes in the pair (0-2)"""
import hashlib
import os
import numpy as np, pandas as pd
from . import DATA_DIR

CACHE_NAME = "depmap_24q4_features.npz"
CACHE_SHA256 = "c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463"
CACHE_SIZE = 78_067_508
CACHE_HELP = (
    f"The v2 GitHub release assets include {CACHE_NAME} ({CACHE_SIZE:,} bytes, SHA-256 {CACHE_SHA256}).\n"
    "To rebuild it from DepMap 24Q4 Public in a checkout, run:\n"
    "  python tools/build_depmap_cache.py DEPMAP_DIR OUT.npz\n"
    f"Set OPAL_DEPMAP_CACHE to the cache file or place it at {os.path.join(DATA_DIR, CACHE_NAME)}."
)

def depmap_cache_path(path=None):
    """Locate the DepMap cache: explicit path, else $OPAL_DEPMAP_CACHE, else the package data folder. FileNotFoundError says how to get it."""
    p = path or os.environ.get("OPAL_DEPMAP_CACHE") or os.path.join(DATA_DIR, CACHE_NAME)
    if os.path.isfile(p): return p
    raise FileNotFoundError(f"DepMap cache not found at {p}.\n{CACHE_HELP}")


def verified_depmap_cache_path():
    """Resolve the cache for a release demo and verify it against the published SHA-256."""
    path = depmap_cache_path()
    with open(path, "rb") as cache:
        actual = hashlib.file_digest(cache, "sha256").hexdigest()
    if actual != CACHE_SHA256:
        raise ValueError(f"DepMap cache SHA-256 mismatch at {path}. Got {actual}.\n{CACHE_HELP}")
    return path

class DepMapFeatures:
    def __init__(self, X, genes, common_essentials):
        X = np.asarray(X, dtype="float32"); mu = np.nanmean(X, 0); Xc = np.where(np.isnan(X), mu, X) - mu
        sd = np.sqrt((Xc ** 2).sum(0)); self.Zs = (Xc / np.maximum(sd, 1e-9)).astype("float32")
        self.mu = mu; self.gi = {g: i for i, g in enumerate(genes)}; self.ce = set(common_essentials)
    @classmethod
    def from_csv(cls, gene_effect_csv, common_essentials_csv):
        G = pd.read_csv(gene_effect_csv, index_col=0, low_memory=False).astype("float32")
        genes = [c.split(" (")[0] for c in G.columns]
        ce = pd.read_csv(common_essentials_csv).iloc[:, 0].str.split(" ").str[0]
        return cls(G.values, genes, ce)
    @classmethod
    def from_npy(cls, npy, genes_csv, common_essentials_csv):
        return cls(np.load(npy), pd.read_csv(genes_csv).iloc[:, 0].values, pd.read_csv(common_essentials_csv).iloc[:, 0].str.split(" ").str[0])
    def save_cache(self, path):
        """Compact cache (z-scored profiles float32 + means + common essentials); a modified DepMap 24Q4 derivative, CC BY 4.0."""
        g = np.array(sorted(self.gi, key=self.gi.get)); np.savez_compressed(path, Zs=self.Zs, mu=self.mu.astype("float32"), genes=g, ce=np.array(sorted(self.ce)))
    @classmethod
    def from_cache(cls, path=None):
        """path: the .npz cache; None = $OPAL_DEPMAP_CACHE, else the package data folder."""
        o = cls.__new__(cls)
        with np.load(depmap_cache_path(path), allow_pickle=False) as d:
            o.Zs = d["Zs"]
            o.mu = d["mu"]
            o.gi = {g: i for i, g in enumerate(d["genes"].tolist())}
            o.ce = set(d["ce"].tolist())
        return o
    def pair_features(self, a, b):
        ia = pd.Series(a).map(self.gi).fillna(-1).astype(int).values; ib = pd.Series(b).map(self.gi).fillna(-1).astype(int).values
        ok = (ia >= 0) & (ib >= 0); cor = np.zeros(len(ia), "float32"); idx = np.where(ok)[0]
        for s in range(0, len(idx), 20000):
            j = idx[s:s + 20000]; cor[j] = np.einsum("ij,ij->j", self.Zs[:, ia[j]], self.Zs[:, ib[j]])
        ma = np.where(ia >= 0, self.mu[np.maximum(ia, 0)], 0.0); mb = np.where(ib >= 0, self.mu[np.maximum(ib, 0)], 0.0)
        ce = pd.Series(a).isin(self.ce).values.astype(float) + pd.Series(b).isin(self.ce).values.astype(float)
        return pd.DataFrame({"dmcor": cor, "dmlo": np.minimum(ma, mb), "dmhi": np.maximum(ma, mb), "dmce": ce})

# ---------------- extended DepMap pair features (8 more, used by the default weights) ----------------
EXTENDED_DEPMAP = ("dm_gls", "dm_abs_gls", "dm_skew_lo", "dm_q05_sum", "dm_min_lo", "dm_kurt_hi", "dm_emb_cos", "dm_cond_tail")

def _extended_state(dm):
    """Per-gene quantities behind the extended features; computed once per DepMapFeatures object (two SVDs of the 1,178 x ~18,000 matrix, a few seconds)."""
    st = getattr(dm, "_ext_state", None)
    if st is not None: return st
    import math
    Zs = dm.Zs.astype(np.float32); n_lines = Zs.shape[0]
    U_d, s_d, Vt_d = np.linalg.svd(Zs, full_matrices=False)          # whitened GLS projection + 64-dim SVD embedding over DepMap genes
    s2 = s_d ** 2; lam_w = float(np.median(s2)); w_scale = (s_d / np.sqrt(s2 + lam_w)).astype(np.float32)
    Zw = w_scale[:, None] * Vt_d; Zw = (Zw / np.maximum(np.sqrt((Zw ** 2).sum(0)), 1e-9)).astype(np.float32)
    w_gls = (1.0 / np.sqrt(s2 + lam_w)).astype(np.float32)
    Z_gls = (U_d * w_gls[None, :]).T @ Zs; Z_gls = (Z_gls / np.maximum(np.linalg.norm(Z_gls, axis=0, keepdims=True), 1e-8)).astype(np.float32)
    _, Sg, Vtg = np.linalg.svd(Z_gls, full_matrices=False); k_emb = min(64, len(Sg))
    E_dm = (Vtg[:k_emb, :].T * np.sqrt(np.maximum(Sg[:k_emb], 0.0))[None, :]).astype(np.float32); E_dm /= (np.linalg.norm(E_dm, axis=1, keepdims=True) + 1e-8)
    Z_std = Zs * math.sqrt(n_lines)
    st = dict(Zw=Zw, E_dm=E_dm, z_skew=np.mean(Z_std ** 3, axis=0).astype(np.float32), z_min=Z_std.min(axis=0).astype(np.float32),
              z_kurt=(np.mean(Z_std ** 4, axis=0) - 3.0).astype(np.float32), sqrt_n=math.sqrt(n_lines))
    dm._ext_state = st; return st

def extended_pair_features(dm, a_genes, b_genes):
    """The 8 extended DepMap 24Q4 features (CC BY 4.0) of each gene pair, from the DepMap cache alone: dm_gls, dm_abs_gls, dm_skew_lo, dm_q05_sum,
    dm_min_lo, dm_kurt_hi, dm_emb_cos, dm_cond_tail. Pairs with a gene outside DepMap get 0.0. Returns a dict of float32 arrays."""
    st = _extended_state(dm); Zs = dm.Zs; n_p = len(a_genes)
    ia = np.array([dm.gi.get(str(g), -1) for g in a_genes], dtype=np.int64); ib = np.array([dm.gi.get(str(g), -1) for g in b_genes], dtype=np.int64)
    ok = (ia >= 0) & (ib >= 0)
    dm_gls = np.zeros(n_p, np.float32); dm_q05_sum = np.zeros(n_p, np.float32); dm_emb_cos = np.zeros(n_p, np.float32); dm_cond_tail = np.zeros(n_p, np.float32)
    idx_ok = np.where(ok)[0]
    for s in range(0, len(idx_ok), 20000):
        j = idx_ok[s:s + 20000]; ja, jb = ia[j], ib[j]
        dm_gls[j] = np.einsum("ij,ij->j", st["Zw"][:, ja], st["Zw"][:, jb])
        dm_q05_sum[j] = np.quantile(Zs[:, ja] + Zs[:, jb], 0.05, axis=0)
        dm_emb_cos[j] = np.einsum("ij,ij->i", st["E_dm"][ja], st["E_dm"][jb])
        za = Zs[:, ja] * st["sqrt_n"]; zb = Zs[:, jb] * st["sqrt_n"]           # conditional tail: mean of one gene's score where the other is in its bottom 5%, averaged
        qa = np.quantile(za, 0.05, axis=0); qb = np.quantile(zb, 0.05, axis=0); ma = za <= qa[None, :]; mb = zb <= qb[None, :]
        ca = np.sum(zb * ma, axis=0) / np.maximum(np.sum(ma, axis=0), 1); cb = np.sum(za * mb, axis=0) / np.maximum(np.sum(mb, axis=0), 1)
        dm_cond_tail[j] = 0.5 * (ca + cb)
    g = np.maximum
    dm_skew_lo = np.where(ok, np.minimum(st["z_skew"][g(ia, 0)], st["z_skew"][g(ib, 0)]), 0.0).astype(np.float32)
    dm_min_lo = np.where(ok, np.minimum(st["z_min"][g(ia, 0)], st["z_min"][g(ib, 0)]), 0.0).astype(np.float32)
    dm_kurt_hi = np.where(ok, np.maximum(st["z_kurt"][g(ia, 0)], st["z_kurt"][g(ib, 0)]), 0.0).astype(np.float32)
    return {"dm_gls": dm_gls, "dm_abs_gls": np.abs(dm_gls).astype(np.float32), "dm_skew_lo": dm_skew_lo, "dm_q05_sum": dm_q05_sum,
            "dm_min_lo": dm_min_lo, "dm_kurt_hi": dm_kurt_hi, "dm_emb_cos": dm_emb_cos, "dm_cond_tail": dm_cond_tail}
