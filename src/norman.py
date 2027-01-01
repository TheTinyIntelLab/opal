# SPDX-License-Identifier: GPL-3.0-only
"""Norman expression model, exact-symmetry canonicalized (GPL-3.0-only).
Published as the Opal-Norman-Small, Opal-Norman and Opal-Norman-RankCal
research entrants; see docs/norman/MODEL_CARD.md. The earlier released expression model
is in opal.norman_expression.
Pairs are canonicalized in fit() and predict() for exact pair-order symmetry.
The package uses a direct SVD with a numerical rank cutoff to avoid fitting
spurious components in rank-deficient expression profiles.

Problem-first analytic architecture for combinatorial CRISPRa expression prediction:
  1. Stage 1 — Cis-Preserving, Spike-and-Slab Gene-Level Empirical Bayes + SVD-Wiener Denoising
     (protects cis CRISPRa self-activation targets and extreme lineage markers from trans over-shrinkage).
  2. Stage 2 — Regularized Symmetric Epistatic Dominance & Partner-Suppression Law (2T params, lam_epi=20).
  3. Stage 3 — Trace-Normalized Multi-View Symmetric Kernel (Target + SNR-Weighted + Pair-State Manifold)
     over:
       (a) Exact Singles-SVD basis Vt_s (anisotropic spectrum-adaptive ridge, 0 stored basis params),
       (b) Zero-Param Nonlinear ctx-Derived Orthogonal Basis Vt_nl (sq/ReLU/odd-even/SNR orthogonalized
           against Vt_s, rank-16 compressed coefficients, 0 stored basis params),
       (c) Kernel-Predictable Sparse Emergent-Gene Head (m=400, rank-16 compressed).
  4. Stage 4 — Biophysical Non-Negativity Floor Clipping (y >= -control, 0 params).

Three DEV-selected frozen factory variants (all < 38 KB gzipped, smaller than the Opal v2+ small release):
  - make_opal_norman_small(ctx):    Primary champion (C4_lam20_sp10_m400; 19,752p, 37.3 KB gz)
  - make_opal_norman_balanced(ctx): Joint All-gene / PerturBench balanced champion (C9_lam20_oddeven_m400; 20,072p, 37.8 KB gz)
  - make_opal_norman_rankcal(ctx):  Systema-debiased rank-calibrated Pareto point (RC2_lam20_eb05_w0_s20; 19,857p, 37.7 KB gz)

Zero upstream data redistributed. Exact permutation symmetry f(a,b) == f(b,a) by construction.
"""
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve, svd

__all__ = ["OpalNorman", "make_opal_norman_small", "make_opal_norman_balanced", "make_opal_norman_rankcal"]

_BALANCED_CHECKPOINT_FORMAT = "opal-norman-balanced"
_CHECKPOINT_CONTEXT_FIELDS = ("singles", "control", "control_sd", "single_n_cells", "targets", "gene_symbols")


def _checkpoint_context_hashes(ctx: dict) -> dict[str, str]:
    hashes = {}
    for key in _CHECKPOINT_CONTEXT_FIELDS:
        if key not in ctx:
            raise ValueError(f"Missing Norman checkpoint context input: {key}")
        if key in ("targets", "gene_symbols"):
            labels = np.asarray(ctx[key])
            if labels.ndim != 1 or labels.dtype.kind != "U" or np.any(labels == ""):
                raise ValueError(f"Invalid Norman checkpoint context input: {key}")
            payload = json.dumps(labels.tolist(), separators=(",", ":")).encode("ascii")
        else:
            buf = io.BytesIO()
            np.save(buf, np.ascontiguousarray(ctx[key], dtype="<f8"), allow_pickle=False)
            payload = buf.getbuffer()
        hashes[key] = hashlib.sha256(payload).hexdigest()
    return hashes


def _squared_distances(gram: np.ndarray, width: int) -> np.ndarray:
    # Expanding squared distances from a Gram matrix cancels for duplicate rows.
    # Values within the dot-product roundoff bound are exact zeros; otherwise
    # their sign would decide whether positive-median bandwidths count them.
    diag = np.diag(gram)
    scale = diag[:, None] + diag[None, :]
    dist2 = scale - 2.0 * gram
    dist2[dist2 <= np.finfo(gram.dtype).eps * max(width, 1) * scale] = 0.0
    return dist2


def _positive_median(values):
    positive = values[values > 0]
    return max(float(np.median(positive)), 1e-12) if positive.size else 1e-12


def _truncated_svd(matrix: np.ndarray, rank: int, scale: float = 0.0):
    # Forming a Gram matrix squares the condition number. Roundoff in its
    # eigenvalues can appear as nonzero singular values and alter the fit.
    # ``scale`` is the norm of the matrix before a projection, so its roundoff
    # residue is not treated as signal.
    left, values, right = svd(matrix, full_matrices=False)
    reference = max(float(values[0]) if values.size else 0.0, float(scale))
    tolerance = np.finfo(values.dtype).eps * max(matrix.shape) * reference
    count = min(rank, np.count_nonzero(values > tolerance))
    return left[:, :count], values[:count], right[:count]


def _conc(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    same = (sa * sb) > 0
    return np.where(same, np.sign(sa) * np.minimum(np.abs(sa), np.abs(sb)), 0.0)


class OpalNorman:
    """Small-footprint analytic Opal v3 model for combinatorial expression prediction."""

    def __init__(
        self,
        ctx: dict,
        *,
        eb_c: float = 2.0,
        gene_mix: float = 0.95,
        wiener: float = 0.35,
        spike_z: float = 10.0,
        wiener_spike_z: float = 7.0,
        cis_preserve: bool = True,
        gamma: float = 0.30,
        lam_epi: float = 20.0,
        w_mu: float = 0.15,
        w_pair_state: float = 5.0,
        w_ps_snr: float = 5.0,
        w_snr_k: float = 4.0,
        w_de_k: float = 2.0,
        alpha_base: float = 0.03,
        alpha_k: float = 0.35,
        aniso_beta: float = 2.0,
        orth_ctx_mode: str = "sq_relu_snr",
        orth_ctx_rank: int = 60,
        nl_coef_rank: int = 16,
        alpha_nl_mult: float = 3.0,
        nl_aniso_beta: float = 1.5,
        emergent_m: int = 400,
        emergent_rank: int = 16,
        alpha_orth_mult: float = 35.0,
        beta_sys: float = 0.0,
        clip_floor: bool = True,
    ):
        s_raw = np.asarray(ctx["singles"], dtype=np.float64)
        ctrl_sd = np.asarray(ctx["control_sd"], dtype=np.float64)
        n_cells = np.asarray(ctx["single_n_cells"], dtype=np.float64)
        self.control = np.asarray(ctx["control"], dtype=np.float64) if "control" in ctx else None
        if s_raw.ndim != 2 or not all(s_raw.shape) or not np.isfinite(s_raw).all():
            raise ValueError("singles must be a nonempty finite targets-by-genes matrix")
        self.n_t, self.n_genes = s_raw.shape
        if ctrl_sd.shape != (self.n_genes,) or not np.isfinite(ctrl_sd).all() or np.any(ctrl_sd < 0):
            raise ValueError("control_sd must contain one finite nonnegative value per gene")
        if n_cells.shape != (self.n_t,) or not np.isfinite(n_cells).all() or np.any(n_cells < 0):
            raise ValueError("single_n_cells must contain one finite nonnegative value per target")
        if self.control is not None and (self.control.shape != (self.n_genes,) or not np.isfinite(self.control).all()):
            raise ValueError("control must contain one finite value per gene")

        # Hyperparameters
        self.eb_c = eb_c
        self.gene_mix = gene_mix
        self.wiener = wiener
        self.spike_z = spike_z
        self.wiener_spike_z = wiener_spike_z
        self.cis_preserve = cis_preserve
        self.gamma = gamma
        self.lam_epi = lam_epi
        self.w_mu = w_mu
        self.w_id = 1.0
        self.w_cos = 0.5
        self.w_prd = 4.0
        self.w_ic = 2.0
        self.w_rbf = 1.0
        self.w_rbf05 = 1.0
        self.w_lap = 1.0
        self.w_irbf = 0.5
        self.w_pair_state = w_pair_state
        self.w_ps_snr = w_ps_snr
        self.w_snr_k = w_snr_k
        self.w_de_k = w_de_k
        self.alpha_base = alpha_base
        self.alpha_k = alpha_k
        self.aniso_beta = aniso_beta
        self.orth_ctx_mode = orth_ctx_mode
        self.orth_ctx_rank = orth_ctx_rank
        self.nl_coef_rank = nl_coef_rank
        self.alpha_nl_mult = alpha_nl_mult
        self.nl_aniso_beta = nl_aniso_beta
        self.emergent_m = emergent_m
        self.emergent_rank = emergent_rank
        self.alpha_orth_mult = alpha_orth_mult
        self.beta_sys = beta_sys
        self.clip_floor = clip_floor

        # Map perturbed target symbols -> measured gene indices (falls back cleanly if absent)
        targets = ctx.get("targets", None)
        syms = ctx.get("gene_symbols", None)
        if targets is not None and syms is not None:
            if np.shape(targets) != (self.n_t,) or np.shape(syms) != (self.n_genes,):
                raise ValueError("targets and gene_symbols must match the singles axes")
            sym_to_idx = {str(s): i for i, s in enumerate(syms)}
            self.t_gidx = np.array([sym_to_idx.get(str(t), -1) for t in targets], dtype=np.int64)
        else:
            self.t_gidx = np.full(self.n_t, -1, dtype=np.int64)

        # ---- Stage 1: Cis-preserving, spike-and-slab EB + SVD-Wiener denoising ----
        var_n = (ctrl_sd[None, :] ** 2) / np.maximum(n_cells[:, None], 1.0)
        s2 = s_raw ** 2
        tau_g2 = np.maximum(np.mean(s2 - var_n, axis=0, keepdims=True), 0.0)
        self.tau_g2 = tau_g2[0]
        sig2 = (1.0 - self.gene_mix) * s2 + self.gene_mix * tau_g2

        if self.spike_z > 0.0:
            z2 = s2 / (var_n + 1e-12)
            excess = np.maximum(s2 - var_n, 0.0)
            gate = np.clip((z2 - self.spike_z ** 2) / (self.spike_z ** 2 + 1e-12), 0.0, 1.0)
            sig2 = (1.0 - gate) * sig2 + gate * np.maximum(sig2, excess)

        s_eb_pre = s_raw * (sig2 / (sig2 + self.eb_c * var_n + 1e-12))

        cis_vals = np.zeros(self.n_t, dtype=np.float64)
        if self.cis_preserve:
            for t in range(self.n_t):
                g = int(self.t_gidx[t])
                if g >= 0:
                    v_n = var_n[t, g]
                    v_s = max(s_raw[t, g] ** 2 - v_n, 0.0)
                    cis_vals[t] = s_raw[t, g] * (v_s / (v_s + v_n + 1e-12))

        if self.wiener > 0.0:
            U, S_raw, Vt_raw = _truncated_svd(s_eb_pre, self.n_t)
            nf = self.wiener * float(np.median(S_raw)) if S_raw.size else 0.0
            S_w = S_raw * (S_raw ** 2) / (S_raw ** 2 + nf ** 2 + 1e-12)
            s_wiener = (U * S_w[None, :]) @ Vt_raw
            if self.wiener_spike_z > 0.0:
                resid_w = s_eb_pre - s_wiener
                z_r = np.abs(resid_w) / np.sqrt(var_n + 1e-12)
                w_keep = np.clip((z_r - self.wiener_spike_z) / (self.wiener_spike_z + 1e-12), 0.0, 1.0)
                self.s_eb = s_wiener + w_keep * resid_w
            else:
                self.s_eb = s_wiener
        else:
            self.s_eb = s_eb_pre

        if self.cis_preserve:
            for t in range(self.n_t):
                g = int(self.t_gidx[t])
                if g >= 0:
                    self.s_eb[t, g] = cis_vals[t]

        # ---- Precompute multi-view similarity operators ----
        norms = np.maximum(np.linalg.norm(self.s_eb, axis=1, keepdims=True), 1e-12)
        sn = self.s_eb / norms
        self.C = sn @ sn.T
        self.gram = self.s_eb @ self.s_eb.T
        self.e_scale = float(np.mean(np.diag(self.gram)))
        dist2 = _squared_distances(self.gram, self.n_genes)
        pos = dist2[np.triu_indices(self.n_t, 1)]
        med = _positive_median(pos)
        self.G_rbf1 = np.exp(-dist2 / med)
        self.G_rbf05 = np.exp(-dist2 / (0.5 * med))
        self.G_lap = np.exp(-np.sqrt(dist2 + 1e-12) / np.sqrt(med))
        self.I = np.eye(self.n_t, dtype=np.float64)

        # SNR-weighted view
        self.s_snr = self.s_eb / (ctrl_sd[None, :] + 0.05)
        n_snr = np.maximum(np.linalg.norm(self.s_snr, axis=1, keepdims=True), 1e-12)
        sn_snr = self.s_snr / n_snr
        self.C_snr = sn_snr @ sn_snr.T
        self.gram_snr = self.s_snr @ self.s_snr.T
        self.e_scale_snr = float(np.mean(np.diag(self.gram_snr)))
        d2_snr = _squared_distances(self.gram_snr, self.n_genes)
        p_s = d2_snr[np.triu_indices(self.n_t, 1)]
        m_s = _positive_median(p_s)
        self.G_snr = np.exp(-d2_snr / m_s)
        self.G_snr_lap = np.exp(-np.sqrt(d2_snr + 1e-12) / np.sqrt(m_s))

        # DE-variance-weighted view
        if self.w_de_k > 0.0:
            w_g = np.sqrt(self.tau_g2 + 1e-6)
            s_de = self.s_eb * w_g[None, :]
            n_de = np.maximum(np.linalg.norm(s_de, axis=1, keepdims=True), 1e-12)
            sn_de = s_de / n_de
            self.C_de = sn_de @ sn_de.T
            g_de = s_de @ s_de.T
            d2_de = _squared_distances(g_de, self.n_genes)
            p_d = d2_de[np.triu_indices(self.n_t, 1)]
            m_d = _positive_median(p_d)
            self.G_de = np.exp(-d2_de / m_d)

        # Exact singles-SVD basis + anisotropic spectrum scaling
        _, S_sv, self.Vt_s = _truncated_svd(self.s_eb, self.n_t)
        self.sv_scale = S_sv
        if S_sv.size:
            sv_ratio = (S_sv[0] / np.maximum(S_sv, 1e-6)) ** self.aniso_beta
            self.sv_scale = sv_ratio / float(np.exp(np.mean(np.log(sv_ratio))))

        # Zero-param nonlinear ctx-derived orthogonal basis Vt_nl
        self.Vt_nl = None
        if self.orth_ctx_mode != "none":
            b1 = self.s_eb ** 2; b1 /= (np.linalg.norm(b1) + 1e-12)
            b2 = np.maximum(self.s_eb, 0.0); b2 /= (np.linalg.norm(b2) + 1e-12)
            b3 = np.maximum(-self.s_eb, 0.0); b3 /= (np.linalg.norm(b3) + 1e-12)
            b4 = self.s_snr; b4 /= (np.linalg.norm(b4) + 1e-12)
            if self.orth_ctx_mode == "odd_even_snr":
                b5 = np.sign(self.s_eb) * (self.s_eb ** 2); b5 /= (np.linalg.norm(b5) + 1e-12)
                M_nl = np.vstack([b1, b5, b2, b3, b4])
            else:
                M_nl = np.vstack([b1, b2, b3, b4])
            scale_nl = float(np.linalg.norm(M_nl))
            M_nl = M_nl - (M_nl @ self.Vt_s.T) @ self.Vt_s
            _, S_nl, Vt_nl = _truncated_svd(M_nl, self.orth_ctx_rank, scale_nl)
            if S_nl.size:
                self.Vt_nl = Vt_nl
                sv_nl = (S_nl[0] / np.maximum(S_nl, 1e-6)) ** self.nl_aniso_beta
                self.sv_nl_scale = sv_nl / float(np.exp(np.mean(np.log(sv_nl))))

        # Fitted state
        self.da = np.zeros(self.n_t, dtype=np.float32)
        self.sa = np.zeros(self.n_t, dtype=np.float32)
        self.train_pairs = None
        self.coef_s = None
        self.U_nl = None
        self.Vt_nl_c = None
        self.coef_nl = None
        self.em_idx = None
        self.U_e = None
        self.Vt_e = None
        self.mean_res = None

    def _pred_epi(self, pairs: np.ndarray) -> np.ndarray:
        a, b = pairs[:, 0], pairs[:, 1]
        va, vb = self.s_eb[a], self.s_eb[b]
        da = self.da.astype(np.float64)
        sa = self.sa.astype(np.float64)
        wa = (1.0 + da[a] - sa[b])[:, None]
        wb = (1.0 + da[b] - sa[a])[:, None]
        return wa * va + wb * vb - self.gamma * _conc(va, vb)

    def _K(self, L: np.ndarray, R: np.ndarray) -> np.ndarray:
        a, b = L[:, 0], L[:, 1]
        c, d = R[:, 0], R[:, 1]
        I, C, G1, G05, Glap = self.I, self.C, self.G_rbf1, self.G_rbf05, self.G_lap
        Iac, Iad, Ibc, Ibd = I[np.ix_(a, c)], I[np.ix_(a, d)], I[np.ix_(b, c)], I[np.ix_(b, d)]
        Cac, Cad, Cbc, Cbd = C[np.ix_(a, c)], C[np.ix_(a, d)], C[np.ix_(b, c)], C[np.ix_(b, d)]
        G1ac, G1ad, G1bc, G1bd = G1[np.ix_(a, c)], G1[np.ix_(a, d)], G1[np.ix_(b, c)], G1[np.ix_(b, d)]
        G5ac, G5ad, G5bc, G5bd = G05[np.ix_(a, c)], G05[np.ix_(a, d)], G05[np.ix_(b, c)], G05[np.ix_(b, d)]
        Lac, Lad, Lbc, Lbd = Glap[np.ix_(a, c)], Glap[np.ix_(a, d)], Glap[np.ix_(b, c)], Glap[np.ix_(b, d)]

        K = np.full((len(L), len(R)), self.w_mu, dtype=np.float64)
        K += self.w_id * 0.25 * (Iac + Iad + Ibc + Ibd)
        K += self.w_cos * 0.25 * (Cac + Cad + Cbc + Cbd)
        K += self.w_prd * 0.50 * (Cac * Cbd + Cad * Cbc)
        K += self.w_ic * 0.50 * (Iac * Cbd + Iad * Cbc + Ibc * Cad + Ibd * Cac)
        K += self.w_rbf * 0.50 * (G1ac * G1bd + G1ad * G1bc)
        K += self.w_rbf05 * 0.50 * (G5ac * G5bd + G5ad * G5bc)
        K += self.w_lap * 0.50 * (Lac * Lbd + Lad * Lbc)
        K += self.w_irbf * 0.50 * (Iac * G1bd + Iad * G1bc + Ibc * G1ad + Ibd * G1ac)

        if self.w_pair_state > 0.0:
            g = self.gram
            dot_lr = g[np.ix_(a, c)] + g[np.ix_(a, d)] + g[np.ix_(b, c)] + g[np.ix_(b, d)]
            n2_l = g[a, a] + g[b, b] + 2.0 * g[a, b]
            n2_r = g[c, c] + g[d, d] + 2.0 * g[c, d]
            cos_lr = dot_lr / np.sqrt(np.maximum(n2_l[:, None] * n2_r[None, :], 1e-12))
            d2_lr = np.maximum(n2_l[:, None] + n2_r[None, :] - 2.0 * dot_lr, 0.0)
            rbf1 = np.exp(-d2_lr / (2.0 * self.e_scale + 1e-12))
            lap1 = np.exp(-np.sqrt(d2_lr + 1e-12) / np.sqrt(2.0 * self.e_scale + 1e-12))
            K += self.w_pair_state * (0.4 * cos_lr + 0.3 * rbf1 + 0.3 * lap1)

        if self.w_ps_snr > 0.0:
            gs = self.gram_snr
            dot_s = gs[np.ix_(a, c)] + gs[np.ix_(a, d)] + gs[np.ix_(b, c)] + gs[np.ix_(b, d)]
            n2_ls = gs[a, a] + gs[b, b] + 2.0 * gs[a, b]
            n2_rs = gs[c, c] + gs[d, d] + 2.0 * gs[c, d]
            cos_s = dot_s / np.sqrt(np.maximum(n2_ls[:, None] * n2_rs[None, :], 1e-12))
            d2_s = np.maximum(n2_ls[:, None] + n2_rs[None, :] - 2.0 * dot_s, 0.0)
            rbf_s = np.exp(-d2_s / (2.0 * self.e_scale_snr + 1e-12))
            lap_s = np.exp(-np.sqrt(d2_s + 1e-12) / np.sqrt(2.0 * self.e_scale_snr + 1e-12))
            K += self.w_ps_snr * (0.4 * cos_s + 0.3 * rbf_s + 0.3 * lap_s)

        if self.w_snr_k > 0.0:
            Cs, Gs, Gsl = self.C_snr, self.G_snr, self.G_snr_lap
            K += self.w_snr_k * (
                0.40 * (Cs[np.ix_(a, c)] * Cs[np.ix_(b, d)] + Cs[np.ix_(a, d)] * Cs[np.ix_(b, c)])
                + 0.30 * (Gs[np.ix_(a, c)] * Gs[np.ix_(b, d)] + Gs[np.ix_(a, d)] * Gs[np.ix_(b, c)])
                + 0.30 * (Gsl[np.ix_(a, c)] * Gsl[np.ix_(b, d)] + Gsl[np.ix_(a, d)] * Gsl[np.ix_(b, c)])
            )

        if self.w_de_k > 0.0:
            Cd, Gd = self.C_de, self.G_de
            K += self.w_de_k * (
                0.50 * (Cd[np.ix_(a, c)] * Cd[np.ix_(b, d)] + Cd[np.ix_(a, d)] * Cd[np.ix_(b, c)])
                + 0.50 * (Gd[np.ix_(a, c)] * Gd[np.ix_(b, d)] + Gd[np.ix_(a, d)] * Gd[np.ix_(b, c)])
            )

        denom = (
            self.w_mu + self.w_id + self.w_cos + self.w_prd + self.w_ic * 2.0
            + self.w_rbf + self.w_rbf05 + self.w_lap + self.w_irbf * 2.0
            + self.w_pair_state + self.w_ps_snr + self.w_snr_k * 2.0 + self.w_de_k * 2.0
        )
        K *= (13.65 / max(denom, 1e-6))
        return K

    def _canonical_pairs(self, pairs):
        pairs = np.asarray(pairs)
        if pairs.shape == (0,):
            return np.empty((0, 2), dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
            raise ValueError("pairs must contain two integer target indices per row")
        if np.any(pairs < 0) or np.any(pairs >= self.n_t):
            raise ValueError("target index out of range")
        return np.sort(pairs.astype(np.int64, copy=False), axis=1)

    def fit(self, pairs: np.ndarray, y: np.ndarray):
        pairs = self._canonical_pairs(pairs)
        y = np.asarray(y, dtype=np.float64)
        if not len(pairs) and y.shape == (0,):
            y = y.reshape(0, self.n_genes)
        if y.shape != (len(pairs), self.n_genes) or not np.isfinite(y).all():
            raise ValueError("outcomes must contain one finite gene vector per pair")
        self.da = np.zeros(self.n_t, dtype=np.float32)
        self.sa = np.zeros(self.n_t, dtype=np.float32)
        self.train_pairs = self.coef_s = self.U_nl = self.Vt_nl_c = self.coef_nl = self.em_idx = self.U_e = self.Vt_e = None
        self.mean_res = None

        n = len(pairs)
        if n == 0:
            return self

        # Stage 2: Regularized symmetric epistatic dominance & partner-suppression law
        a, b = pairs[:, 0], pairs[:, 1]
        va, vb = self.s_eb[a], self.s_eb[b]
        r0 = y - (va + vb - self.gamma * _conc(va, vb))
        vaa, vbb, vab = self.gram[a, a], self.gram[b, b], self.gram[a, b]
        va_r = np.sum(va * r0, axis=1)
        vb_r = np.sum(vb * r0, axis=1)
        T = self.n_t
        G = np.zeros((2 * T, 2 * T), dtype=np.float64)
        rhs = np.zeros(2 * T, dtype=np.float64)
        np.add.at(rhs, a, va_r); np.add.at(rhs, b, vb_r)
        np.add.at(rhs, T + b, -va_r); np.add.at(rhs, T + a, -vb_r)
        np.add.at(G, (a, a), vaa); np.add.at(G, (b, b), vbb)
        np.add.at(G, (a, b), vab); np.add.at(G, (b, a), vab)
        np.add.at(G, (T + b, T + b), vaa); np.add.at(G, (T + a, T + a), vbb)
        np.add.at(G, (T + b, T + a), vab); np.add.at(G, (T + a, T + b), vab)
        np.add.at(G, (a, T + b), -vaa); np.add.at(G, (T + b, a), -vaa)
        np.add.at(G, (b, T + a), -vbb); np.add.at(G, (T + a, b), -vbb)
        np.add.at(G, (a, T + a), -vab); np.add.at(G, (T + a, a), -vab)
        np.add.at(G, (b, T + b), -vab); np.add.at(G, (T + b, b), -vab)
        if self.e_scale > 0:
            theta = solve(G + np.diag(np.full(2 * T, self.lam_epi * self.e_scale)), rhs, assume_a="pos")
            self.da = theta[:T].astype(np.float32)
            self.sa = theta[T:].astype(np.float32)

        # Stage 3: Multi-view symmetric kernel over Vt_s + Vt_nl + kernel-predictable emergent head
        res = y - self._pred_epi(pairs)
        K = self._K(pairs, pairs)
        self.train_pairs = pairs.astype(np.int16 if self.n_t <= 32768 else np.int64)
        eff_alpha = self.alpha_base + self.alpha_k / np.sqrt(max(n, 1))

        evals, Q = eigh(K)
        evals = np.maximum(evals, 0.0)
        res_s = res @ self.Vt_s.T
        coef_s = Q @ ((Q.T @ res_s) / (evals[:, None] + eff_alpha * self.sv_scale[None, :]))
        self.coef_s = coef_s.astype(np.float16)

        res_orth = res - res_s @ self.Vt_s

        if self.Vt_nl is not None and n >= 2:
            res_nl = res_orth @ self.Vt_nl.T
            a_nl = eff_alpha * self.alpha_nl_mult
            coef_nl = Q @ ((Q.T @ res_nl) / (evals[:, None] + a_nl * self.sv_nl_scale[None, :]))
            r_nl_c = self.nl_coef_rank
            if r_nl_c > 0 and r_nl_c < min(coef_nl.shape):
                Un, sn, Vtn = _truncated_svd(coef_nl, r_nl_c)
                self.U_nl = (Un * sn[None, :]).astype(np.float16)
                self.Vt_nl_c = Vtn.astype(np.float16)
                pred_nl = (K @ self.U_nl.astype(np.float64)) @ self.Vt_nl_c.astype(np.float64)
            else:
                self.coef_nl = coef_nl.astype(np.float16)
                pred_nl = K @ coef_nl
            res_orth = res_orth - pred_nl @ self.Vt_nl

        if n >= 2 and self.emergent_m > 0:
            a_o = eff_alpha * self.alpha_orth_mult
            filt = evals / (evals + a_o)
            r_hat = Q @ (filt[:, None] * (Q.T @ res_orth))
            score_g = np.sum(r_hat * r_hat, axis=0)
            # Stable, so genes whose kernel-predictable score ties at the cut are
            # selected by ascending index, not by where they sit in the gene axis.
            self.em_idx = np.argsort(-score_g, kind="stable")[: self.emergent_m].astype(
                np.int16 if self.n_genes <= 32768 else np.int64)
            coef_e = Q @ ((Q.T @ res_orth[:, self.em_idx]) / (evals[:, None] + a_o))
            r_e = min(self.emergent_rank, n)
            if r_e < n:
                Ue, se, Vte = _truncated_svd(coef_e, r_e)
                self.U_e = (Ue * se[None, :]).astype(np.float16)
                self.Vt_e = Vte.astype(np.float16)
            else:
                self.U_e = coef_e.astype(np.float16)
                self.Vt_e = None

        if self.beta_sys != 0.0:
            self.mean_res = np.mean(res_s, axis=0).astype(np.float32)
        return self

    def predict(self, pairs: np.ndarray) -> np.ndarray:
        pairs = self._canonical_pairs(pairs)
        out = self._pred_epi(pairs)
        if self.train_pairs is not None:
            K = self._K(pairs, self.train_pairs.astype(np.int64))
            out = out + (K @ self.coef_s.astype(np.float64)) @ self.Vt_s
            if self.Vt_nl is not None:
                if self.U_nl is not None:
                    out = out + ((K @ self.U_nl.astype(np.float64)) @ self.Vt_nl_c.astype(np.float64)) @ self.Vt_nl
                elif self.coef_nl is not None:
                    out = out + (K @ self.coef_nl.astype(np.float64)) @ self.Vt_nl
            if self.U_e is not None:
                if self.Vt_e is not None:
                    out[:, self.em_idx] += (K @ self.U_e.astype(np.float64)) @ self.Vt_e.astype(np.float64)
                else:
                    out[:, self.em_idx] += K @ self.U_e.astype(np.float64)
            if self.mean_res is not None:
                out = out - self.beta_sys * (self.mean_res.astype(np.float64) @ self.Vt_s)[None, :]
        if self.clip_floor and self.control is not None:
            out = np.maximum(out, -self.control[None, :])
        return out

    @staticmethod
    def from_checkpoint(path: str | Path, ctx: dict, *, manifest_path: str | Path | None = None) -> "OpalNorman":
        """Restore the Balanced release with its original ordered, log2 context.

        Supply singles, control, control_sd, single_n_cells, targets and
        gene_symbols. The default manifest is the checkpoint's sibling .json.
        """
        path = Path(path)
        manifest_path = path.with_suffix(".json") if manifest_path is None else Path(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or manifest.get("format") != _BALANCED_CHECKPOINT_FORMAT
                or manifest.get("scale") != "log2"):
            raise ValueError("Invalid Balanced checkpoint manifest")
        payload = path.read_bytes()
        if len(payload) != manifest.get("file_bytes") or hashlib.sha256(payload).hexdigest() != manifest.get("sha256"):
            raise ValueError("Balanced checkpoint hash or file size mismatch")
        context_hashes = _checkpoint_context_hashes(ctx)
        expected_hashes = manifest.get("context_sha256")
        if not isinstance(expected_hashes, dict):
            raise ValueError("Missing Balanced checkpoint context hashes")
        for key, digest in context_hashes.items():
            if digest != expected_hashes.get(key):
                raise ValueError(f"Balanced checkpoint context mismatch: {key}")

        model = make_opal_norman_balanced(ctx)
        n_pairs = manifest.get("n_train_pairs")
        if type(n_pairs) is not int or n_pairs <= model.emergent_rank or model.Vt_nl is None:
            raise ValueError("Invalid Balanced checkpoint pair count or nonlinear basis")
        n_nl = len(model.Vt_nl)
        n_em = min(model.emergent_m, model.n_genes)
        schemas = {
            "da": ((model.n_t,), "<f4"),
            "sa": ((model.n_t,), "<f4"),
            "train_pairs": ((n_pairs, 2), "<i2" if model.n_t <= 32768 else "<i8"),
            "coef_s": ((n_pairs, len(model.Vt_s)), "<f2"),
            "U_nl": ((n_pairs, model.nl_coef_rank), "<f2"),
            "Vt_nl_c": ((model.nl_coef_rank, n_nl), "<f2"),
            "em_idx": ((n_em,), "<i2" if model.n_genes <= 32768 else "<i8"),
            "U_e": ((n_pairs, model.emergent_rank), "<f2"),
            "Vt_e": ((model.emergent_rank, n_em), "<f2"),
        }
        with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
            if set(stored.files) != schemas.keys() or len(stored.files) != len(schemas):
                raise ValueError("Unexpected arrays in Balanced checkpoint")
            state = {key: stored[key] for key in schemas}
        for key, (shape, dtype) in schemas.items():
            value = state[key]
            if value.shape != shape or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
                raise ValueError(f"Invalid Balanced checkpoint array: {key}")
        train_pairs = state["train_pairs"]
        if not np.array_equal(train_pairs, model._canonical_pairs(train_pairs)):
            raise ValueError("Balanced checkpoint training pairs must be canonical")
        indices = state["em_idx"]
        if np.any(indices < 0) or np.any(indices >= model.n_genes) or np.unique(indices).size != n_em:
            raise ValueError("Invalid Balanced checkpoint emergent gene indices")

        model._orient_checkpoint_bases()
        vars(model).update(state)
        return model

    def _orient_checkpoint_bases(self):
        # Force the largest-magnitude loading positive. Coefficients use the
        # same flips because each basis row and its coefficient column cancel.
        for basis, coefs in ((self.Vt_s, self.coef_s), (self.Vt_nl, self.Vt_nl_c)):
            rows = np.arange(len(basis))
            signs = np.sign(basis[rows, np.argmax(np.abs(basis), axis=1)])
            basis *= signs[:, None]
            if coefs is not None:
                coefs *= signs.astype(coefs.dtype)

    def state_dict(self) -> dict:
        d = {"da": self.da, "sa": self.sa}
        if self.train_pairs is not None:
            d["train_pairs"] = self.train_pairs
            d["coef_s"] = self.coef_s
        if self.U_nl is not None:
            d["U_nl"] = self.U_nl
            d["Vt_nl_c"] = self.Vt_nl_c
        elif self.coef_nl is not None:
            d["coef_nl"] = self.coef_nl
        if self.em_idx is not None:
            d["em_idx"] = self.em_idx
            d["U_e"] = self.U_e
            if self.Vt_e is not None:
                d["Vt_e"] = self.Vt_e
        if self.mean_res is not None:
            d["mean_res"] = self.mean_res
        return d

    def footprint(self) -> dict:
        st = self.state_dict()
        n_params = sum(int(v.size) for k, v in st.items() if k != "train_pairs")
        buf = io.BytesIO()
        np.savez(buf, **st)
        raw = buf.getvalue()
        gz = gzip.compress(raw, compresslevel=6, mtime=0)
        return {"n_params": n_params, "raw_bytes": len(raw), "gzip_bytes": len(gz)}


def make_opal_norman_small(ctx: dict) -> OpalNorman:
    """Primary DEV-selected champion (C4_lam20_sp10_m400; 19,752p, 37.3 KB gz)."""
    return OpalNorman(
        ctx,
        eb_c=2.0, gene_mix=0.95, wiener=0.35, spike_z=10.0, wiener_spike_z=7.0,
        cis_preserve=True, gamma=0.30, lam_epi=20.0, w_mu=0.15,
        w_pair_state=5.0, w_ps_snr=5.0, w_snr_k=4.0, w_de_k=2.0,
        alpha_base=0.03, alpha_k=0.35, aniso_beta=2.0,
        orth_ctx_mode="sq_relu_snr", orth_ctx_rank=60, nl_coef_rank=16, alpha_nl_mult=3.0,
        emergent_m=400, emergent_rank=16, alpha_orth_mult=35.0, beta_sys=0.0, clip_floor=True,
    )


def make_opal_norman_balanced(ctx: dict) -> OpalNorman:
    """Joint All-gene / PerturBench balanced champion (C9_lam20_oddeven_m400; 20,072p, 37.8 KB gz)."""
    return OpalNorman(
        ctx,
        eb_c=2.0, gene_mix=0.95, wiener=0.35, spike_z=0.0, wiener_spike_z=0.0,
        cis_preserve=True, gamma=0.30, lam_epi=20.0, w_mu=0.15,
        w_pair_state=3.0, w_ps_snr=3.0, w_snr_k=3.0, w_de_k=1.5,
        alpha_base=0.03, alpha_k=0.40, aniso_beta=2.0,
        orth_ctx_mode="odd_even_snr", orth_ctx_rank=80, nl_coef_rank=16, alpha_nl_mult=3.0,
        emergent_m=400, emergent_rank=16, alpha_orth_mult=35.0, beta_sys=0.0, clip_floor=True,
    )


def make_opal_norman_rankcal(ctx: dict) -> OpalNorman:
    """Systema-debiased rank-calibrated Pareto variant (RC2_lam20_eb05_w0_s20; 19,857p, 37.7 KB gz)."""
    return OpalNorman(
        ctx,
        eb_c=0.5, gene_mix=0.95, wiener=0.0, spike_z=0.0, wiener_spike_z=0.0,
        cis_preserve=True, gamma=0.30, lam_epi=20.0, w_mu=0.0,
        w_pair_state=2.5, w_ps_snr=2.0, w_snr_k=2.5, w_de_k=1.0,
        alpha_base=0.03, alpha_k=0.40, aniso_beta=2.0,
        orth_ctx_mode="sq_relu_snr", orth_ctx_rank=60, nl_coef_rank=16, alpha_nl_mult=3.0,
        emergent_m=400, emergent_rank=16, alpha_orth_mult=35.0, beta_sys=0.20, clip_floor=True,
    )
