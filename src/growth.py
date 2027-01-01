# SPDX-License-Identifier: GPL-3.0-only
"""Growth models for fitness measured on the original assay scale (GPL-3.0-only).

Published as Opal-Growth with its Compact-r64, Tiny-r32, ColdStart-PPI and G1
transfer variants; see docs/growth/MODEL_CARD.md. Each (query, array) cell takes one
measurement: repeated cells are averaged, so the fit does not depend on row order.
"""

import gzip
import io
from numbers import Integral

import numpy as np
from scipy.linalg import eigh as linalg_eigh, solve as linalg_solve
from scipy.sparse import csr_matrix, diags

__all__ = [
    "OpalGrowthCoComplex",
    "OpalGrowthColdStartPPI",
    "fit_predict_growth_transfer",
    "growth_ppi_features",
]

def _thin_svd(Z):
    G = Z @ Z.T
    evals, U = linalg_eigh(G)
    # Stable descending: `argsort(evals)[::-1]` reverses tied runs, so the int8
    # distillation truncated a different set of tied components per LAPACK build.
    idx = np.argsort(-evals, kind="stable")
    evals = np.maximum(evals[idx], 0.0)
    U = U[:, idx]
    s = np.sqrt(evals)
    Vt = (U.T @ Z) / np.maximum(s[:, None], 1e-12)
    return U, s, Vt

def _spline(sa, sb):
    mn, mx = np.minimum(sa, sb), np.maximum(sa, sb)
    feats = [np.ones(len(sa)), sa + sb, np.abs(sa - sb), sa * sb, mn, mx, sa**2 + sb**2, mn * mx]
    for k in [-0.30, -0.15, -0.05, 0.0]:
        feats.append(np.maximum(0.0, k - sa) + np.maximum(0.0, k - sb))
        feats.append(np.maximum(0.0, k - mn))
        feats.append(np.maximum(0.0, k - mx))
    return np.column_stack(feats)


def _fitness_pairs(singles):
    values = np.asarray(singles, dtype=np.float64)
    if values.shape == (0,):
        return values.reshape(0, 2)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("singles must contain two finite fitness values per row")
    return np.sort(values, axis=1)


def _role_pairs(pairs, singles, n_query, n_array):
    roles = np.asarray(pairs)
    if roles.shape == (0,):
        roles = roles.astype(np.intp).reshape(0, 2)
    fitness = _fitness_pairs(singles)
    if roles.shape != fitness.shape or roles.dtype.kind not in "iu":
        raise ValueError("pairs must contain integer query and array indices, one per fitness row")
    if np.any(roles < 0) or np.any(roles[:, 0] >= n_query) or np.any(roles[:, 1] >= n_array):
        raise ValueError("query or array index out of range")
    return roles.astype(np.intp, copy=False).T, fitness


def _outcomes(values, n):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError("outcomes must contain one finite fitness value per row")
    return values


def _fit_spline(fitness, outcomes):
    fa, fb = fitness.T
    design = _spline(fa - 1.0, fb - 1.0)
    residual = outcomes - fa * fb
    penalty = 10.0 * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    weights = linalg_solve(design.T @ design + penalty, design.T @ residual, assume_a="pos")
    return weights, residual - design @ weights


class OpalGrowthCoComplex:
    """Fit the full CoComplex model or its Compact-r64 or Tiny-r32 distillation.

    Each pair is a (query index, array index) in fixed, assay-specific roles.
    The two single fitness columns may arrive in either order. Repeated
    measurements enter the spline fit, and their residuals are averaged per cell.
    """

    def __init__(self, n_query, n_array, *, variant="full"):
        if not all(isinstance(n, Integral) and n > 0 for n in (n_query, n_array)):
            raise ValueError("n_query and n_array must be positive integers")
        ranks = {"full": None, "compact-r64": 64, "tiny-r32": 32}
        if variant not in ranks:
            raise ValueError("variant must be full, compact-r64 or tiny-r32")
        self.n_query = n_query
        self.n_array = n_array
        self._rank = ranks[variant]
        self._state = None

    def fit(self, pairs, singles, outcomes):
        """Fit from indexed SGA pairs, their single fitness and measured pair fitness."""
        (query, array), fitness = _role_pairs(pairs, singles, self.n_query, self.n_array)
        outcomes = _outcomes(outcomes, len(fitness))
        if not len(fitness):
            raise ValueError("CoComplex requires measured pairs")
        weights, res = _fit_spline(fitness, outcomes)
        # Average in a canonical order because the spectral fit uses one residual
        # per observed strain pair.
        canonical = np.lexsort((res, array, query))
        cells = np.zeros((self.n_query, self.n_array))
        totals = np.zeros((self.n_query, self.n_array))
        np.add.at(cells, (query[canonical], array[canonical]), 1.0)
        np.add.at(totals, (query[canonical], array[canonical]), res[canonical])
        Obs = cells > 0
        R_raw = np.where(Obs, totals / np.maximum(cells, 1.0), 0.0)

        # Variance-balanced row/col scaling (gamma = 0.40)
        r_tmp = np.where(Obs, R_raw, 0.0)
        dq = (np.sqrt(np.sum(r_tmp**2, axis=1) / np.maximum(Obs.sum(axis=1), 1) + 1e-4)) ** 0.40
        dq /= np.exp(np.mean(np.log(dq)))
        da = (np.sqrt(np.sum(r_tmp**2, axis=0) / np.maximum(Obs.sum(axis=0), 1) + 1e-4)) ** 0.40
        da /= np.exp(np.mean(np.log(da)))
        S_inv = 1.0 / (dq[:, None] * da[None, :])
        S_fwd = dq[:, None] * da[None, :]

        bq = np.zeros(self.n_query)
        ba = np.zeros(self.n_array)
        M = np.zeros((self.n_query, self.n_array))
        obs_q = Obs.sum(axis=1)
        obs_a = Obs.sum(axis=0)
        for _ in range(35):
            bq = np.where(Obs, R_raw - M - ba[None, :], 0.0).sum(axis=1) / (obs_q + 10.0)
            ba = np.where(Obs, R_raw - M - bq[:, None], 0.0).sum(axis=0) / (obs_a + 10.0)
            Z = np.where(Obs, R_raw - bq[:, None] - ba[None, :], M) * S_inv
            U, s, Vt = _thin_svd(Z)
            s_new = (s**3) / (s**2 + 1.55**2)
            M = ((U * s_new[None, :]) @ Vt) * S_fwd

        # Dual-Sided Non-Linear Co-Complex Profile-Correlation Kernel
        M_cur = M.copy()
        Obs_f = Obs.astype(np.float64)
        for _ in range(2):
            E_obs = np.where(Obs, (R_raw - bq[:, None] - ba[None, :]) - M_cur, 0.0)
            normalized_rows = M_cur / (np.linalg.norm(M_cur, axis=1, keepdims=True) + 1e-12)
            Cq = normalized_rows @ normalized_rows.T
            np.fill_diagonal(Cq, 0.0)
            normalized_cols = M_cur / (np.linalg.norm(M_cur, axis=0, keepdims=True) + 1e-12)
            Ca = normalized_cols.T @ normalized_cols
            np.fill_diagonal(Ca, 0.0)
            Sq = np.sign(Cq) * (np.abs(Cq) ** 5)
            Sa = np.sign(Ca) * (np.abs(Ca) ** 5)
            Eq = (Sq @ E_obs) / (np.abs(Sq) @ Obs_f + 0.5)
            Ea = (E_obs @ Sa) / (Obs_f @ np.abs(Sa) + 0.5)
            M_cur = M_cur + 1.5 * 0.5 * (Eq + Ea)

        state = {"w": weights, "bq": bq, "ba": ba}
        if self._rank is None:
            scale = float(np.max(np.abs(M_cur)) / 127.0 + 1e-12)
            matrix = np.round(M_cur / scale).astype(np.int8)
            state.update(Mq=matrix, m_sc=np.array(scale))
        else:
            left, singular, right = _thin_svd(M_cur)
            rank = min(self._rank, self.n_query, self.n_array)
            root = np.sqrt(singular[:rank])
            factors = (left[:, :rank] * root, right[:rank].T * root)
            for name, factor in zip(("u", "v"), factors):
                scale = (np.max(np.abs(factor), axis=0, keepdims=True) / 127.0 + 1e-12).astype(np.float16)
                # FP16 can underflow for a zero singular component.
                scale[scale == 0] = np.nextafter(np.float16(0), np.float16(1))
                factor_q = np.clip(np.round(factor / scale.astype(np.float64)), -127, 127).astype(np.int8)
                state.update({f"{name.upper()}q": factor_q, f"{name}_sc": scale})
        self._restore_state(state)
        return self

    def _restore_state(self, state):
        self._weights = state["w"]
        self._query_bias = state["bq"]
        self._array_bias = state["ba"]
        if self._rank is None:
            self._matrix = state["Mq"].astype(np.float64) * state["m_sc"]
        else:
            self._factors = (
                state["Uq"].astype(np.float64) * state["u_sc"],
                state["Vq"].astype(np.float64) * state["v_sc"],
            )
        self._state = state

    def state_dict(self):
        """Export the fitted coefficients and quantized interaction terms."""
        if self._state is None:
            raise ValueError("fit the model before exporting weights")
        return {name: value.copy() for name, value in self._state.items()}

    def load_state_dict(self, state):
        """Restore weights for this variant and the original strain index order."""
        schema = {
            "w": ((20,), np.float64),
            "bq": ((self.n_query,), np.float64),
            "ba": ((self.n_array,), np.float64),
        }
        if self._rank is None:
            schema.update(Mq=((self.n_query, self.n_array), np.int8), m_sc=((), np.float64))
        else:
            rank = min(self._rank, self.n_query, self.n_array)
            schema.update(
                Uq=((self.n_query, rank), np.int8), Vq=((self.n_array, rank), np.int8),
                u_sc=((1, rank), np.float16), v_sc=((1, rank), np.float16),
            )
        if set(state) != set(schema):
            raise ValueError("growth weights do not match the selected variant")
        restored = {}
        for name, (shape, dtype) in schema.items():
            value = np.asarray(state[name])
            if (value.shape != shape or value.dtype != dtype or not np.isfinite(value).all()
                    or (name.endswith("_sc") and np.any(value <= 0))):
                raise ValueError(f"invalid growth weight array: {name}")
            restored[name] = value.copy()
        self._restore_state(restored)
        return self

    def predict(self, pairs, singles):
        """Predict pair fitness for the supplied query/array indices."""
        if self._state is None:
            raise ValueError("fit the model before predicting")
        (query, array), fitness = _role_pairs(pairs, singles, self.n_query, self.n_array)
        fa, fb = fitness.T
        base = fa * fb + _spline(fa - 1.0, fb - 1.0) @ self._weights
        if self._rank is None:
            interaction = self._matrix[query, array]
        else:
            left, right = self._factors
            interaction = np.sum(left[query] * right[array], axis=1)
        return np.maximum(0.0, base + self._query_bias[query] + self._array_bias[array] + interaction)

    def footprint(self):
        """Count the scalars and bytes in the benchmark's quantized representation."""
        if self._state is None:
            raise ValueError("fit the model before measuring its footprint")
        state = dict(self._state)
        state.update(w=state["w"].astype(np.float32), bq=state["bq"].astype(np.float16),
                     ba=state["ba"].astype(np.float16))
        if self._rank is None:
            state["m_sc"] = state["m_sc"].astype(np.float32)
        buf = io.BytesIO()
        np.savez(buf, **state)
        raw = buf.getvalue()
        return {
            "n_params": sum(np.size(value) for value in state.values()),
            "raw_bytes": len(raw),
            "gzip_bytes": len(gzip.compress(raw, compresslevel=6, mtime=0)),
        }


def growth_ppi_features(networks, query_genes, array_genes):
    """Build Cold-Start features from six symmetric STRING channel matrices.

    Supply experimental, database, coexpression, neighborhood, fusion and
    cooccurrence channels in that order on a common gene index. Map strains to
    that index with -1 for missing genes. Neither edges nor mappings are bundled.
    """
    weights = (2.0, 2.0, 1.0, 0.5, 0.5, 0.5)
    channels = [csr_matrix(network, dtype=np.float64) for network in networks]
    if len(channels) != len(weights):
        raise ValueError("six PPI networks are required")
    n = channels[0].shape[0]
    for channel in channels:
        if (channel.shape != (n, n) or not np.isfinite(channel.data).all()
                or np.any(channel.data < 0) or (channel != channel.T).nnz):
            raise ValueError("PPI networks must be symmetric, finite and nonnegative on a common index")
    indicators = []
    for mapping in (query_genes, array_genes):
        genes = np.asarray(mapping)
        if genes.ndim != 1 or genes.dtype.kind not in "iu" or np.any(genes < -1) or np.any(genes >= n):
            raise ValueError("strain mappings must contain gene indices or -1")
        matched = np.flatnonzero(genes >= 0)
        indicator = np.zeros((n, len(genes)))
        indicator[genes[matched], matched] = 1.0
        indicators.append(indicator)
    query, array = indicators
    network = sum(weight * channel for weight, channel in zip(weights, channels))
    degree = np.asarray(network.sum(axis=1)).ravel()
    scale = diags(np.where(degree > 0, 1.0 / np.sqrt(np.maximum(degree, 1e-12)), 0.0))
    normalized = scale @ network @ scale
    hop1 = normalized @ query
    hop2 = normalized @ hop1
    hop3 = normalized @ hop2
    similarity = (np.maximum(0.0, query.T @ hop1)
                  + 0.5 * np.maximum(0.0, query.T @ hop2)
                  + 0.25 * np.maximum(0.0, query.T @ hop3))
    np.fill_diagonal(similarity, 0.0)
    direct = [query.T @ (channel @ array) for channel in channels]
    features = np.stack([*direct, np.maximum(0.0, hop1.T @ array), np.maximum(0.0, hop2.T @ array)], axis=-1)
    return features, similarity


class OpalGrowthColdStartPPI:
    """Predict previously unseen query strains from caller-supplied PPI features.

    Supply the direct-network and one/two-hop pair features as a tensor
    (queries, arrays, features), and nonnegative query similarities (queries,
    queries) for the normalized one/two/three-hop propagation kernel.
    """

    def __init__(self, pair_features, query_similarity):
        features = np.asarray(pair_features, dtype=np.float64)
        similarity = np.asarray(query_similarity, dtype=np.float64)
        if features.ndim != 3 or not all(features.shape) or not np.isfinite(features).all():
            raise ValueError("pair_features must be a finite queries-by-arrays-by-features tensor")
        self.n_query, self.n_array, _ = features.shape
        if (similarity.shape != (self.n_query, self.n_query)
                or not np.isfinite(similarity).all() or np.any(similarity < 0)):
            raise ValueError("query_similarity must be a finite nonnegative square query matrix")
        self._features = features
        self._similarity = similarity
        self._seen = None

    def fit(self, pairs, singles, outcomes):
        (query, array), fitness = _role_pairs(pairs, singles, self.n_query, self.n_array)
        outcomes = _outcomes(outcomes, len(fitness))
        if not len(fitness):
            raise ValueError("cold-start fit requires measured pairs")
        self._weights, residual = _fit_spline(fitness, outcomes)
        counts = np.bincount(array, minlength=self.n_array)
        self._array_bias = np.bincount(array, weights=residual, minlength=self.n_array) / (counts + 10.0)
        residual -= self._array_bias[array]
        direct = self._features[query, array]
        penalty = 10.0 * np.eye(direct.shape[1])
        self._direct_weights = linalg_solve(direct.T @ direct + penalty, direct.T @ residual, assume_a="pos")
        self._seen = np.unique(query)
        self._observed = np.zeros((len(self._seen), self.n_array), dtype=bool)
        self._residual = np.zeros_like(self._observed, dtype=np.float64)
        index = np.searchsorted(self._seen, query)
        self._observed[index, array] = True
        self._residual[index, array] = residual - direct @ self._direct_weights
        return self

    def predict(self, pairs, singles):
        if self._seen is None:
            raise ValueError("fit the model before predicting")
        (query, array), fitness = _role_pairs(pairs, singles, self.n_query, self.n_array)
        unique_query, inverse = np.unique(query, return_inverse=True)
        if np.isin(unique_query, self._seen).any():
            raise ValueError("cold-start prediction requires queries absent from fit")
        similarity = self._similarity[np.ix_(unique_query, self._seen)]
        propagated = (similarity @ self._residual) / (similarity @ self._observed + 0.20)
        fa, fb = fitness.T
        base = fa * fb + _spline(fa - 1.0, fb - 1.0) @ self._weights
        return np.maximum(0.0, base + self._array_bias[array]
                          + self._features[query, array] @ self._direct_weights
                          + propagated[inverse, array])


def _transfer_design(fitness):
    fa, fb = fitness.T
    sa, sb = fa - 1.0, fb - 1.0
    anchors = np.column_stack([fa * fb, fa + fb - 1.0, 1.0 + sa + 0.5 * sb])
    design = np.column_stack([np.ones(len(sa)), sa + sb, sa * sb, np.abs(sa - sb)])
    return anchors, design


def fit_predict_growth_transfer(calibration_singles, calibration_outcomes, query_singles, *, prior_sd=0.05):
    """Calibrate G1 fitness with tight Bayesian anchor averaging, or multiply at k=0."""
    calibration = _fitness_pairs(calibration_singles)
    query = _fitness_pairs(query_singles)
    k = len(calibration)
    outcomes = _outcomes(calibration_outcomes, k)
    if k == 0:
        return query[:, 0] * query[:, 1]
    if not np.isfinite(prior_sd) or prior_sd <= 0:
        raise ValueError("prior_sd must be positive and finite")
    cal_anchors, cal_design = _transfer_design(calibration)
    query_anchors, query_design = _transfer_design(query)
    d = cal_design.shape[1]
    gram = cal_design.T @ cal_design
    lls, preds = [], []
    for m_i in range(3):
        rc = outcomes - cal_anchors[:, m_i]
        s2 = max(float(np.mean(rc**2)), 1e-4)
        Xtr = cal_design.T @ rc
        r2 = float(rc @ rc)
        best = None
        for tau_w in [0.0, 0.01, 0.05, 0.2, 1.0]:
            if tau_w == 0.0:
                ll = -0.5 * (k * np.log(2 * np.pi * s2) + r2 / s2)
                w = np.zeros(d)
            else:
                P_inv = np.eye(d) / (tau_w * prior_sd**2)
                A = P_inv + gram / s2
                _, ld_A = np.linalg.slogdet(A)
                ld_P = d * np.log(tau_w * prior_sd**2)
                w = linalg_solve(A, Xtr / s2, assume_a="pos")
                quad = (r2 / s2) - float((Xtr / s2) @ w)
                ll = -0.5 * (k * np.log(2*np.pi*s2) + ld_P + ld_A + quad)
            if best is None or ll > best[0]:
                best = (ll, w)
        lls.append(best[0])
        preds.append(query_anchors[:, m_i] + query_design @ best[1])
    lls = np.array(lls)
    wb = np.exp(lls - np.max(lls))
    wb /= wb.sum()
    return np.maximum(0.0, sum(wb[i] * preds[i] for i in range(3)))
