# SPDX-License-Identifier: GPL-3.0-only
"""Chemical combination growth model for two-drug dose matrices (GPL-3.0-only).

Published as the `Opal-Chem` entrant on the NCI-ALMANAC / comboFM
external benchmark; see docs/chem/MODEL_CARD.md. The model predicts percent growth
for a (drug A, drug B, cell line, dose A, dose B) row as a correction to the assay's
own expected-growth reference.

Stages, in fit order:
  1. A single ridge over symmetric dose/growth spline features, a rank-12 monotherapy
     SVD embedding with FiLM-style bilinear blocks, and per-drug / per-cell blocks.
  2. A rank-8 shrunk eigen-decomposition of the symmetric drug-by-drug residual matrix.
  3. A 16-feature ridge spline per observed drug pair.

`predict` has two paths that agree to 1.85e-13 over 362,754 rows:
  - the default fast path, which pre-folds every linear and bilinear block into
    lookup tables at fit time and allocates nothing per block while predicting, and
  - the reference path (`reference=True`), which materializes the stage-1 design
    matrix exactly as the research runner did.

Predictions are symmetric in the two drugs to 2.8e-14 by construction: every feature
is built from symmetric functions of the pair, and the per-pair table is keyed on the
canonical (min, max) drug order.

Zero upstream data redistributed. NCI-ALMANAC is US Government Public Domain; see
docs/chem/MODEL_CARD.md for provenance.
"""

import gzip
import io
from numbers import Integral
from pathlib import Path

import numpy as np
from scipy.linalg import solve as linalg_solve

__all__ = ["OpalChemSpline", "load_weights_export"]

# Stage-1 spline knots over potency-scaled single-agent growth.
_KNOTS = (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0)
# Per-drug and per-cell block widths; they set the stage-1 weight layout.
_DRUG_FEATURES = 7
_CELL_FEATURES = 7
# Bilinear embedding blocks folded into lookup tables at fit time.
_EMBEDDING_BLOCKS = 8
# state_dict entries that index the fit rather than parametrize the model.
_INDEX_KEYS = ("pair_lut",)


def _shape_text(width: int | None) -> str:
    return f"(n_rows, {width})" if width else "(n_rows,)"


def _integer_indices(values, name: str, limit: int, width: int | None = None) -> np.ndarray:
    array = np.asarray(values)
    if array.size == 0:
        # An empty sequence carries no dtype, so accept it and fix the shape.
        array = array.reshape((0, width) if width else (0,)).astype(np.int64)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integer indices")
    if array.ndim != (2 if width else 1) or (width and array.shape[1] != width):
        raise ValueError(f"{name} must have shape {_shape_text(width)}")
    array = array.astype(np.int64, copy=False)
    if array.size and (array.min() < 0 or array.max() >= limit):
        raise ValueError(f"{name} out of range for the declared vocabulary of {limit}")
    return array


def _finite_values(values, name: str, n_rows: int, width: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        array = array.reshape((0, width) if width else (0,))
    message = f"{name} must be a finite array of shape {_shape_text(width)} matching pairs"
    if array.ndim != (2 if width else 1) or (width and array.shape[1] != width) or len(array) != n_rows:
        raise ValueError(message)
    if not np.isfinite(array).all():
        raise ValueError(message)
    return array


def _scaled_inputs(eg_a, ga_a, gb_a, ca_a, cb_a):
    """The five row inputs on the internal scales, spelled one way in one place.

    `x / 100.0` and `x * 0.01` are not bit-identical, so the fit and both predict
    paths have to divide, not multiply by a reciprocal.
    """
    return eg_a / 100.0, ga_a / 100.0, gb_a / 100.0, (ca_a + 6.0) / 3.0, (cb_a + 6.0) / 3.0


def _spline_features(eg, ga, gb, ca, cb):
    """The 60 non-intercept stage-1 spline columns, in the order `w1` was fitted in.

    Takes inputs already scaled by `_scaled_inputs`. The fit, the reference path and
    the fast path all read this one list, so they are bit-identical by construction:
    they used to carry separate hand-written copies, which had already drifted on the
    cube and scaling spellings. Squares and cubes are spelled as repeated
    multiplication because `x**3` routes through `pow()` and is ~37x slower than
    `x * x * x` for no gain in accuracy. Returns the columns and the derived
    quantities the per-drug and per-cell blocks reuse.
    """
    S, D_ = ga + gb, np.abs(ga - gb)
    mn, mx = np.minimum(ga, gb), np.maximum(ga, gb)
    prod = ga * gb
    cS, cD = ca + cb, np.abs(ca - cb)
    bliss = -np.sign(prod) * np.abs(prod) / (1.0 + np.abs(ga) + np.abs(gb))
    eg2, mn2, mx2 = eg * eg, mn * mn, mx * mx
    feats = [eg, S, D_, mn, mx, prod, cS, cD, ga * ca + gb * cb, ga * cb + gb * ca, bliss,
             eg2, mn * mx, S * S, D_ * D_, mn2, mx2, eg * cS, mn * cS, mx * cS, prod * cS,
             eg2 * eg, mn2 * mn, mx2 * mx, mn2 * mx, mn * mx2, cS * cS, cD * cD]
    h_mn = [np.maximum(0.0, mn - k) for k in _KNOTS]
    h_mx = [np.maximum(0.0, mx - k) for k in _KNOTS]
    for k, hm, hx in zip(_KNOTS, h_mn, h_mx):
        feats.append(np.maximum(0.0, ga - k) + np.maximum(0.0, gb - k))
        feats.append(hm)
        feats.append(hx)
        feats.append(np.maximum(0.0, eg - k))
    for i in (1, 3):
        for j in (1, 3):
            feats.append(h_mn[i] * h_mx[j])
        feats.append(h_mn[i] * cS)
        feats.append(h_mx[i] * cS)
    return feats, (mn, mx, prod, cS)


def _pair_features(eg, ga, gb, ca, cb):
    """The 16 per-pair spline columns, symmetric in the two drugs.

    Takes inputs already scaled by `_scaled_inputs`, and is read by `_pair_Z` and by
    the fast path, so a column added here reaches both.
    """
    mn, mx = np.minimum(ga, gb), np.maximum(ga, gb)
    cS, cD = ca + cb, np.abs(ca - cb)
    return [np.ones(len(eg)), eg, mn, mx, ga * gb, cS, cD,
            ga * ca + gb * cb, ga * cb + gb * ca, eg * eg, mn * mx,
            np.maximum(0.0, 0.0 - mn), np.maximum(0.0, 0.5 - mn), np.maximum(0.0, mn - 0.5),
            np.maximum(0.0, 0.5 - mx), np.maximum(0.0, eg - 0.5)]



def load_weights_export(path: str | Path) -> dict[str, np.ndarray]:
    """Read a released chemical checkpoint into a plain dict of arrays.

    Integrity is pinned by `release-assets/chem/SHA256SUMS.txt` and re-checked by
    `tools/check_release.py`, so the digest lives in one place rather than also
    being hardcoded here.
    """
    with np.load(Path(path)) as handle:
        return {name: handle[name] for name in handle.files}

def _pin_signs(vectors, partners=None):
    """Force a reproducible sign on each column of a decomposition.

    LAPACK may return any eigenvector as ``v`` or ``-v``, and any singular pair as
    ``(u, v)`` or ``(-u, -v)``; both are correct, and which one comes back depends on
    the build. Predictions are unaffected, because the coefficients fitted on top
    absorb the flip, but the stored embeddings are not, so two machines can produce
    weights that differ only in sign and fail a byte comparison. Pinning the sign of
    each column's largest-magnitude entry to positive removes that freedom. Ties in
    the magnitude go to the lowest index, which is the same everywhere.
    """
    pivot = np.argmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[pivot, np.arange(vectors.shape[1])])
    # A column of exact zeros has no sign to read; leave it as it is.
    signs = np.where(signs == 0.0, 1.0, signs)
    if partners is None:
        return vectors * signs[None, :]
    return vectors * signs[None, :], partners * signs[:, None]


class OpalChemSpline:
    """Predict percent growth for two-drug dose-matrix rows.

    Construct with the drug and cell-line vocabulary sizes, then call
    ``fit(pairs, cells, singles, doses, expected, outcomes)`` and
    ``predict(pairs, cells, singles, doses, expected)``.

    ``pairs`` holds zero-based drug indices in either order, ``cells`` the
    zero-based cell-line index, ``singles`` the two single-agent percent growths
    in the same column order as ``pairs``, ``doses`` the two base-10 log molar
    concentrations in that same order, ``expected`` the assay's expected growth
    for the row, and ``outcomes`` the measured combination percent growth.

    Swapping the drug columns of ``pairs``, ``singles`` and ``doses`` together
    leaves predictions unchanged.

    The fit materializes the stage-1 design matrix, so it needs roughly
    ``8 * n_rows * (61 + 8 * rank_svd + 7 * n_drugs + 7 * n_cells)`` bytes. The
    research run used 4.7 GB of peak resident memory over 290,203 training rows.
    """

    def __init__(self, n_drugs: int, n_cells: int, *, lam_stage1: float = 100.0, rank_svd: int = 12,
                 rank_dd: int = 8, lam_dd: float = 50.0, tau_pair: float = 2.0):
        if not isinstance(n_drugs, Integral) or not isinstance(n_cells, Integral) or n_drugs < 1 or n_cells < 1:
            raise ValueError("n_drugs and n_cells must be positive integers")
        if not isinstance(rank_svd, Integral) or not isinstance(rank_dd, Integral) or rank_svd < 1 or rank_dd < 1:
            raise ValueError("rank_svd and rank_dd must be positive integers")
        # lam_stage1 and tau_pair keep their normal equations invertible: the stage-1
        # design and the per-pair spline both carry structurally collinear columns,
        # so a zero penalty there is singular, not unregularized. lam_dd only scales
        # an eigenvalue shrinkage, where zero means "do not shrink".
        for name, value in (("lam_stage1", lam_stage1), ("tau_pair", tau_pair)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a finite, positive ridge penalty")
        if not np.isfinite(lam_dd) or lam_dd < 0.0:
            raise ValueError("lam_dd must be a finite, non-negative penalty")
        self.n_drugs, self.n_cells = int(n_drugs), int(n_cells)
        self.lam_stage1, self.rank_svd, self.rank_dd, self.lam_dd, self.tau_pair = (
            float(lam_stage1), int(rank_svd), int(rank_dd), float(lam_dd), float(tau_pair)
        )
        self._rank = min(self.rank_svd, self.n_drugs, self.n_cells)
        self._reset()

    def _reset(self) -> None:
        """Declare every fitted array, so a partial fit cannot leave a usable-looking model.

        `fit` mutates the stages in order, so an exception part-way through used to
        leave fresh embeddings beside stale folded tables. `predict` mixes the two,
        which is why this clears the lot and only `fit` may set `_fitted`.
        """
        self._fitted = False
        # Stage 1: the ridge and the embeddings it is fitted against.
        self.w1 = self.drug_emb = self.cell_emb = None
        # Stage 2: the shrunk drug-by-drug residual.
        self.dd_evals = self.dd_vecs = self.dd_mat = None
        # Stage 3: one spline per observed pair, and the index that routes to it.
        self.W_pair = self.pair_lut = None
        # The stage-1 blocks pre-folded for the fast path.
        self.w_p = self.w_d = self.w_c = None
        self.f_es = self.f_ep = self.f_es_ec = self.f_egs_ec = None
        self.f_ecs_ec = self.f_es_ec_eg = self.w_ep_ec = self.w_ep_ec_eg = None

    # ------------------------------------------------------------------ inputs

    def _rows(self, pairs, cells, singles, doses, expected):
        drugs = _integer_indices(pairs, "pairs", self.n_drugs, width=2)
        n = len(drugs)
        cell = _integer_indices(cells, "cells", self.n_cells)
        if len(cell) != n:
            raise ValueError("cells must have shape (n_rows,) matching pairs")
        growth = _finite_values(singles, "singles", n, width=2)
        dose = _finite_values(doses, "doses", n, width=2)
        reference = _finite_values(expected, "expected", n)
        return (drugs[:, 0], drugs[:, 1], cell, reference,
                growth[:, 0], growth[:, 1], dose[:, 0], dose[:, 1])

    # ------------------------------------------------------------------ stage 1

    def _build_svd(self, da, db, ci, ga_a, gb_a):
        n_drugs, n_cells = self.n_drugs, self.n_cells
        totals = np.zeros((n_drugs, n_cells))
        counts = np.zeros((n_drugs, n_cells))
        np.add.at(totals, (da, ci), ga_a)
        np.add.at(counts, (da, ci), 1.0)
        np.add.at(totals, (db, ci), gb_a)
        np.add.at(counts, (db, ci), 1.0)
        grand_mean = float(np.mean(np.concatenate([ga_a, gb_a])))
        monotherapy = np.where(counts > 0, totals / np.maximum(counts, 1.0), grand_mean)
        centered = (monotherapy - monotherapy.mean(axis=1, keepdims=True)) / 50.0
        left, values, right = np.linalg.svd(centered, full_matrices=False)
        # A short singular spectrum truncates the embedding; the folded stage-1
        # layout must use the realized rank, not the requested one.
        rank = min(self.rank_svd, len(values))
        self._rank = rank
        left, right = _pin_signs(left[:, :rank], right[:rank, :])
        self.drug_emb = left * np.sqrt(values[:rank])[None, :]
        self.cell_emb = right.T * np.sqrt(values[:rank])[None, :]

    def _stage1_X(self, da, db, ci, eg_a, ga_a, gb_a, ca_a, cb_a):
        """Materialize the stage-1 design matrix and the width of its spline block."""
        n_drugs, n_cells = self.n_drugs, self.n_cells
        n = len(da)
        eg, ga, gb, ca, cb = _scaled_inputs(eg_a, ga_a, gb_a, ca_a, cb_a)
        feats, (mn, mx, prod, cS) = _spline_features(eg, ga, gb, ca, cb)
        spline = np.column_stack([np.ones(n), *feats])
        ea, eb, ec = self.drug_emb[da], self.drug_emb[db], self.cell_emb[ci]
        e_s, e_p = ea + eb, ea * eb
        e_gs = ea * ga[:, None] + eb * gb[:, None]
        e_cs = ea * ca[:, None] + eb * cb[:, None]
        rows = np.arange(n)
        drug_block = np.zeros((n, _DRUG_FEATURES * n_drugs))
        for k, (fa, fb) in enumerate([
            (np.ones(n), np.ones(n)), (ga, gb), (ca, cb), (eg, eg),
            (np.maximum(0.0, 0.5 - ga), np.maximum(0.0, 0.5 - gb)),
            (np.maximum(0.0, ga - 0.5), np.maximum(0.0, gb - 0.5)), (ga * ca, gb * cb)
        ]):
            drug_block[rows, k * n_drugs + da] += fa
            drug_block[rows, k * n_drugs + db] += fb
        cell_block = np.zeros((n, _CELL_FEATURES * n_cells))
        for k, fc in enumerate([np.ones(n), eg, mn, mx, prod, cS, np.maximum(0.0, 0.5 - mn)]):
            cell_block[rows, k * n_cells + ci] = fc
        design = np.hstack([spline, e_s, e_p, e_s * ec, e_p * ec, e_gs * ec, e_cs * ec,
                            (e_s * ec) * eg[:, None], (e_p * ec) * eg[:, None], drug_block, cell_block])
        return design, spline.shape[1]

    def _pair_Z(self, eg_a, ga_a, gb_a, ca_a, cb_a):
        """The per-pair spline design, from the shared `_pair_features` list."""
        return np.column_stack(_pair_features(*_scaled_inputs(eg_a, ga_a, gb_a, ca_a, cb_a)))

    # ---------------------------------------------------------------------- fit

    def fit(self, pairs, cells, singles, doses, expected, outcomes):
        self._reset()          # a fit that raises must not leave the previous one answering
        da, db, ci, eg_a, ga_a, gb_a, ca_a, cb_a = self._rows(pairs, cells, singles, doses, expected)
        y = _finite_values(outcomes, "outcomes", len(da))
        if len(da) == 0:
            raise ValueError("fit needs at least one measured combination")
        n_drugs = self.n_drugs

        self._build_svd(da, db, ci, ga_a, gb_a)
        X1, n_spline = self._stage1_X(da, db, ci, eg_a, ga_a, gb_a, ca_a, cb_a)
        residual = y - eg_a
        penalty = self.lam_stage1 * np.eye(X1.shape[1])
        penalty[0, 0] = 0.0                       # the intercept is not shrunk
        self.w1 = linalg_solve(X1.T @ X1 + penalty, X1.T @ residual, assume_a="pos")
        res1 = residual - X1 @ self.w1

        # Stage 2: shrunk eigen-decomposition of the symmetric drug-by-drug residual.
        sums = np.zeros((n_drugs, n_drugs))
        weights = np.zeros((n_drugs, n_drugs))
        np.add.at(sums, (da, db), res1)
        np.add.at(weights, (da, db), 1.0)
        np.add.at(sums, (db, da), res1)
        np.add.at(weights, (db, da), 1.0)
        shrunk = np.where(weights > 0, sums / (weights + 5.0), 0.0)
        evals, evecs = np.linalg.eigh(shrunk)
        # A stable sort so eigenvalues of equal magnitude keep ascending index order
        # on every LAPACK build, rather than whichever order this one returned.
        order = np.argsort(-np.abs(evals), kind="stable")[:self.rank_dd]
        magnitude = np.abs(evals[order])
        # With lam_dd = 0 an exactly zero eigenvalue would divide 0 by 0; it carries
        # no residual signal, so it shrinks to zero rather than to NaN.
        denominator = magnitude + self.lam_dd / 50.0
        shrink = np.divide(magnitude, denominator, out=np.zeros_like(magnitude), where=denominator > 0.0)
        self.dd_evals = evals[order] * shrink
        self.dd_vecs = _pin_signs(evecs[:, order])
        self.dd_mat = (self.dd_vecs * self.dd_evals[None, :]) @ self.dd_vecs.T
        res2 = res1 - self.dd_mat[da, db]

        # Stage 3: one ridge spline per observed drug pair, keyed on canonical order.
        canonical = np.minimum(da, db) * n_drugs + np.maximum(da, db)
        observed = np.unique(canonical)
        self.pair_lut = np.full(n_drugs * n_drugs, -1, dtype=np.int32)
        self.pair_lut[observed] = np.arange(len(observed), dtype=np.int32)
        local = self.pair_lut[canonical]
        Z = self._pair_Z(eg_a, ga_a, gb_a, ca_a, cb_a)
        width = Z.shape[1]
        gram = np.zeros((len(observed), width, width))
        target = np.zeros((len(observed), width))
        for j1 in range(width):
            np.add.at(target[:, j1], local, Z[:, j1] * res2)
            for j2 in range(j1, width):
                np.add.at(gram[:, j1, j2], local, Z[:, j1] * Z[:, j2])
                if j2 != j1:
                    gram[:, j2, j1] = gram[:, j1, j2]
        self.W_pair = np.linalg.solve(gram + self.tau_pair * np.eye(width)[None, :, :],
                                      target[:, :, None])[:, :, 0]

        self._fold_stage1(n_spline)
        self._fitted = True
        return self

    def _fold_stage1(self, n_spline: int) -> None:
        """Pre-fold the stage-1 weights so the fast path allocates no block matrices."""
        rank, n_drugs, n_cells = self._rank, self.n_drugs, self.n_cells
        self.w_p = self.w1[:n_spline].copy()
        w_f = self.w1[n_spline:n_spline + _EMBEDDING_BLOCKS * rank].reshape(_EMBEDDING_BLOCKS, rank)
        self.f_es = self.drug_emb @ w_f[0]
        self.f_ep = (self.drug_emb * w_f[1][None, :]) @ self.drug_emb.T + self.dd_mat
        self.f_es_ec = (self.drug_emb * w_f[2][None, :]) @ self.cell_emb.T
        self.w_ep_ec = w_f[3].copy()
        self.f_egs_ec = (self.drug_emb * w_f[4][None, :]) @ self.cell_emb.T
        self.f_ecs_ec = (self.drug_emb * w_f[5][None, :]) @ self.cell_emb.T
        self.f_es_ec_eg = (self.drug_emb * w_f[6][None, :]) @ self.cell_emb.T
        self.w_ep_ec_eg = w_f[7].copy()
        offset = n_spline + _EMBEDDING_BLOCKS * rank
        self.w_d = self.w1[offset:offset + _DRUG_FEATURES * n_drugs].reshape(_DRUG_FEATURES, n_drugs).copy()
        offset += _DRUG_FEATURES * n_drugs
        self.w_c = self.w1[offset:offset + _CELL_FEATURES * n_cells].reshape(_CELL_FEATURES, n_cells).copy()

    # ------------------------------------------------------------------ predict

    def predict(self, pairs, cells, singles, doses, expected, *, reference: bool = False, chunk: int = 16384):
        """Predict percent growth. The fast path is the default; `reference=True`
        rebuilds the stage-1 design matrix instead, for verification."""
        if not self._fitted:
            raise ValueError("fit the model before predicting")
        if not isinstance(chunk, Integral) or chunk < 1:
            raise ValueError("chunk must be a positive integer")
        rows = self._rows(pairs, cells, singles, doses, expected)
        if len(rows[0]) == 0:
            return np.empty(0, dtype=np.float64)
        path = self._predict_reference if reference else self._predict_fast
        return path(*rows, chunk=int(chunk))

    def _predict_reference(self, da, db, ci, eg_a, ga_a, gb_a, ca_a, cb_a, *, chunk):
        n = len(da)
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            sl = slice(start, stop)
            X1, _ = self._stage1_X(da[sl], db[sl], ci[sl], eg_a[sl], ga_a[sl], gb_a[sl], ca_a[sl], cb_a[sl])
            pred = eg_a[sl] + X1 @ self.w1 + np.sum(
                (self.dd_vecs[da[sl]] * self.dd_vecs[db[sl]]) * self.dd_evals[None, :], axis=1)
            canonical = np.minimum(da[sl], db[sl]) * self.n_drugs + np.maximum(da[sl], db[sl])
            local = self.pair_lut[canonical]
            seen = local >= 0
            if seen.any():
                Z = self._pair_Z(eg_a[sl][seen], ga_a[sl][seen], gb_a[sl][seen], ca_a[sl][seen], cb_a[sl][seen])
                pred[seen] += np.sum(self.W_pair[local[seen]] * Z, axis=1)
            out[sl] = pred
        return out

    def _predict_fast(self, da, db, ci, eg_a, ga_a, gb_a, ca_a, cb_a, *, chunk):
        n = len(da)
        out = np.empty(n, dtype=np.float64)
        wp, wd, wc = self.w_p, self.w_d, self.w_c
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            da_c, db_c, ci_c = da[start:stop], db[start:stop], ci[start:stop]
            eg_c = eg_a[start:stop]
            ga_c, gb_c, ca_c, cb_c = ga_a[start:stop], gb_a[start:stop], ca_a[start:stop], cb_a[start:stop]
            # The same scaling and the same feature list the fit used. Accumulating the
            # columns one at a time is what keeps this path allocation-free: the list
            # is shared with `_stage1_X`, the design matrix is not.
            eg, ga, gb, ca, cb = _scaled_inputs(eg_c, ga_c, gb_c, ca_c, cb_c)
            spline, (mn, mx, prod, cS) = _spline_features(eg, ga, gb, ca, cb)
            p = eg_c + wp[0]
            for j, feature in enumerate(spline, start=1):
                p += wp[j] * feature

            p += self.f_es[da_c] + self.f_es[db_c] + self.f_ep[da_c, db_c]
            p += self.f_es_ec[da_c, ci_c] + self.f_es_ec[db_c, ci_c]
            p += self.f_egs_ec[da_c, ci_c] * ga + self.f_egs_ec[db_c, ci_c] * gb
            p += self.f_ecs_ec[da_c, ci_c] * ca + self.f_ecs_ec[db_c, ci_c] * cb
            p += (self.f_es_ec_eg[da_c, ci_c] + self.f_es_ec_eg[db_c, ci_c]) * eg
            ep_ec = (self.drug_emb[da_c] * self.drug_emb[db_c]) * self.cell_emb[ci_c]
            p += ep_ec @ self.w_ep_ec + (ep_ec @ self.w_ep_ec_eg) * eg

            p += (wd[0, da_c] + wd[0, db_c] + wd[1, da_c] * ga + wd[1, db_c] * gb
                  + wd[2, da_c] * ca + wd[2, db_c] * cb)
            p += (wd[3, da_c] + wd[3, db_c]) * eg
            p += wd[4, da_c] * np.maximum(0.0, 0.5 - ga) + wd[4, db_c] * np.maximum(0.0, 0.5 - gb)
            p += wd[5, da_c] * np.maximum(0.0, ga - 0.5) + wd[5, db_c] * np.maximum(0.0, gb - 0.5)
            p += wd[6, da_c] * (ga * ca) + wd[6, db_c] * (gb * cb)

            p += (wc[0, ci_c] + wc[1, ci_c] * eg + wc[2, ci_c] * mn + wc[3, ci_c] * mx
                  + wc[4, ci_c] * prod + wc[5, ci_c] * cS + wc[6, ci_c] * np.maximum(0.0, 0.5 - mn))

            canonical = np.minimum(da_c, db_c) * self.n_drugs + np.maximum(da_c, db_c)
            local = self.pair_lut[canonical]
            seen = local >= 0
            if seen.any():
                Wp = self.W_pair[local[seen]]
                # Driven by the shared `_pair_features` list rather than 16 hardcoded
                # column indices, which silently ignored any column added to it.
                bump = np.zeros(len(Wp))
                for j, feature in enumerate(
                        _pair_features(eg[seen], ga[seen], gb[seen], ca[seen], cb[seen])):
                    bump += Wp[:, j] * feature
                p[seen] += bump
            out[start:stop] = p
        return out

    # ----------------------------------------------------------------- records

    def state_dict(self) -> dict[str, np.ndarray]:
        """The stored arrays. `pair_lut` indexes the fit and is not a parameter."""
        if not self._fitted:
            raise ValueError("fit the model before reading its state")
        return {"w1": self.w1, "drug_emb": self.drug_emb, "cell_emb": self.cell_emb,
                "dd_vecs": self.dd_vecs, "dd_evals": self.dd_evals, "W_pair": self.W_pair,
                "pair_lut": self.pair_lut}

    def load_state_dict(self, state: dict) -> "OpalChemSpline":
        """Restore a fitted model from `state_dict()` output, for released weights.

        Only the fitted arrays are stored. `dd_mat` and the folded stage-1 tables are
        derived here exactly as `fit` derives them, so a loaded model and the model it
        was exported from take the same fast path. The spline width is recovered from
        the stage-1 layout, which is `n_spline` coefficients followed by the embedding,
        per-drug and per-cell blocks.
        """
        missing = {"w1", "drug_emb", "cell_emb", "dd_vecs", "dd_evals", "W_pair", "pair_lut"}
        missing -= set(state)
        if missing:
            raise ValueError(f"the checkpoint is missing {sorted(missing)}")
        self._reset()
        self.w1 = np.asarray(state["w1"], dtype=np.float64)
        self.drug_emb = np.asarray(state["drug_emb"], dtype=np.float64)
        self.cell_emb = np.asarray(state["cell_emb"], dtype=np.float64)
        self.dd_vecs = np.asarray(state["dd_vecs"], dtype=np.float64)
        self.dd_evals = np.asarray(state["dd_evals"], dtype=np.float64)
        self.W_pair = np.asarray(state["W_pair"], dtype=np.float64)
        self.pair_lut = np.asarray(state["pair_lut"], dtype=np.int32)
        if self.drug_emb.shape[0] != self.n_drugs or self.cell_emb.shape[0] != self.n_cells:
            raise ValueError("the checkpoint was fitted for a different drug or cell vocabulary")
        self._rank = int(self.drug_emb.shape[1])
        self.dd_mat = (self.dd_vecs * self.dd_evals[None, :]) @ self.dd_vecs.T
        blocks = (_EMBEDDING_BLOCKS * self._rank
                  + _DRUG_FEATURES * self.n_drugs + _CELL_FEATURES * self.n_cells)
        n_spline = int(len(self.w1) - blocks)
        if n_spline <= 0:
            raise ValueError("the checkpoint's stage-1 weights are the wrong length")
        self._fold_stage1(n_spline)
        self._fitted = True
        return self

    def footprint(self) -> dict[str, int]:
        """Parameter count and the compressed size of the recorded export.

        The archive member names and dtypes are those of the sealed research run,
        so `n_params`, `raw_bytes` and `gzip_bytes` stay comparable with the
        published receipts. That archive holds the parameters only: `index_bytes`
        reports the `n_drugs * n_drugs` int32 pair index separately, which routes a
        row to its per-pair spline and has to ship with the weights.
        """
        state = self.state_dict()
        n_params = int(sum(value.size for name, value in state.items() if name not in _INDEX_KEYS))
        buffer = io.BytesIO()
        np.savez(buffer,
                 w1=self.w1.astype(np.float32), de=self.drug_emb.astype(np.float16),
                 ce=self.cell_emb.astype(np.float16), dd_v=self.dd_vecs.astype(np.float16),
                 dd_e=self.dd_evals.astype(np.float32), Wp=self.W_pair.astype(np.float16))
        raw = buffer.getvalue()
        return {"n_params": n_params, "raw_bytes": len(raw),
                "gzip_bytes": len(gzip.compress(raw, compresslevel=6, mtime=0)),
                "index_bytes": int(self.pair_lut.nbytes)}
