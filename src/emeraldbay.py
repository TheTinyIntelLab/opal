# SPDX-License-Identifier: GPL-3.0-only
"""EmeraldBay — Hierarchical Denoised Symmetric Physics + Similarity-Gated Synergy.

Published as Opal-EmeraldBay on the emeraldbay-chem Opal-Bench track; see
docs/emeraldbay/MODEL_CARD.md, which maps that name to the sealed entrant id.

License: GPL-3.0-only
"""
from __future__ import annotations
import gzip
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

__all__ = ["OpalEmeraldBay", "load_weights_export"]


WEIGHTS_SHA256 = "469f6cc13e48296cb382b1b756652e66533ee472184318881cb054bf1ee8ed2b"


def load_weights_export(path: str | Path) -> dict[str, np.ndarray]:
    """Load the verified historical FP16 arrays for inspection.

    Inference also needs the fitted normalization statistics, lookup keys,
    gating context and adaptation state. Use `fit` to construct that state.
    """
    path = Path(path)
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"EmeraldBay weights SHA-256 mismatch: {path}")
    with np.load(BytesIO(contents), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _fast_svd_right(M: np.ndarray, k: int, n_iter: int = 3) -> np.ndarray:
    """Deterministic randomized subspace iteration for top-k right singular vectors."""
    N, G = M.shape
    k = min(k, N, G)
    if min(N, G) <= 64:
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        return Vt[:k].T
    rng = np.random.default_rng(0)
    oversamp = min(k + 12, N, G)
    Omega = rng.standard_normal((G, oversamp))
    Q, _ = np.linalg.qr(M @ Omega)
    for _ in range(n_iter):
        Qz, _ = np.linalg.qr(M.T @ Q)
        Q, _ = np.linalg.qr(M @ Qz)
    _, _, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    return Vt[:k].T


def _symm_gene_feats(YA: np.ndarray, YB: np.ndarray):
    S = YA + YB
    D = np.abs(YA - YB)
    M = np.where(np.abs(YA) >= np.abs(YB), YA, YB)
    M = np.where(np.abs(YA) == np.abs(YB), 0.5 * S, M)
    B = -np.sign(YA * YB) * np.abs(YA * YB) / (1.0 + np.abs(YA) + np.abs(YB))
    na = np.linalg.norm(YA, axis=1, keepdims=True) + 1e-8
    nb = np.linalg.norm(YB, axis=1, keepdims=True) + 1e-8
    Iso = (na / (na + nb)) * YA + (nb / (na + nb)) * YB
    return S, D, M, B, Iso


class _LegacyEmeraldBay:
    """Historical numerical order used for frozen benchmark predictions.

    Architecture (strictly pair-symmetric, additive starting point, explicit dose & context):
      Stage 1: Universal gene-wise symmetric physics backbone over Hill-interpolated raw and
               manifold/cross-context denoised single-drug effects (additive sum, |A-B|,
               dominant single, Bliss saturation, potency-weighted Loewe isobole).
      Stage 2: Dose-aware chemical-similarity-gated low-rank FiLM context-modulated synergy
               residual + gain-modulated Empirical-Bayes pair residual in residual SVD space.
      Stage 3: Principled few-shot target-context adaptation (shrunk amplitude gain +
               eigenvalue-weighted Empirical-Bayes subspace residual shift).
    """

    def __init__(
        self,
        dataset,
        s_rank: int = 24,
        r_rank: int = 24,
        lam_gene: float = 200.0,
        lam_res: float = 40.0,
        gate_bw: float = 0.12,
        dose_gate_bw: float = 0.25,
        hill_n: float = 0.75,
        fs_tau: float = 8.0,
        fs_gain_tau: float = 16.0,
    ):
        self.ds = dataset
        self.s_rank = s_rank
        self.r_rank = r_rank
        self.lam_gene = lam_gene
        self.lam_res = lam_res
        self.gate_bw = gate_bw
        self.dose_gate_bw = dose_gate_bw
        self.hill_n = hill_n
        self.fs_tau = fs_tau
        self.fs_gain_tau = fs_gain_tau
        self._fs_gain = 1.0
        self._fs_shift = None

    def reset_adapt(self):
        self._fs_gain = 1.0
        self._fs_shift = None

    def _get_singles_mat(self, records: list[dict]):
        YA = np.empty((len(records), self.ds.n_genes), dtype=np.float64)
        YB = np.empty((len(records), self.ds.n_genes), dtype=np.float64)
        for i, r in enumerate(records):
            if "y_a" in r and "y_b" in r:
                YA[i], YB[i] = r["y_a"], r["y_b"]
            else:
                YA[i] = self.ds.estimate_single(r["context"], r["drug_a"], r["dose_a"], mode="hill", hill_n=self.hill_n)
                YB[i] = self.ds.estimate_single(r["context"], r["drug_b"], r["dose_b"], mode="hill", hill_n=self.hill_n)
        return YA, YB

    def _fit_single_priors(self, train_records: list[dict]):
        train_ctxs = sorted(set(r["context"] for r in train_records))
        train_drugs = set(r["drug_a"] for r in train_records) | set(r["drug_b"] for r in train_records)
        singles_mat, by_dd, by_drug = [], {}, {}
        for cl in train_ctxs:
            for (d, dose), eff in self.ds.singles[cl].items():
                singles_mat.append(eff)
                if d in train_drugs:
                    by_dd.setdefault((d, dose), []).append(eff)
                    by_drug.setdefault(d, []).append(eff)
        self.Us = _fast_svd_right(np.stack(singles_mat, axis=0), self.s_rank)
        self.mu_dd_z = {k: (np.mean(v, axis=0) @ self.Us) for k, v in by_dd.items() if len(v) >= 3}
        self.mu_drug_z = {k: (np.mean(v, axis=0) @ self.Us) for k, v in by_drug.items() if len(v) >= 3}

    def _denoise_one_z(self, drug: str, dose: float, y_obs: np.ndarray) -> tuple[np.ndarray, float]:
        z_obs = y_obs @ self.Us
        mu_z = self.mu_dd_z.get((drug, dose), self.mu_drug_z.get(drug, None))
        if mu_z is None:
            return z_obs, 1.0
        gain = float(np.clip(np.dot(z_obs, mu_z) / (float(np.dot(mu_z, mu_z)) + 1e-4), -0.5, 3.0))
        return 0.65 * (gain * mu_z) + 0.35 * z_obs, gain

    def _denoise_pair(self, records: list[dict], YA: np.ndarray, YB: np.ndarray):
        N = len(records)
        ZA = np.empty((N, self.Us.shape[1]), dtype=np.float64)
        ZB = np.empty((N, self.Us.shape[1]), dtype=np.float64)
        ga = np.empty((N, 1), dtype=np.float64)
        gb = np.empty((N, 1), dtype=np.float64)
        for i, r in enumerate(records):
            ZA[i], ga[i, 0] = self._denoise_one_z(r["drug_a"], r["dose_a"], YA[i])
            ZB[i], gb[i, 0] = self._denoise_one_z(r["drug_b"], r["dose_b"], YB[i])
        return ZA @ self.Us.T, ZB @ self.Us.T, ga, gb

    def _build_F(self, DA: np.ndarray, DB: np.ndarray, YA: np.ndarray, YB: np.ndarray) -> np.ndarray:
        Sd, Dd, Md, Bd, Isod = _symm_gene_feats(DA, DB)
        Sr = YA + YB
        return np.stack([Sd, Dd, Md, Bd, Isod, Sr, np.ones_like(Sd)], axis=2)

    def _pair_sig(self, records: list[dict]):
        fa = np.stack([self.ds.drug_feats[r["drug_a"]] for r in records], axis=0)
        fb = np.stack([self.ds.drug_feats[r["drug_b"]] for r in records], axis=0)
        fa = fa / (np.linalg.norm(fa, axis=1, keepdims=True) + 1e-8)
        fb = fb / (np.linalg.norm(fb, axis=1, keepdims=True) + 1e-8)
        sig = np.hstack([fa + fb, np.abs(fa - fb)])
        sig = sig / (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-8)
        la = np.array([np.log10(r["dose_a"] + 1e-6) for r in records])[:, None]
        lb = np.array([np.log10(r["dose_b"] + 1e-6) for r in records])[:, None]
        return sig, np.hstack([la + lb, np.abs(la - lb)])

    def _gate(self, records: list[dict]) -> np.ndarray:
        S, D = self._pair_sig(records)
        chem_d2 = (1.0 - np.clip(S @ self.tr_sigs.T, -1.0, 1.0)) ** 2
        d1 = np.sum(D * D, axis=1, keepdims=True)
        d2 = np.sum(self.tr_doses * self.tr_doses, axis=1, keepdims=True)
        dose_d2 = np.maximum(d1 + d2.T - 2.0 * (D @ self.tr_doses.T), 0.0)
        g_mat = np.exp(-chem_d2 / (2.0 * self.gate_bw ** 2)) * np.exp(-dose_d2 / (2.0 * self.dose_gate_bw ** 2))
        return np.max(g_mat, axis=1, keepdims=True)

    def _film(self, drug_sum: np.ndarray, zc: np.ndarray) -> np.ndarray:
        return drug_sum * np.tanh(zc[:, :6])

    def _res_X(self, records: list[dict], DA: np.ndarray, DB: np.ndarray, ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
        za = DA @ self.Ur
        zb = DB @ self.Ur
        C = np.stack([self.ds.controls[r["context"]] for r in records], axis=0)
        zc = (C - self.c_mean) @ self.Uc
        fa = (np.stack([self.ds.drug_feats[r["drug_a"]] for r in records], axis=0) - self.f_mean) @ self.Uf
        fb = (np.stack([self.ds.drug_feats[r["drug_b"]] for r in records], axis=0) - self.f_mean) @ self.Uf
        la = np.array([np.log10(r["dose_a"] + 1e-6) for r in records])[:, None]
        lb = np.array([np.log10(r["dose_b"] + 1e-6) for r in records])[:, None]
        film = self._film(fa + fb, zc)
        return np.hstack([
            za + zb, np.abs(za - zb), za * zb,
            fa + fb, fa * fb,
            zc, film,
            ga + gb, np.abs(ga - gb),
            la + lb, np.abs(la - lb),
            np.ones((len(records), 1)),
        ])

    def fit(self, train_records: list[dict]):
        self._fit_single_priors(train_records)
        YA, YB = self._get_singles_mat(train_records)
        Y = np.stack([r["y"] for r in train_records], axis=0)
        DA, DB, ga, gb = self._denoise_pair(train_records, YA, YB)

        # Stage 1: Universal symmetric physics backbone
        F = self._build_F(DA, DB, YA, YB)
        p = F.shape[2]
        Xg = F.reshape(-1, p)
        self.w_glob = np.linalg.solve(Xg.T @ Xg + 1e-2 * np.eye(p), Xg.T @ Y.ravel())
        A = np.einsum("ngi,ngj->gij", F, F) + self.lam_gene * np.eye(p)[None, :, :]
        rhs = np.einsum("ngi,ng->gi", F, Y) + self.lam_gene * self.w_glob[None, :]
        self.W_phys = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]

        P_phys = np.einsum("ngi,gi->ng", F, self.W_phys)
        R = Y - P_phys

        # Stage 2: Residual synergy manifold + FiLM context/chemical head
        self.Ur = _fast_svd_right(R, self.r_rank)
        C = np.stack([self.ds.controls[r["context"]] for r in train_records], axis=0)
        self.c_mean = C.mean(axis=0)
        self.Uc = _fast_svd_right(C - self.c_mean, 8)
        all_f = np.stack(list(self.ds.drug_feats.values()), axis=0)
        self.f_mean = all_f.mean(axis=0)
        self.Uf = _fast_svd_right(all_f - self.f_mean, 6)

        seen = {}
        for r in train_records:
            pk = tuple(sorted(((r["drug_a"], r["dose_a"]), (r["drug_b"], r["dose_b"]))))
            seen[pk] = r
        self.tr_sigs, self.tr_doses = self._pair_sig(list(seen.values()))

        X = self._res_X(train_records, DA, DB, ga, gb)
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0) + 1e-6
        Xn = (X - self.x_mean) / self.x_std
        Z_res = R @ self.Ur
        self.W_res = np.linalg.solve(Xn.T @ Xn + self.lam_res * np.eye(Xn.shape[1]), Xn.T @ Z_res)

        R_z2 = Z_res - Xn @ self.W_res
        by_pair, by_pair_g = {}, {}
        for i, r in enumerate(train_records):
            pk = tuple(sorted(((r["drug_a"], r["dose_a"]), (r["drug_b"], r["dose_b"]))))
            by_pair.setdefault(pk, []).append(R_z2[i])
            by_pair_g.setdefault(pk, []).append(float(ga[i, 0] + gb[i, 0] - 2.0))
        self.pair_z0, self.pair_zg = {}, {}
        for pk, vals in by_pair.items():
            V = np.stack(vals, axis=0)
            n = len(V)
            mu = (n / (n + 5.0)) * np.mean(V, axis=0)
            self.pair_z0[pk] = mu
            if n >= 8:
                gv = np.array(by_pair_g[pk])[:, None]
                self.pair_zg[pk] = np.sum(gv * (V - mu), axis=0) / (float(np.sum(gv * gv)) + 15.0)

        self.res_z_var = np.var(R_z2, axis=0) + 1e-4
        self.res_z_var = self.res_z_var / (np.mean(self.res_z_var) + 1e-8)

        # Quantize learned weight matrices through float16 so inference matches serialized weights
        self.Us = self.Us.astype(np.float16).astype(np.float64)
        self.Ur = self.Ur.astype(np.float16).astype(np.float64)
        self.W_phys = self.W_phys.astype(np.float16).astype(np.float64)
        self.W_res = self.W_res.astype(np.float16).astype(np.float64)
        self.Uc = self.Uc.astype(np.float16).astype(np.float64)
        self.Uf = self.Uf.astype(np.float16).astype(np.float64)

    def _predict_base(self, records: list[dict]) -> np.ndarray:
        YA, YB = self._get_singles_mat(records)
        DA, DB, ga, gb = self._denoise_pair(records, YA, YB)
        F = self._build_F(DA, DB, YA, YB)
        P_phys = np.einsum("ngi,gi->ng", F, self.W_phys)

        Xn = (self._res_X(records, DA, DB, ga, gb) - self.x_mean) / self.x_std
        Z = self._gate(records) * (Xn @ self.W_res)
        for i, r in enumerate(records):
            pk = tuple(sorted(((r["drug_a"], r["dose_a"]), (r["drug_b"], r["dose_b"]))))
            if pk in self.pair_z0:
                Z[i] = Z[i] + self.pair_z0[pk]
                if pk in self.pair_zg:
                    Z[i] = Z[i] + self.pair_zg[pk] * float(ga[i, 0] + gb[i, 0] - 2.0)
        return P_phys + Z @ self.Ur.T

    def adapt(self, support_records: list[dict]):
        if not support_records:
            return
        P = self._predict_base(support_records)
        Y = np.stack([r["y"] for r in support_records], axis=0)
        k = len(support_records)
        gamma = float(np.clip((float(np.sum(P * Y)) + self.fs_gain_tau) / (float(np.sum(P * P)) + self.fs_gain_tau), 0.5, 1.6))
        self._fs_gain = gamma
        R = Y - gamma * P
        Rz = R @ self.Ur
        w_j = k / (k + self.fs_tau / (self.res_z_var + 0.1))
        dz = w_j * np.mean(Rz, axis=0)
        R_orth = R - Rz @ self.Ur.T
        self._fs_shift = dz @ self.Ur.T + (k / (k + 12.0)) * np.mean(R_orth, axis=0)

    def predict(self, records: list[dict]) -> np.ndarray:
        P = self._predict_base(records) * self._fs_gain
        return P + self._fs_shift if self._fs_shift is not None else P

    def weight_arrays_fp16(self) -> dict[str, np.ndarray]:
        arrs = {
            "Us": self.Us.astype(np.float16),
            "W_phys": self.W_phys.astype(np.float16),
            "Ur": self.Ur.astype(np.float16),
            "Uc": self.Uc.astype(np.float16),
            "Uf": self.Uf.astype(np.float16),
            "W_res": self.W_res.astype(np.float16),
        }
        if self.pair_z0:
            arrs["pair_z0"] = np.stack(list(self.pair_z0.values())).astype(np.float16)
        if self.pair_zg:
            arrs["pair_zg"] = np.stack(list(self.pair_zg.values())).astype(np.float16)
        if self.mu_dd_z:
            arrs["mu_dd_z"] = np.stack(list(self.mu_dd_z.values())).astype(np.float16)
        return arrs

    def footprint(self) -> dict:
        arrs = self.weight_arrays_fp16()
        # Include the fit-time arrays omitted by the historical FP16 export.
        for name in ("w_glob", "c_mean", "f_mean", "tr_sigs", "tr_doses",
                     "x_mean", "x_std", "res_z_var"):
            arrs[name] = getattr(self, name).astype(np.float16)
        if self.mu_drug_z:
            arrs["mu_drug_z"] = np.stack(list(self.mu_drug_z.values())).astype(np.float16)
        raw = b"".join(np.ascontiguousarray(array).tobytes() for array in arrs.values())
        return {
            "n_params": sum(array.size for array in arrs.values()),
            "raw_bytes": len(raw),
            "gzip_bytes": len(gzip.compress(raw, compresslevel=9, mtime=0)),
        }


class OpalEmeraldBay(_LegacyEmeraldBay):
    """Predict combination expression effects from matched single-drug profiles.

    The dataset provides `n_genes`, `singles[context][(drug, dose)]`,
    `controls[context]`, `drug_feats[drug]` and `estimate_single` for unmeasured
    doses. Records provide `context`, `drug_a`, `dose_a`, `drug_b`, `dose_b`
    and optionally both single-drug vectors `y_a` and `y_b`. Training and
    support records also carry the observed combination effect vector `y`.
    """

    _fitted = False

    def _expression_vector(self, value, field: str) -> np.ndarray:
        message = f"{field} must be a finite expression vector of shape ({self.ds.n_genes},)"
        try:
            vector = np.asarray(value)
        except (TypeError, ValueError) as error:
            raise ValueError(message) from error
        if vector.shape != (self.ds.n_genes,) or np.iscomplexobj(vector):
            raise ValueError(message)
        try:
            vector = vector.astype(np.float64, copy=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(message) from error
        if not np.isfinite(vector).all():
            raise ValueError(message)
        return vector

    def _canonicalize(self, records: list[dict], *, observed: bool = False) -> list[dict]:
        ordered = []
        for record in records:
            a = (record["drug_a"], record["dose_a"])
            b = (record["drug_b"], record["dose_b"])
            has_a = "y_a" in record
            if has_a != ("y_b" in record):
                raise ValueError("Supply both single-drug vectors (y_a and y_b) or omit both")
            row = record.copy()
            if observed:
                row["y"] = self._expression_vector(row.get("y"), "y")
            if has_a:
                row["y_a"] = self._expression_vector(row["y_a"], "y_a")
                row["y_b"] = self._expression_vector(row["y_b"], "y_b")
            swap = a > b
            if a == b and has_a:
                # A repeated drug and dose can still carry distinct observed profiles.
                swap = row["y_a"].tobytes() > row["y_b"].tobytes()
            if swap:
                row.update(drug_a=b[0], dose_a=b[1], drug_b=a[0], dose_b=a[1])
                if has_a:
                    row["y_a"], row["y_b"] = row["y_b"], row["y_a"]
            if not has_a:
                for side in ("a", "b"):
                    profile = self.ds.estimate_single(
                        row["context"], row[f"drug_{side}"], row[f"dose_{side}"], mode="hill", hill_n=self.hill_n,
                    )
                    row[f"y_{side}"] = self._expression_vector(profile, f"estimated y_{side}")
            ordered.append(row)
        return ordered

    def _film(self, drug_sum: np.ndarray, zc: np.ndarray) -> np.ndarray:
        # Small panels and training sets can yield fewer than six PCs.
        width = min(drug_sum.shape[1], zc.shape[1])
        return drug_sum[:, :width] * np.tanh(zc[:, :width])

    def fit(self, train_records: list[dict]) -> OpalEmeraldBay:
        if not train_records:
            raise ValueError("EmeraldBay fit requires at least one training record")
        ordered = self._canonicalize(train_records, observed=True)
        self._fitted = False
        super().fit(ordered)
        self.reset_adapt()
        self._fitted = True
        return self

    def adapt(self, support_records: list[dict]) -> OpalEmeraldBay:
        if not self._fitted:
            raise ValueError("fit the model before adapting")
        super().adapt(self._canonicalize(support_records, observed=True))
        return self

    def predict(self, records: list[dict]) -> np.ndarray:
        if not self._fitted:
            raise ValueError("fit the model before predicting")
        if not records:
            return np.empty((0, self.ds.n_genes), dtype=np.float64)
        return super().predict(self._canonicalize(records))
