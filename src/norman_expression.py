"""Opal v2 Norman Expression Model (GPL-3.0-only).

Biophysical Epistatic Dominance + Multi-Scale Denoised Symmetric Kernel
in Singles-SVD Subspace with Sparse Emergent-Gene Head.

Architecture (23,560 parameters at full-DEV k=86, 44.0 KB gzipped):
  1. Zero-shot Empirical Bayes denoising of measured singles using control_sd & single_n_cells.
  2. Zero-shot concordant transcriptional saturation: s_a + s_b - gamma * conc(s_a, s_b).
  3. Perturbation-level Epistatic Dominance & Partner-Suppression Law (210 scalar params):
         (1 + d_a - s_b) * s_a + (1 + d_b - s_a) * s_b - gamma * conc(s_a, s_b)
     100% pair-order symmetric; transfers directly to 1-seen pairs with unseen partners.
  4. Multi-scale denoised symmetric kernel (partner identity + cosine + cosine-product
     + shared-partner x similar-partner I*C + dual-scale RBF, k-adaptive alpha) solved in:
       (a) Exact Singles-SVD subspace (rank 105; basis derived deterministically from singles)
       (b) Training-residual-selected Sparse Emergent-Gene Head (top 600 orthogonal genes, rank 20)
     stored in float16 for tiny artifact footprint.

Zero upstream data or embeddings redistributed. GPL-3.0-only.
"""
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve, eigh


# Signs of the largest-magnitude gene loading on each frozen SVD component.
# LAPACK may choose the opposite orientation on other platforms.
_FROZEN_SVD_SIGNS = "--++++--+++-+-+---+------+++++-----+-+-++---++----++++-+++-+++--+-+--++++--+--+---++-----+-+--++++-++-+--"
_HYPERPARAMETERS = {
    "eb_c": 1.5, "gamma": 0.30, "lam_epi": 15.0,
    "w_mu": 0.15, "w_id": 2.0, "w_cos": 1.0, "w_prd": 2.0, "w_ic": 1.5,
    "w_rbf": 0.5, "w_rbf05": 0.5, "alpha_base": 0.25, "alpha_k": 1.5,
    "subspace_rank": 105, "emergent_m": 600, "emergent_rank": 20,
}


def _fast_svd(M: np.ndarray, rank: int):
    n = M.shape[0]
    r = min(rank, n)
    G = M @ M.T
    evals, evecs = eigh(G, subset_by_index=[n - r, n - 1])
    idx = np.argsort(-evals, kind="stable")        # stable descending, so tied components keep index order
    evals = np.maximum(evals[idx], 0.0)
    U = evecs[:, idx]
    s = np.sqrt(evals)
    keep = s > 1e-12
    U, s = U[:, keep], s[keep]
    Vt = (U.T @ M) / s[:, None]
    return U * s[None, :], Vt


def _conc(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    same = (sa * sb) > 0
    return np.where(same, np.sign(sa) * np.minimum(np.abs(sa), np.abs(sb)), 0.0)


__all__ = ["OpalNormanExpression", "make_opal_norman_expression"]


class OpalNormanExpression:
    """Frozen DEV Champion (C7_Sharp) for the norman-expression benchmark track."""

    def __init__(self, ctx: dict):
        required = {"singles", "control_sd", "single_n_cells"}
        if missing := required.difference(ctx):
            raise ValueError(f"Missing Norman context inputs: {', '.join(sorted(missing))}")
        s_raw = np.asarray(ctx["singles"], dtype=np.float64)
        ctrl_sd = np.asarray(ctx["control_sd"], dtype=np.float64)
        n_cells = np.asarray(ctx["single_n_cells"], dtype=np.float64)
        if s_raw.ndim != 2 or not all(s_raw.shape):
            raise ValueError("singles must be a nonempty target-by-gene matrix")
        if ctrl_sd.shape != (s_raw.shape[1],) or n_cells.shape != (s_raw.shape[0],):
            raise ValueError("control_sd and single_n_cells must align with the singles matrix")
        if not all(np.isfinite(a).all() for a in (s_raw, ctrl_sd, n_cells)):
            raise ValueError("Norman context inputs must be finite")
        if np.any(ctrl_sd < 0) or np.any(n_cells <= 0):
            raise ValueError("control_sd must be nonnegative and single_n_cells must be positive")
        if max(s_raw.shape) > np.iinfo(np.int16).max + 1:
            raise ValueError("Norman context indices must fit in int16")

        # Hyperparameters frozen on DEV prior to sealed holdout confirmation
        vars(self).update(_HYPERPARAMETERS)

        # Stage 1: Empirical Bayes denoised singles (computed strictly from ctx)
        var_n = (ctrl_sd[None, :] ** 2) / n_cells[:, None]
        w_eb = (s_raw ** 2) / (s_raw ** 2 + self.eb_c * var_n + 1e-12)
        self.s_eb = s_raw * w_eb
        self.n_t, self.n_genes = self.s_eb.shape

        # Precompute denoised similarity operators & exact singles-SVD basis
        norms = np.maximum(np.linalg.norm(self.s_eb, axis=1, keepdims=True), 1e-12)
        sn = self.s_eb / norms
        self.C = sn @ sn.T
        self.gram = self.s_eb @ self.s_eb.T
        self.e_scale = float(np.mean(np.diag(self.gram)))
        dist2 = np.maximum(np.diag(self.gram)[:, None] + np.diag(self.gram)[None, :] - 2.0 * self.gram, 0.0)
        pos = dist2[np.triu_indices(self.n_t, 1)]
        pos = pos[pos > 0]
        med = max(float(np.median(pos)), 1e-12) if pos.size else 1e-12
        self.G_rbf1 = np.exp(-dist2 / med)
        self.G_rbf05 = np.exp(-dist2 / (0.5 * med))
        self.I = np.eye(self.n_t, dtype=np.float64)
        _, self.Vt_s = _fast_svd(self.s_eb, min(self.subspace_rank, self.n_t))

        # Fitted state
        self.da = np.zeros(self.n_t, dtype=np.float32)
        self.sa = np.zeros(self.n_t, dtype=np.float32)
        self.train_pairs = None
        self.coef_s = None
        self.em_idx = None
        self.U_e = None
        self.Vt_e = None

    @classmethod
    def from_checkpoint(cls, path: str | Path, ctx: dict, *, manifest_path: str | Path | None = None):
        """Load a Norman release checkpoint using its manifest and ordered assay context."""
        path = Path(path)
        manifest_path = Path(manifest_path) if manifest_path is not None else path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        metadata = {
            "model_name": "Opal v2", "track": "norman-expression",
            "context": "K562/CRISPRa/Norman2019", "scale": "log2",
            "license": "GPL-3.0-only", "upstream_data_redistributed": False,
            "hyperparameters": {**_HYPERPARAMETERS, "dtype": "float16"},
        }
        if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in metadata.items()):
            raise ValueError("Invalid Norman checkpoint manifest metadata")
        checkpoints = manifest.get("checkpoints")
        entry = checkpoints.get(path.name) if isinstance(checkpoints, dict) else None
        if not isinstance(entry, dict):
            raise ValueError(f"Checkpoint {path.name} is missing from the Norman manifest")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry.get("sha256") or len(payload) != entry.get("file_bytes"):
            raise ValueError(f"Norman checkpoint hash or file size mismatch for {path.name}")

        for field in ("genes", "targets"):
            if field not in ctx:
                raise ValueError(f"Missing Norman checkpoint context input: {field}")
            labels = tuple(ctx[field])
            if (len(labels) != manifest.get(f"n_{field}")
                    or any(not isinstance(label, str) or not label or "\n" in label for label in labels)
                    or hashlib.sha256("\n".join(labels).encode()).hexdigest()
                    != manifest.get(f"{field[:-1]}_order_sha256")):
                raise ValueError(f"Norman checkpoint {field} order does not match the manifest")
        model = cls(ctx)
        if (model.n_t, model.n_genes) != (manifest["n_targets"], manifest["n_genes"]):
            raise ValueError("Norman checkpoint context dimensions do not match the manifest")
        if len(model.Vt_s) != len(_FROZEN_SVD_SIGNS):
            raise ValueError("Norman checkpoint requires a full-rank singles SVD")

        n_pairs = entry.get("n_train_pairs")
        if type(n_pairs) is not int or n_pairs <= model.emergent_rank:
            raise ValueError("Invalid Norman checkpoint pair count in the manifest")
        fields = {
            "da": ((model.n_t,), np.float32),
            "sa": ((model.n_t,), np.float32),
            "train_pairs": ((n_pairs, 2), np.int16),
            "coef_s": ((n_pairs, len(model.Vt_s)), np.float16),
            "em_idx": ((model.emergent_m,), np.int16),
            "U_e": ((n_pairs, model.emergent_rank), np.float16),
            "Vt_e": ((model.emergent_rank, model.emergent_m), np.float16),
        }
        with np.load(io.BytesIO(payload), allow_pickle=False) as stored:
            if set(stored.files) != fields.keys():
                raise ValueError("Unexpected arrays in Norman checkpoint")
            state = {key: stored[key] for key in fields}
        for key, (shape, dtype) in fields.items():
            value = state[key]
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} array in Norman checkpoint")
        if (sum(value.size for key, value in state.items() if key != "train_pairs") != entry.get("n_params")
                or np.any((state["em_idx"] < 0) | (state["em_idx"] >= model.n_genes))
                or len(np.unique(state["em_idx"])) != model.emergent_m):
            raise ValueError("Invalid parameter count or emergent gene indices in Norman checkpoint")
        state["train_pairs"] = model._canonical_pairs(state["train_pairs"]).astype(np.int16)
        model._orient_checkpoint_basis()
        vars(model).update(state)
        return model

    def _orient_checkpoint_basis(self):
        rows = np.arange(len(self.Vt_s))
        largest_loading = self.Vt_s[rows, np.argmax(np.abs(self.Vt_s), axis=1)]
        frozen_signs = np.array([1 if sign == "+" else -1 for sign in _FROZEN_SVD_SIGNS])
        # Reorient coefficients with their basis when exporting from a local fit.
        flips = np.sign(largest_loading) * frozen_signs
        self.Vt_s *= flips[:, None]
        if self.coef_s is not None:
            self.coef_s *= flips.astype(np.float16)

    def _canonical_pairs(self, pairs: np.ndarray) -> np.ndarray:
        pairs = np.asarray(pairs)
        if pairs.shape == (0,):
            return np.empty((0, 2), dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
            raise ValueError("pairs must be an n-by-2 array of integer target indices")
        if np.any((pairs < 0) | (pairs >= self.n_t)):
            raise ValueError("pair target index is out of range")
        return np.sort(pairs, axis=1).astype(np.int64, copy=False)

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
        I, C = self.I, self.C
        Iac, Iad, Ibc, Ibd = I[np.ix_(a, c)], I[np.ix_(a, d)], I[np.ix_(b, c)], I[np.ix_(b, d)]
        Cac, Cad, Cbc, Cbd = C[np.ix_(a, c)], C[np.ix_(a, d)], C[np.ix_(b, c)], C[np.ix_(b, d)]
        G1, G05 = self.G_rbf1, self.G_rbf05
        K = np.full((len(L), len(R)), self.w_mu, dtype=np.float64)
        K += self.w_id * 0.25 * (Iac + Iad + Ibc + Ibd)
        K += self.w_cos * 0.25 * (Cac + Cad + Cbc + Cbd)
        K += self.w_prd * 0.50 * (Cac * Cbd + Cad * Cbc)
        K += self.w_ic * 0.50 * (Iac * Cbd + Iad * Cbc + Ibc * Cad + Ibd * Cac)
        K += self.w_rbf * 0.50 * (G1[np.ix_(a, c)] * G1[np.ix_(b, d)] + G1[np.ix_(a, d)] * G1[np.ix_(b, c)])
        K += self.w_rbf05 * 0.50 * (G05[np.ix_(a, c)] * G05[np.ix_(b, d)] + G05[np.ix_(a, d)] * G05[np.ix_(b, c)])
        return K

    def fit(self, pairs: np.ndarray, y: np.ndarray):
        """Replace the support set with measured pair expression profiles."""
        pairs = self._canonical_pairs(pairs)
        y = np.asarray(y, dtype=np.float64)
        if not len(pairs) and y.shape == (0,):
            y = y.reshape(0, self.n_genes)
        if y.shape != (len(pairs), self.n_genes) or not np.isfinite(y).all():
            raise ValueError("support outcomes must be a finite pair-by-gene matrix")
        return self._fit(pairs, y)

    fit_support = fit

    def _fit(self, pairs: np.ndarray, y: np.ndarray):
        self.da = np.zeros(self.n_t, dtype=np.float32)
        self.sa = np.zeros(self.n_t, dtype=np.float32)
        self.train_pairs = None
        self.coef_s = None
        self.em_idx = None
        self.U_e = None
        self.Vt_e = None

        n = len(pairs)
        if n == 0:
            return self

        # Stage 2: Fit 210-param Epistatic Dominance & Partner-Suppression Law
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
        ridge = self.lam_epi * self.e_scale if self.e_scale > 0 else 1e-12
        theta = solve(G + np.diag(np.full(2 * T, ridge)), rhs, assume_a="pos")
        self.da = theta[:T].astype(np.float32)
        self.sa = theta[T:].astype(np.float32)

        # Stage 3: Multi-scale symmetric kernel in Singles-SVD subspace + Sparse Emergent Head
        res = y - self._pred_epi(pairs)
        K = self._K(pairs, pairs)
        self.train_pairs = pairs.astype(np.int16)
        eff_alpha = self.alpha_base + self.alpha_k / np.sqrt(max(n, 1))
        A = K + eff_alpha * np.eye(n)

        res_s = res @ self.Vt_s.T
        self.coef_s = solve(A, res_s, assume_a="pos").astype(np.float16)

        if n >= 2:
            res_orth = res - res_s @ self.Vt_s
            orth_energy = np.sum(res_orth * res_orth, axis=0)
            # Stable, so genes whose residual energy ties at the cut are selected by
            # ascending index rather than by their position in the gene axis.
            self.em_idx = np.argsort(-orth_energy, kind="stable")[: self.emergent_m].astype(np.int16)
            coef_e = solve(A, res_orth[:, self.em_idx], assume_a="pos")
            r_e = min(self.emergent_rank, n)
            if r_e < n:
                Ue, Vte = _fast_svd(coef_e, r_e)
                self.U_e = Ue.astype(np.float16)
                self.Vt_e = Vte.astype(np.float16)
            else:
                self.U_e = coef_e.astype(np.float16)
                self.Vt_e = None
        return self

    def predict(self, pairs: np.ndarray) -> np.ndarray:
        """Predict gene-wise log2 fold changes for unordered target pairs."""
        return self._predict(self._canonical_pairs(pairs))

    def _predict(self, pairs: np.ndarray) -> np.ndarray:
        out = self._pred_epi(pairs)
        if self.train_pairs is None:
            return out
        K = self._K(pairs, self.train_pairs.astype(np.int64))
        out = out + (K @ self.coef_s.astype(np.float64)) @ self.Vt_s
        if self.U_e is not None:
            if self.Vt_e is not None:
                out[:, self.em_idx] += (K @ self.U_e.astype(np.float64)) @ self.Vt_e.astype(np.float64)
            else:
                out[:, self.em_idx] += K @ self.U_e.astype(np.float64)
        return out

    def state_dict(self) -> dict:
        d = {"da": self.da, "sa": self.sa}
        if self.train_pairs is not None:
            d["train_pairs"] = self.train_pairs
            d["coef_s"] = self.coef_s
        if self.em_idx is not None:
            d["em_idx"] = self.em_idx
            d["U_e"] = self.U_e
            if self.Vt_e is not None:
                d["Vt_e"] = self.Vt_e
        return d

    def footprint(self) -> dict:
        st = self.state_dict()
        n_params = sum(int(v.size) for k, v in st.items() if k != "train_pairs")
        buf = io.BytesIO()
        np.savez(buf, **st)
        raw = buf.getvalue()
        gz = gzip.compress(raw, compresslevel=6, mtime=0)
        return {"n_params": n_params, "raw_bytes": len(raw), "gzip_bytes": len(gz)}


def make_opal_norman_expression(ctx: dict) -> OpalNormanExpression:
    return OpalNormanExpression(ctx)
