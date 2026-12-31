"""Core data loader, RDKit chemical featurizer, Hill dose-response estimator, and evaluation harness for Opal v2 EmeraldBay."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


def build_drug_features(drug_meta: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute RDKit ECFP4 (256-bit) + 8 standardized physchem descriptors + biologic flag + target/MOA multi-hot."""
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    all_targets = sorted({t.strip() for s in drug_meta["targets"].dropna() for t in str(s).split(",") if t.strip() and t.strip().lower() != "none"})
    all_moa_fine = sorted(drug_meta["moa-fine"].dropna().unique().tolist())
    all_moa_broad = sorted(drug_meta["moa-broad"].dropna().unique().tolist())
    t_idx = {t: i for i, t in enumerate(all_targets)}
    mf_idx = {m: i for i, m in enumerate(all_moa_fine)}
    mb_idx = {m: i for i, m in enumerate(all_moa_broad)}

    raw_desc = []
    fps = []
    bio_flags = []
    meta_vecs = []
    names = []

    for _, r in drug_meta.iterrows():
        name = str(r["drug"])
        names.append(name)
        sm = r.get("canonical-smiles")
        mol = Chem.MolFromSmiles(str(sm)) if pd.notna(sm) and str(sm).strip() else None
        if mol is not None:
            fp = mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
            desc = np.array([
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.FractionCSP3(mol),
                Descriptors.RingCount(mol),
            ], dtype=np.float32)
            bio = 0.0
        else:
            fp = np.zeros(256, dtype=np.float32)
            desc = np.full(8, np.nan, dtype=np.float32)
            bio = 1.0
        fps.append(fp)
        raw_desc.append(desc)
        bio_flags.append(bio)

        t_vec = np.zeros(len(all_targets), dtype=np.float32)
        if pd.notna(r.get("targets")):
            for t in str(r["targets"]).split(","):
                t = t.strip()
                if t in t_idx:
                    t_vec[t_idx[t]] = 1.0
        mf_vec = np.zeros(len(all_moa_fine), dtype=np.float32)
        if pd.notna(r.get("moa-fine")) and str(r["moa-fine"]) in mf_idx:
            mf_vec[mf_idx[str(r["moa-fine"])]] = 1.0
        mb_vec = np.zeros(len(all_moa_broad), dtype=np.float32)
        if pd.notna(r.get("moa-broad")) and str(r["moa-broad"]) in mb_idx:
            mb_vec[mb_idx[str(r["moa-broad"])]] = 1.0
        meta_vecs.append(np.concatenate([t_vec, mf_vec, mb_vec]))

    desc_mat = np.vstack(raw_desc)
    mu = np.nanmean(desc_mat, axis=0)
    sd = np.nanstd(desc_mat, axis=0) + 1e-6
    desc_std = np.where(np.isnan(desc_mat), 0.0, (desc_mat - mu) / sd).astype(np.float32)

    out = {}
    for i, name in enumerate(names):
        out[name] = np.concatenate([fps[i], desc_std[i], [bio_flags[i]], meta_vecs[i]]).astype(np.float32)
    return out


class EmeraldBayDataset:
    def __init__(
        self, *, data_npz: Path, group_counts: Path, splits_path: Path,
        drug_metadata: Path, cell_line_metadata: Path, use_2048: bool = False,
    ):
        import pandas as pd

        self.data_npz = data_npz
        self.splits_path = splits_path
        self.df = pd.read_parquet(group_counts)
        self.splits = json.loads(splits_path.read_text(encoding="utf-8"))
        self.drug_meta = pd.read_parquet(drug_metadata)
        self.cl_meta = pd.read_parquet(cell_line_metadata)[["Cell_ID_Cellosaur", "cell_name", "Organ"]].drop_duplicates("Cell_ID_Cellosaur").set_index("Cell_ID_Cellosaur")
        self.drug_feats = build_drug_features(self.drug_meta)
        self.drug_feat_dim = len(next(iter(self.drug_feats.values())))

        with np.load(data_npz, allow_pickle=False) as npz:
            mask = np.ones(2048, dtype=bool) if use_2048 else npz["top1024_mask"]
            self.means = npz["means"][:, mask].astype(np.float64)
            self.genes_ensembl = npz["genes_ensembl"][mask]
            self.genes_symbol = npz["genes_symbol"][mask]
        self.n_genes = self.means.shape[1]
        self.min_cells = int(self.splits["min_cells"])

        self.dev_contexts = self.splits["dev_contexts"]
        self.sealed_contexts = self.splits["sealed_contexts"]
        self.dev_folds = self.splits["dev_cv_folds"]
        self.all_contexts = sorted(self.dev_contexts + self.sealed_contexts)

        # Controls per cell line
        dmso_rows = self.df[self.df["is_dmso_tf"] & (self.df["n_cells"] >= self.min_cells)]
        self.controls = {r.cell_line: self.means[r.gid] for r in dmso_rows.itertuples(index=False)}

        # Singles per cell line: singles[cl][(drug, dose)] = delta_y (shape G)
        self.singles = {cl: {} for cl in self.all_contexts}
        self.singles_by_drug = {cl: {} for cl in self.all_contexts}
        for r in self.df.itertuples(index=False):
            if r.arity == 1 and not r.is_dmso_tf and not r.is_dmso_t0 and r.n_cells >= self.min_cells and r.cell_line in self.controls:
                c = json.loads(r.condition_json)[0]
                d, dose = str(c[0]), float(c[1])
                eff = self.means[r.gid] - self.controls[r.cell_line]
                self.singles[r.cell_line][(d, dose)] = eff
                self.singles_by_drug[r.cell_line].setdefault(d, []).append((dose, eff))
        for cl in self.singles_by_drug:
            for d in self.singles_by_drug[cl]:
                self.singles_by_drug[cl][d].sort(key=lambda x: x[0])

        # Build matched-pair records (Track A/B/C) and unmatched-dose records (Track D)
        self.matched = []
        self.unmatched_dose = []
        for r in self.df.itertuples(index=False):
            if r.arity == 2 and r.n_cells >= self.min_cells and r.cell_line in self.controls:
                c = json.loads(r.condition_json)
                a = (str(c[0][0]), float(c[0][1]))
                b = (str(c[1][0]), float(c[1][1]))
                y = self.means[r.gid] - self.controls[r.cell_line]
                s_map = self.singles[r.cell_line]
                sd_map = self.singles_by_drug[r.cell_line]
                rec = {
                    "context": r.cell_line,
                    "drug_a": a[0], "dose_a": a[1],
                    "drug_b": b[0], "dose_b": b[1],
                    "family": tuple(sorted((a[0], b[0]))),
                    "pair_id": (a, b),
                    "y": y,
                    "n_cells": int(r.n_cells),
                    "is_dev": r.cell_line in self.dev_folds,
                    "fold": self.dev_folds.get(r.cell_line, -1),
                }
                if a in s_map and b in s_map:
                    rec["y_a"] = s_map[a]
                    rec["y_b"] = s_map[b]
                    self.matched.append(rec)
                elif a[0] in sd_map and b[0] in sd_map:
                    self.unmatched_dose.append(rec)

    def estimate_single(self, cl: str, drug: str, dose: float, mode: str = "hill", hill_n: float = 1.0, ec50_scale: float = 1.0) -> np.ndarray:
        """Estimate single-drug effect at arbitrary dose from measured singles of (cl, drug)."""
        if (drug, dose) in self.singles[cl]:
            return self.singles[cl][(drug, dose)]
        obs = self.singles_by_drug[cl][drug]  # sorted list of (d_k, eff_k)
        doses = np.array([x[0] for x in obs], dtype=np.float64)
        effs = np.stack([x[1] for x in obs], axis=0)  # (K, G)
        log_d = np.log10(doses)
        log_x = np.log10(dose)

        if mode == "nearest" or len(obs) == 1:
            j = int(np.argmin(np.abs(log_d - log_x)))
            return effs[j]

        if mode == "log_linear":
            if log_x <= log_d[0]:
                # Clamp or gentle decay
                return effs[0]
            if log_x >= log_d[-1]:
                return effs[-1]
            j = int(np.searchsorted(log_d, log_x)) - 1
            w = (log_x - log_d[j]) / (log_d[j + 1] - log_d[j])
            return (1.0 - w) * effs[j] + w * effs[j + 1]

        if mode == "hill":
            # Fit per-drug/context scalar potency via Hill curve over observed doses' L2 norms
            # h(x; ec50, n) = x^n / (x^n + ec50^n)
            norms = np.linalg.norm(effs, axis=1)
            # Estimate ec50 from dose where norm reaches half of max (with smooth prior at geometric mean dose)
            gmean_d = float(np.exp(np.mean(np.log(doses)))) * ec50_scale
            if len(obs) >= 2 and norms[-1] > 1e-6:
                # Grid search log10(ec50) in [min-2, max+2] to fit norms ~ E_max * h(d)
                grid = np.logspace(log_d[0] - 1.5, log_d[-1] + 1.5, 41)
                best_loss = 1e30
                best_ec50 = gmean_d
                for ec in grid:
                    h = (doses ** hill_n) / (doses ** hill_n + ec ** hill_n)
                    emax = float(np.dot(h, norms) / (np.dot(h, h) + 1e-8))
                    # mild L2 prior toward geometric mean dose
                    reg = 0.02 * (np.log10(ec) - np.log10(gmean_d)) ** 2 * float(np.mean(norms ** 2))
                    loss = float(np.mean((norms - emax * h) ** 2)) + reg
                    if loss < best_loss:
                        best_loss = loss
                        best_ec50 = ec
                ec50 = best_ec50
            else:
                ec50 = gmean_d

            h_obs = (doses ** hill_n) / (doses ** hill_n + ec50 ** hill_n)
            h_x = (dose ** hill_n) / (dose ** hill_n + ec50 ** hill_n)

            if log_x < log_d[0]:
                # Smooth Hill extrapolation below lowest measured dose toward 0
                ratio = np.clip(h_x / (h_obs[0] + 1e-8), 0.0, 1.0)
                return ratio * effs[0]
            if log_x > log_d[-1]:
                ratio = np.clip(h_x / (h_obs[-1] + 1e-8), 1.0, 2.0)
                return ratio * effs[-1]
            # Inside measured range: interpolate in Hill-activity space h(x)
            j = int(np.searchsorted(log_d, log_x)) - 1
            denom = h_obs[j + 1] - h_obs[j]
            if denom > 1e-8:
                w = np.clip((h_x - h_obs[j]) / denom, 0.0, 1.0)
            else:
                w = (log_x - log_d[j]) / (log_d[j + 1] - log_d[j])
            return (1.0 - w) * effs[j] + w * effs[j + 1]

        raise ValueError(f"Unknown mode: {mode}")


def score_predictions(records: list[dict], preds: np.ndarray, add_preds: np.ndarray | None = None, n_boot: int = 1000, seed: int = 42) -> dict:
    """Compute pre-registered metrics: all_gene_mse, top50_de_mse, pearson_delta, ratio vs ADD + context block-bootstrap CI."""
    Y = np.stack([r["y"] for r in records], axis=0)
    P = np.asarray(preds, dtype=np.float64)
    assert P.shape == Y.shape and np.all(np.isfinite(P)), f"Invalid preds shape/finite: {P.shape}"

    row_mse = np.mean((P - Y) ** 2, axis=1)
    # Top-50 DE genes per condition (ranked by |y_true|)
    top50_idx = np.argpartition(-np.abs(Y), 50, axis=1)[:, :50]
    row_idx = np.arange(len(Y))[:, None]
    row_top50_mse = np.mean((P[row_idx, top50_idx] - Y[row_idx, top50_idx]) ** 2, axis=1)

    # Pearson delta per condition
    yc = Y - Y.mean(axis=1, keepdims=True)
    pc = P - P.mean(axis=1, keepdims=True)
    num = np.sum(yc * pc, axis=1)
    den = np.sqrt(np.sum(yc ** 2, axis=1) * np.sum(pc ** 2, axis=1)) + 1e-12
    row_r = num / den

    out = {
        "n_rows": int(len(records)),
        "n_contexts": int(len(set(r["context"] for r in records))),
        "all_gene_mse": float(np.mean(row_mse)),
        "top50_de_mse": float(np.mean(row_top50_mse)),
        "pearson_delta": float(np.mean(row_r)),
    }

    if add_preds is not None:
        A = np.asarray(add_preds, dtype=np.float64)
        add_mse = np.mean((A - Y) ** 2, axis=1)
        add_top50 = np.mean((A[row_idx, top50_idx] - Y[row_idx, top50_idx]) ** 2, axis=1)
        out["mse_ratio_vs_ADD"] = float(np.mean(row_mse) / np.mean(add_mse))
        out["top50_ratio_vs_ADD"] = float(np.mean(row_top50_mse) / np.mean(add_top50))
        out["row_win_rate_vs_ADD"] = float(np.mean(row_mse < add_mse))

        # Group by context for context win rate and context block-bootstrap CI
        ctxs = sorted(set(r["context"] for r in records))
        ctx_p = np.array([np.mean([row_mse[i] for i, r in enumerate(records) if r["context"] == c]) for c in ctxs])
        ctx_a = np.array([np.mean([add_mse[i] for i, r in enumerate(records) if r["context"] == c]) for c in ctxs])
        ctx_n = np.array([sum(1 for r in records if r["context"] == c) for c in ctxs], dtype=np.float64)
        out["ctx_win_rate_vs_ADD"] = float(np.mean(ctx_p < ctx_a))

        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot, dtype=np.float64)
        m = len(ctxs)
        for b in range(n_boot):
            idx = rng.integers(0, m, size=m)
            boots[b] = np.sum(ctx_p[idx] * ctx_n[idx]) / np.sum(ctx_a[idx] * ctx_n[idx])
        out["ratio_ci95"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    return out
