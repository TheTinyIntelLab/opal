#!/usr/bin/env python3
# Copyright (c) 2026 The Tiny Intelligence Lab
# SPDX-License-Identifier: GPL-3.0-only
"""Build optional external features for the Opal v2 default weights.

Opal v2 uses 84 features: 17 built-in features computed automatically by opal.fewshot
(target-screen lo/hi, bundled STRING/Ensembl priors, and DepMap 24Q4 built-in stats)
plus 67 optional external features emitted by this script as a compressed CSV (.csv.gz)
keyed by canonical pair key ("GENE_A|GENE_B", alphabetical, normalized).

Inputs are optional. Missing inputs leave their columns at 0.0. The research handoff
implements 62 columns. The yeast interaction and four UniProt annotation columns
are emitted as 0.0. SciPy is required when building the sparse graph features.

Expected open-licence inputs in --raw-dir:
  - depmap_24q4_features.npz                 (DepMap 24Q4 Public, CC BY 4.0, figshare+ 27993248)
  - OmicsExpressionProteinCodingGenesTPMLogp1.csv (DepMap 24Q4 Public, CC BY 4.0)
  - CRISPRGeneEffect.csv                     (DepMap 24Q4 Public, CC BY 4.0)
  - 9606.protein.info.v12.0.txt.gz           (STRING v12.0, CC BY 4.0)
  - 9606.protein.links.detailed.v12.0.txt.gz (STRING v12.0, CC BY 4.0)
  - BIOGRID-ORGANISM-Homo_sapiens-5.0.264.tab3.txt (BioGRID v5.0.264, MIT)
  - corum_human.txt                          (CORUM human complexes, CC BY 4.0)
  - NCBI2Reactome_All_Levels.txt             (Reactome, CC0)
  - goa_human.gaf.gz                         (GOA Human, CC BY 4.0)
  - hs_paralogs.tsv.gz                       (Ensembl Compara human paralogs, open / no restrictions)
  - gnomad.v4.1.constraint_metrics.tsv       (gnomAD v4.1, CC0)
  - h.all.v2026.1.Hs.symbols.gmt             (MSigDB v2026.1.Hs Hallmark, CC BY 4.0)
  - c2.cp.wikipathways.v2026.1.Hs.symbols.gmt (MSigDB v2026.1.Hs WikiPathways, CC BY 4.0 / CC0)
  - c3.tft.v2026.1.Hs.symbols.gmt            (MSigDB v2026.1.Hs TF targets, CC BY 4.0)
  - c1.all.v2026.1.Hs.symbols.gmt            (MSigDB v2026.1.Hs Positional bands, CC BY 4.0)
  - Homo_sapiens.gene_info.gz                (NCBI Gene, public domain; for Entrez/Ensembl ID mapping)

Expected open-licence embedding checkpoints in --emb-dir (optional):
  - geneformer/V2-104M.safetensors + gene_name_id_dict_gc104M.pkl + token_dictionary_gc104M.pkl (Apache-2.0)
  - scgpt/tdc.safetensors + vocab.json       (MIT)
  - genept/GPT_3_5_gene_embeddings.pickle    (GenePT v0, Zenodo 10030426, CC BY 4.0)
    or genept/GenePT_gene_embedding_ada_text.pickle (GenePT v2, Zenodo 10833191, CC BY 4.0);
    the v0 file name is preferred when both are present

Usage:
  python tools/build_c8_features.py --pairs PAIRS.csv --raw-dir RAW_DIR [--emb-dir EMB_DIR] --out priors_67.csv.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import re
import struct
import time
from collections import defaultdict

import numpy as np
import pandas as pd

EXTERNAL_67 = [
    "str_comb", "str_exp", "str_db", "react_jacc", "react_inv_sz", "corum_any",
    "para_inv_fam", "para_closest", "para_min_id", "str_aa", "str_2hop_jacc",
    "go_bp_ic", "go_cc_ic", "go_mf_ic", "str_deg_lo", "str_deg_hi",
    "path_emb_cos", "str_emb_cos",
    "bg_phys_cnt", "bg_phys_ltp", "bg_phys_aa", "bg_phys_deg_lo", "yeast_neg_gi",
    "gn_loeuf_lo", "gn_loeuf_hi", "gn_pli_sum", "gn_mis_lo", "gn_mis_hi",
    "ipr_jacc", "ipr_ic", "pfam_ic", "subcell_jacc",
    "sh_ppi_n_ess05", "sh_ppi_sum_neg", "sh_ppi_n_ess08", "sh_ppi_ess_jacc",
    "sh_ppi_min_dep", "sh_ppi_mean_dep", "un_ppi_mean_dep",
    "diff_p2_cos", "diff_p2", "diff_ppr_cos", "diff_ppr", "comb_spec_cos",
    "dm_abs_pcor", "dm_pcor_05", "dm_pcor_20", "dm_w40", "dm_w15", "dm_clr_w15", "dm_clr_pos",
    "genept_wcos", "genept_cos", "gf_cos", "scgpt_cos",
    "wikipw_ic", "wikipw_jacc", "tft_ic", "hallmark_ic", "same_band", "same_arm",
    "expr_coexp", "expr_dep_buf_max", "expr_dep_buf_mean", "expr_lo", "expr_hi", "expr_abs_diff",
]


def _norm(sym: str) -> str:
    return str(sym).strip().upper()


def _canon_key(a: str, b: str) -> str:
    return f"{a}|{b}" if a < b else f"{b}|{a}"


def _read_safetensor_matrix(path: str, key: str) -> np.ndarray:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        info = hdr[key]
        dt = {"F32": np.float32, "F16": np.float16, "F64": np.float64}[info["dtype"]]
        s, e = info["data_offsets"]
        f.seek(8 + hlen + s)
        return np.frombuffer(f.read(e - s), dtype=dt).reshape(info["shape"]).astype(np.float32)


def _emb_pair_feats(E: np.ndarray, valid: np.ndarray, ia: np.ndarray, ib: np.ndarray, n_pc_rm: int = 5):
    both = valid[ia] & valid[ib]
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    cos_raw = _chunked(lambda rows: np.sum(En[ia[rows]] * En[ib[rows]], axis=1), len(ia))
    f_cos = np.where(both, cos_raw, 0.0).astype(np.float32)

    Ev = E[valid]
    if Ev.shape[0] > n_pc_rm + 2:
        mu = Ev.mean(axis=0, keepdims=True)
        Ec = Ev - mu
        _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
        V = Vt[:n_pc_rm]
        Ew = E - mu
        Ew = Ew - (Ew @ V.T) @ V
        Ewn = Ew / np.maximum(np.linalg.norm(Ew, axis=1, keepdims=True), 1e-8)
        cos_w = _chunked(lambda rows: np.sum(Ewn[ia[rows]] * Ewn[ib[rows]], axis=1), len(ia))
        f_wcos = np.where(both, cos_w, 0.0).astype(np.float32)
    else:
        f_wcos = f_cos.copy()
    return f_cos, f_wcos


def _load_gmt(path: str) -> dict[str, set[str]]:
    sets = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                sets[p[0]] = {_norm(g) for g in p[2:] if g.strip()}
    return sets


def _gmt_pair_feats(path: str, a_arr: list[str], b_arr: list[str]):
    sets = _load_gmt(path)
    g2s: dict[str, set[str]] = defaultdict(set)
    sizes = {}
    for name, gs in sets.items():
        if 2 <= len(gs) <= 2000:
            sizes[name] = len(gs)
            for g in gs:
                g2s[g].add(name)
    ic_map = {name: 1.0 / math.log2(sz + 1.0) for name, sz in sizes.items()}
    n = len(a_arr)
    jacc = np.zeros(n, dtype=np.float32)
    ic = np.zeros(n, dtype=np.float32)
    for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
        sa, sb = g2s.get(ga), g2s.get(gb)
        if sa and sb:
            sh = sa & sb
            if sh:
                jacc[i] = len(sh) / len(sa | sb)
                ic[i] = max(ic_map[s] for s in sh)
    return jacc, ic


def _load_gene_info(raw_dir: str):
    entrez_to_sym, ensg_to_sym = {}, {}
    gi_path = os.path.join(raw_dir, "Homo_sapiens.gene_info.gz")
    if not os.path.exists(gi_path):
        return entrez_to_sym, ensg_to_sym
    with gzip.open(gi_path, "rt", errors="replace") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            sym = _norm(p[2])
            entrez_to_sym[p[1]] = sym
            for dbx in p[5].split("|"):
                if dbx.startswith("Ensembl:ENSG"):
                    ensg_to_sym[dbx[8:]] = sym
    return entrez_to_sym, ensg_to_sym


GENEPT_FILES = ("GPT_3_5_gene_embeddings.pickle", "GenePT_gene_embedding_ada_text.pickle")


def find_genept(emb_dir):
    """Path of the GenePT embedding file in emb_dir/genept, or None. Accepts the v0 and v2 file names, v0 first."""
    for name in GENEPT_FILES:
        path = os.path.join(emb_dir, "genept", name)
        if os.path.isfile(path):
            return path
    return None


def _chunked(fn, n, chunk=10000):
    """Apply fn(slice) over consecutive slices of range(n) and concatenate the results."""
    parts = [fn(slice(i, min(i + chunk, n))) for i in range(0, n, chunk)]
    return np.concatenate(parts, axis=0) if parts else np.zeros(0)


def _profile_pair_dot(left, right, ia, ib):
    """Take column-wise dot products without gathering every pair's profiles at once."""
    return _chunked(lambda rows: np.einsum("ij,ij->j", left[:, ia[rows]], right[:, ib[rows]]), len(ia))


def build_all_67(pairs_df: pd.DataFrame, raw_dir: str, emb_dir: str | None = None) -> pd.DataFrame:
    """Return all 67 optional columns, indexed by normalized, deduplicated pair key."""
    t0 = time.time()
    a_raw = [_norm(x) for x in pairs_df["a"].values]
    b_raw = [_norm(x) for x in pairs_df["b"].values]
    keys = [_canon_key(a, b) for a, b in zip(a_raw, b_raw)]
    uniq_keys = sorted(set(keys))
    n_p = len(uniq_keys)
    a_arr = [k.split("|")[0] for k in uniq_keys]
    b_arr = [k.split("|")[1] for k in uniq_keys]
    hold_genes = set(a_arr) | set(b_arr)
    univ_genes = sorted(hold_genes)
    u2i = {g: i for i, g in enumerate(univ_genes)}
    n_u = len(univ_genes)
    ia = np.array([u2i[g] for g in a_arr], dtype=np.int32)
    ib = np.array([u2i[g] for g in b_arr], dtype=np.int32)

    out = {c: np.zeros(n_p, dtype=np.float32) for c in EXTERNAL_67}
    entrez_to_sym, ensg_to_sym = _load_gene_info(raw_dir)
    built_groups = []

    # 1. Ensembl Compara paralogs
    para_path = os.path.join(raw_dir, "hs_paralogs.tsv.gz")
    if os.path.exists(para_path) and ensg_to_sym:
        para_nb: dict[str, dict[str, float]] = defaultdict(dict)
        para_rich = {}
        key_set = set(uniq_keys)
        with gzip.open(para_path, "rt", errors="replace") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            ci = {c: i for i, c in enumerate(hdr)}
            for line in f:
                p = line.rstrip("\n").split("\t")
                ga = ensg_to_sym.get(p[ci["gene_stable_id"]])
                gb = ensg_to_sym.get(p[ci["homology_gene_stable_id"]])
                if not ga or not gb or ga == gb:
                    continue
                try:
                    mid_id = min(float(p[ci["identity"]]), float(p[ci["homology_identity"]]))
                except ValueError:
                    continue
                if mid_id > para_nb[ga].get(gb, -1.0):
                    para_nb[ga][gb] = mid_id
                if mid_id > para_nb[gb].get(ga, -1.0):
                    para_nb[gb][ga] = mid_id
                k = _canon_key(ga, gb)
                if k in key_set and mid_id / 100.0 > para_rich.get(k, -1.0):
                    para_rich[k] = mid_id / 100.0
        fam_sz = {g: len(nb) + 1 for g, nb in para_nb.items()}
        para_top = {g: max(nb.items(), key=lambda kv: kv[1])[0] for g, nb in para_nb.items() if nb}
        for i, (ga, gb, k) in enumerate(zip(a_arr, b_arr, uniq_keys)):
            if gb in para_nb.get(ga, {}):
                out["para_inv_fam"][i] = 1.0 / max(fam_sz.get(ga, 2), fam_sz.get(gb, 2))
                if para_top.get(ga) == gb and para_top.get(gb) == ga:
                    out["para_closest"][i] = 1.0
            if k in para_rich:
                out["para_min_id"][i] = para_rich[k]
        built_groups.append("Ensembl_Compara(3)")

    # 2. CORUM
    corum_path = os.path.join(raw_dir, "corum_human.txt")
    corum_edges = set()
    if os.path.exists(corum_path):
        g2c: dict[str, set[str]] = defaultdict(set)
        with open(corum_path, "r", errors="replace") as f:
            hdr = f.readline().strip().split("\t")
            ic, ig = hdr.index("complex_id"), hdr.index("subunits_gene_name")
            for line in f:
                p = line.strip().split("\t")
                if len(p) <= ig:
                    continue
                gs = sorted({_norm(g) for g in p[ig].split(";") if g.strip() and g.strip() != "None"})
                if len(gs) >= 2:
                    for g in gs:
                        if g in hold_genes:
                            g2c[g].add(p[ic])
                    if len(gs) <= 40:
                        for x in range(len(gs)):
                            for y in range(x + 1, len(gs)):
                                if gs[x] in u2i and gs[y] in u2i:
                                    corum_edges.add((u2i[gs[x]], u2i[gs[y]]))
        for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
            if g2c.get(ga) and g2c.get(gb) and (g2c[ga] & g2c[gb]):
                out["corum_any"][i] = 1.0
        built_groups.append("CORUM(1)")

    # 3. Reactome + GOA + path_emb_cos
    react_path = os.path.join(raw_dir, "NCBI2Reactome_All_Levels.txt")
    goa_path = os.path.join(raw_dir, "goa_human.gaf.gz")
    term_rows, term_cols, n_terms = [], [], 0
    if os.path.exists(react_path) and entrez_to_sym:
        g2r: dict[str, set[str]] = defaultdict(set)
        r_sz: dict[str, int] = defaultdict(int)
        r_univ: dict[str, set[str]] = defaultdict(set)
        with open(react_path, "r", errors="replace") as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) < 6 or p[5] != "Homo sapiens":
                    continue
                sym = entrez_to_sym.get(p[0])
                if not sym:
                    continue
                pw = p[1]
                r_sz[pw] += 1
                if sym in hold_genes:
                    g2r[sym].add(pw)
                if sym in u2i:
                    r_univ[pw].add(sym)
        spec_r = {pw for pw, sz in r_sz.items() if 2 <= sz <= 250}
        for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
            ra, rb = g2r.get(ga, set()) & spec_r, g2r.get(gb, set()) & spec_r
            if ra and rb:
                sh = ra & rb
                if sh:
                    out["react_jacc"][i] = len(sh) / len(ra | rb)
                    out["react_inv_sz"][i] = max(1.0 / math.log2(r_sz[r] + 1.0) for r in sh)
        for pw, gs in r_univ.items():
            if 2 <= len(gs) <= 250:
                for g in gs:
                    term_rows.append(u2i[g]); term_cols.append(n_terms)
                n_terms += 1
        built_groups.append("Reactome(2)")

    if os.path.exists(goa_path):
        go_terms = {"P": defaultdict(set), "F": defaultdict(set), "C": defaultdict(set)}
        with gzip.open(goa_path, "rt", errors="replace") as f:
            for line in f:
                if line.startswith("!"):
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) < 9 or p[3].startswith("NOT") or p[8] not in go_terms:
                    continue
                sym = _norm(p[2])
                go_terms[p[8]][p[4]].add(sym)
        for asp, cname in (("P", "go_bp_ic"), ("F", "go_mf_ic"), ("C", "go_cc_ic")):
            g2t: dict[str, set[str]] = defaultdict(set)
            ic_m = {}
            for tid, gs in go_terms[asp].items():
                if 2 <= len(gs) <= 500:
                    ic_m[tid] = 1.0 / math.log2(len(gs) + 1.0)
                    for g in gs:
                        if g in hold_genes:
                            g2t[g].add(tid)
                    gs_u = [g for g in gs if g in u2i]
                    if len(gs_u) >= 2:
                        for g in gs_u:
                            term_rows.append(u2i[g]); term_cols.append(n_terms)
                        n_terms += 1
            for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
                ta, tb = g2t.get(ga), g2t.get(gb)
                if ta and tb:
                    sh = ta & tb
                    if sh:
                        out[cname][i] = max(ic_m[t] for t in sh)
        built_groups.append("GOA(3)")

    if n_terms >= 66 and n_u >= 66:
        from scipy import sparse
        from scipy.sparse.linalg import svds

        M_t = sparse.csr_matrix((np.ones(len(term_rows), dtype=np.float32), (term_rows, term_cols)), shape=(n_u, n_terms))
        Up, Sp, _ = svds(M_t, k=min(64, n_u - 2, n_terms - 2))
        Ep = (Up * np.sqrt(np.maximum(Sp, 0.0))[None, :]).astype(np.float32)
        Ep /= (np.linalg.norm(Ep, axis=1, keepdims=True) + 1e-8)
        out["path_emb_cos"] = np.sum(Ep[ia] * Ep[ib], axis=1).astype(np.float32)
        built_groups.append("path_emb(1)")

    # 4. STRING v12.0 + BioGRID Physical + Combined PPI Diffusion & Essentiality
    s_info = os.path.join(raw_dir, "9606.protein.info.v12.0.txt.gz")
    s_det = os.path.join(raw_dir, "9606.protein.links.detailed.v12.0.txt.gz")
    comb_edges: dict[tuple[int, int], float] = {}
    if os.path.exists(s_info) and os.path.exists(s_det):
        from scipy import sparse
        from scipy.sparse.linalg import svds

        ensp2s = {}
        with gzip.open(s_info, "rt", errors="replace") as f:
            f.readline()
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2:
                    ensp2s[p[0]] = _norm(p[1])
        key_set = set(uniq_keys)
        str_sub = {}
        str_nbrs: dict[str, dict[str, float]] = defaultdict(dict)
        nbr_deg: dict[str, int] = defaultdict(int)
        ur, uc, uv = [], [], []
        with gzip.open(s_det, "rt", errors="replace") as f:
            header = f.readline().split()
            protein_a, protein_b, experimental, database, combined_score = (
                header.index(name) for name in ("protein1", "protein2", "experimental", "database", "combined_score")
            )
            for line in f:
                p = line.split()
                if len(p) < len(header):
                    continue
                g1, g2 = ensp2s.get(p[protein_a]), ensp2s.get(p[protein_b])
                if not g1 or not g2 or g1 == g2:
                    continue
                ci = int(p[combined_score])
                if g1 in hold_genes and g2 in hold_genes:
                    k = _canon_key(g1, g2)
                    if k in key_set:
                        comb, exp, db = ci / 1000.0, int(p[experimental]) / 1000.0, int(p[database]) / 1000.0
                        if k not in str_sub or comb > str_sub[k][0]:
                            str_sub[k] = (comb, exp, db)
                if ci >= 400:
                    w = ci / 1000.0
                    i1, i2 = u2i.get(g1), u2i.get(g2)
                    if i1 is not None:
                        if g1 in hold_genes:
                            str_nbrs[g1][g2] = max(str_nbrs[g1].get(g2, 0.0), w)
                        nbr_deg[g2] += 1
                    if i1 is not None and i2 is not None:
                        ur.append(i1); uc.append(i2); uv.append(w)
                        ek = (i1, i2) if i1 < i2 else (i2, i1)
                        comb_edges[ek] = max(comb_edges.get(ek, 0.0), w)
        A_str = sparse.csr_matrix((uv, (ur, uc)), shape=(n_u, n_u), dtype=np.float32)
        A_str = 0.5 * (A_str + A_str.T)
        deg_s = np.asarray(A_str.sum(1)).ravel()
        out["str_deg_lo"] = np.minimum(np.log1p(deg_s[ia]), np.log1p(deg_s[ib])).astype(np.float32)
        out["str_deg_hi"] = np.maximum(np.log1p(deg_s[ia]), np.log1p(deg_s[ib])).astype(np.float32)
        if n_u >= 35 and A_str.nnz > 0:
            isd = np.where(deg_s > 0, 1.0 / np.sqrt(np.maximum(deg_s, 1e-8)), 0.0)
            An = sparse.diags(isd) @ A_str @ sparse.diags(isd)
            Us, Ss, _ = svds(An, k=min(32, n_u - 2))
            Es = (Us * np.sqrt(np.maximum(Ss, 0.0))[None, :]).astype(np.float32)
            Es /= (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-8)
            out["str_emb_cos"] = np.sum(Es[ia] * Es[ib], axis=1).astype(np.float32)
        for i, (ga, gb, k) in enumerate(zip(a_arr, b_arr, uniq_keys)):
            if k in str_sub:
                out["str_comb"][i], out["str_exp"][i], out["str_db"][i] = str_sub[k]
            na, nb = str_nbrs.get(ga), str_nbrs.get(gb)
            if na and nb:
                sh = [x for x in na if x in nb]
                if sh:
                    out["str_aa"][i] = sum((na[x] * nb[x]) / math.log(nbr_deg[x] + 2.0) for x in sh)
                    out["str_2hop_jacc"][i] = len(sh) / (len(na) + len(nb) - len(sh))
        built_groups.append("STRING_v12(8)")

    bg_path = os.path.join(raw_dir, "BIOGRID-ORGANISM-Homo_sapiens-5.0.264.tab3.txt")
    if os.path.exists(bg_path):
        bg_pubs: dict[str, set[str]] = defaultdict(set)
        bg_ltp = set()
        bg_adj: dict[str, set[str]] = defaultdict(set)
        key_set = set(uniq_keys)
        with open(bg_path, "r", errors="replace") as f:
            f.readline()
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 18 or p[12] != "physical" or p[15] != "9606" or p[16] != "9606":
                    continue
                ga, gb = _norm(p[7]), _norm(p[8])
                if not ga or not gb or ga == gb:
                    continue
                bg_adj[ga].add(gb); bg_adj[gb].add(ga)
                k = _canon_key(ga, gb)
                if k in key_set:
                    bg_pubs[k].add(p[14])
                    if "Low Throughput" in p[17]:
                        bg_ltp.add(k)
                if ga in u2i and gb in u2i:
                    ek = (u2i[ga], u2i[gb]) if u2i[ga] < u2i[gb] else (u2i[gb], u2i[ga])
                    comb_edges[ek] = max(comb_edges.get(ek, 0.0), 0.7)
        for i, (ga, gb, k) in enumerate(zip(a_arr, b_arr, uniq_keys)):
            if k in bg_pubs:
                out["bg_phys_cnt"][i] = math.log1p(len(bg_pubs[k]))
            if k in bg_ltp:
                out["bg_phys_ltp"][i] = 1.0
            na, nb = bg_adj.get(ga), bg_adj.get(gb)
            if na and nb:
                sh = na & nb
                if sh:
                    out["bg_phys_aa"][i] = sum(1.0 / math.log(len(bg_adj[x]) + 2.0) for x in sh)
                out["bg_phys_deg_lo"][i] = math.log1p(min(len(na), len(nb)))
        built_groups.append("BioGRID_Human(4)")

    for i1, i2 in corum_edges:
        ek = (i1, i2) if i1 < i2 else (i2, i1)
        comb_edges[ek] = max(comb_edges.get(ek, 0.0), 0.9)

    # Combined PPI graph diffusion + spectral + DepMap essentiality neighborhood
    dm_path = os.path.join(raw_dir, "depmap_24q4_features.npz")
    has_depmap = os.path.isfile(dm_path)
    if has_depmap:
        with np.load(dm_path, allow_pickle=False) as dmz:
            dm_genes = dmz["genes"].astype(str).tolist()
            Zs = dmz["Zs"].astype(np.float32, copy=False)
            # The release cache stores mu. The research cache used mean.
            dm_mean = dmz["mu" if "mu" in dmz else "mean"]

    if comb_edges and n_u >= 35:
        from scipy import sparse
        from scipy.sparse.linalg import svds

        rr, cc, vv = [], [], []
        for (i1, i2), w in comb_edges.items():
            rr.extend((i1, i2)); cc.extend((i2, i1)); vv.extend((w, w))
        A_c = sparse.csr_matrix((vv, (rr, cc)), shape=(n_u, n_u), dtype=np.float32)
        deg_c = np.asarray(A_c.sum(1)).ravel()
        P = sparse.diags(np.where(deg_c > 0, 1.0 / np.maximum(deg_c, 1e-8), 0.0)) @ A_c
        P2 = (P @ P).tocsr()
        out["diff_p2"] = np.asarray(P2[ia, ib]).ravel().astype(np.float32)
        p2_n = np.sqrt(np.asarray(P2.multiply(P2).sum(1)).ravel())
        p2_dot = _chunked(lambda s_: np.asarray(P2[ia[s_]].multiply(P2[ib[s_]]).sum(1)).ravel(), n_p)   # chunked: gathering all rows at once needs many GiB on a full pair list
        out["diff_p2_cos"] = (p2_dot / np.maximum(p2_n[ia] * p2_n[ib], 1e-8)).astype(np.float32)
        isd = np.where(deg_c > 0, 1.0 / np.sqrt(np.maximum(deg_c, 1e-8)), 0.0)
        An_c = sparse.diags(isd) @ A_c @ sparse.diags(isd)
        Uc, Sc, _ = svds(An_c, k=min(32, n_u - 2))
        Ec = (Uc * np.sqrt(np.maximum(Sc, 0.0))[None, :]).astype(np.float32)
        Ecn = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-8)
        out["comb_spec_cos"] = np.sum(Ecn[ia] * Ecn[ib], axis=1).astype(np.float32)
        # PPR spectral approximation (alpha=0.15)
        w_ppr = 0.15 / np.maximum(1.0 - 0.85 * Sc, 1e-3)
        Eppr = (Uc * np.sqrt(np.maximum(w_ppr, 0.0))[None, :]).astype(np.float32)
        Eppr_n = Eppr / (np.linalg.norm(Eppr, axis=1, keepdims=True) + 1e-8)
        out["diff_ppr"] = np.sum(Eppr[ia] * Eppr[ib], axis=1).astype(np.float32)
        out["diff_ppr_cos"] = np.sum(Eppr_n[ia] * Eppr_n[ib], axis=1).astype(np.float32)
        built_groups.append("PPI_Diffusion(5)")

        if has_depmap:
            dm_g2m = {g: float(m) for g, m in zip(dm_genes, dm_mean)}
            neg_dep = np.array([max(-dm_g2m.get(g, 0.0), 0.0) for g in univ_genes], dtype=np.float32)
            B_bin = (A_c > 0).astype(np.float32)
            B_neg = B_bin @ sparse.diags(neg_dep)
            B_e05 = B_bin @ sparse.diags((neg_dep >= 0.5).astype(np.float32))
            B_e08 = B_bin @ sparse.diags((neg_dep >= 0.8).astype(np.float32))
            def _shared(s_):   # chunked: gathering all rows at once needs many GiB on a full pair list
                bb = B_bin[ib[s_]]
                neg = B_neg[ia[s_]].multiply(bb)
                return np.column_stack([np.asarray(B_bin[ia[s_]].multiply(bb).sum(1)).ravel(), np.asarray(neg.sum(1)).ravel(),
                                        np.asarray(B_e05[ia[s_]].multiply(bb).sum(1)).ravel(), np.asarray(B_e08[ia[s_]].multiply(bb).sum(1)).ravel(),
                                        np.asarray(neg.max(axis=1).toarray()).ravel()])
            sh_all = _chunked(_shared, n_p); sh_n, sh_sum_neg, sh_e05, sh_e08, sh_max_neg = (sh_all[:, j] for j in range(5))
            deg_bin = np.asarray(B_bin.sum(1)).ravel()
            sum_neg_row = np.asarray(B_neg.sum(1)).ravel()
            union_n = np.maximum(deg_bin[ia] + deg_bin[ib] - sh_n, 1.0)
            union_neg = np.maximum(sum_neg_row[ia] + sum_neg_row[ib] - sh_sum_neg, 1e-8)
            out["sh_ppi_min_dep"] = (-sh_max_neg).astype(np.float32)
            out["sh_ppi_mean_dep"] = np.where(sh_n > 0, -sh_sum_neg / np.maximum(sh_n, 1.0), 0.0).astype(np.float32)
            out["sh_ppi_sum_neg"] = np.log1p(sh_sum_neg).astype(np.float32)
            out["sh_ppi_n_ess05"] = np.log1p(sh_e05).astype(np.float32)
            out["sh_ppi_n_ess08"] = np.log1p(sh_e08).astype(np.float32)
            out["sh_ppi_ess_jacc"] = (sh_sum_neg / union_neg).astype(np.float32)
            out["un_ppi_mean_dep"] = (-(sum_neg_row[ia] + sum_neg_row[ib] - sh_sum_neg) / union_n).astype(np.float32)
            built_groups.append("PPI_Essentiality(7)")

    # 5. DepMap 24Q4 partial correlation & PC-removed CLR features (7)
    if has_depmap:
        dm_gi = {g: i for i, g in enumerate(dm_genes)}
        ia_d = np.array([dm_gi.get(g, -1) for g in a_arr], dtype=np.int32)
        ib_d = np.array([dm_gi.get(g, -1) for g in b_arr], dtype=np.int32)
        both_d = (ia_d >= 0) & (ib_d >= 0)
        ia_valid, ib_valid = ia_d[both_d], ib_d[both_d]
        U, s, Vt = np.linalg.svd(Zs, full_matrices=False)
        s2 = s ** 2
        for lam, name in ((0.05, "dm_pcor_05"), (0.20, "dm_pcor_20")):
            w = 1.0 / np.sqrt(s2 + lam * float(np.mean(s2)))
            Zp = (w[:, None] * Vt)
            Zpn = Zp / np.maximum(np.linalg.norm(Zp, axis=0, keepdims=True), 1e-8)
            pc = np.zeros(n_p, dtype=np.float32)
            pc[both_d] = _chunked(
                lambda rows: np.sum(Zpn[:, ia_valid[rows]] * Zpn[:, ib_valid[rows]], axis=0), len(ia_valid)
            )
            out[name] = pc
            if name == "dm_pcor_05":
                out["dm_abs_pcor"] = np.abs(pc).astype(np.float32)
        for npc, name in ((40, "dm_w40"), (15, "dm_w15")):
            Vr = U[:, :npc]
            Zr = Zs - Vr @ (Vr.T @ Zs)
            Zrn = Zr / np.maximum(np.linalg.norm(Zr, axis=0, keepdims=True), 1e-8)
            rc = np.zeros(n_p, dtype=np.float32)
            rc[both_d] = _chunked(
                lambda rows: np.sum(Zrn[:, ia_valid[rows]] * Zrn[:, ib_valid[rows]], axis=0), len(ia_valid)
            )
            out[name] = rc
            if name == "dm_w15" and both_d.any():
                # Gene-level CLR z-score on dm_w15
                # Fast random-sample estimate of per-gene mean/sd of cosine similarity
                rng = np.random.default_rng(42)
                sub_idx = rng.choice(len(dm_genes), size=min(1000, len(dm_genes)), replace=False)
                C_sub = Zrn.T @ Zrn[:, sub_idx]
                mu_g = C_sub.mean(axis=1)
                sd_g = np.maximum(C_sub.std(axis=1), 1e-6)
                za = (rc[both_d] - mu_g[ia_valid]) / sd_g[ia_valid]
                zb = (rc[both_d] - mu_g[ib_valid]) / sd_g[ib_valid]
                out["dm_clr_w15"][both_d] = 0.5 * (za + zb)
                out["dm_clr_pos"][both_d] = np.sqrt(np.maximum(za, 0.0) ** 2 + np.maximum(zb, 0.0) ** 2)
        built_groups.append("DepMap_PCor_CLR(7)")

    # 6. gnomAD v4.1 (5)
    gn_path = os.path.join(raw_dir, "gnomad.v4.1.constraint_metrics.tsv")
    if os.path.exists(gn_path):
        gn_m = {}
        with open(gn_path, "r", errors="replace") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            ci = {c: i for i, c in enumerate(hdr)}
            ig, il, ip, im = (ci[name] for name in ("gene", "lof.oe_ci.upper", "lof.pLI", "mis.z_score"))
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) <= max(ig, il, ip, im):
                    continue
                g = _norm(p[ig])
                if g not in hold_genes or g in gn_m:
                    continue
                try:
                    gn_m[g] = (float(p[il]), float(p[ip]), float(p[im]))
                except ValueError:
                    continue
        for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
            va, vb = gn_m.get(ga), gn_m.get(gb)
            if va and vb:
                out["gn_loeuf_lo"][i] = min(va[0], vb[0])
                out["gn_loeuf_hi"][i] = max(va[0], vb[0])
                out["gn_pli_sum"][i] = va[1] + vb[1]
                out["gn_mis_lo"][i] = min(va[2], vb[2])
                out["gn_mis_hi"][i] = max(va[2], vb[2])
        built_groups.append("gnomAD_v4.1(5)")

    # 7. MSigDB v2026.1.Hs (6)
    for fname, pref, want_jacc in (
        ("h.all.v2026.1.Hs.symbols.gmt", "hallmark", False),
        ("c2.cp.wikipathways.v2026.1.Hs.symbols.gmt", "wikipw", True),
        ("c3.tft.v2026.1.Hs.symbols.gmt", "tft", False),
    ):
        fp = os.path.join(raw_dir, fname)
        if os.path.exists(fp):
            j, ic = _gmt_pair_feats(fp, a_arr, b_arr)
            out[f"{pref}_ic"] = ic
            if want_jacc:
                out[f"{pref}_jacc"] = j
            built_groups.append(f"MSigDB_{pref}")

    c1_path = os.path.join(raw_dir, "c1.all.v2026.1.Hs.symbols.gmt")
    if os.path.exists(c1_path):
        g2band: dict[str, set[str]] = defaultdict(set)
        g2arm: dict[str, set[str]] = defaultdict(set)
        for bname, gs in _load_gmt(c1_path).items():
            m = re.match(r"^(chr\w+[pq])", bname, re.I)
            arm = m.group(1).lower() if m else bname.lower()
            for g in gs:
                if g in hold_genes:
                    g2band[g].add(bname.lower())
                    g2arm[g].add(arm)
        for i, (ga, gb) in enumerate(zip(a_arr, b_arr)):
            if g2band.get(ga) and g2band.get(gb) and (g2band[ga] & g2band[gb]):
                out["same_band"][i] = 1.0
            if g2arm.get(ga) and g2arm.get(gb) and (g2arm[ga] & g2arm[gb]):
                out["same_arm"][i] = 1.0
        built_groups.append("MSigDB_c1(2)")

    # 8. DepMap 24Q4 Expression & Buffering (6)
    expr_path = os.path.join(raw_dir, "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    dep_csv = os.path.join(raw_dir, "CRISPRGeneEffect.csv")
    if n_p and os.path.exists(expr_path) and os.path.exists(dep_csv):
        edf = pd.read_csv(expr_path, index_col=0)
        ddf = pd.read_csv(dep_csv, index_col=0)
        edf.columns = [_norm(c.split(" ")[0]) for c in edf.columns]
        ddf.columns = [_norm(c.split(" ")[0]) for c in ddf.columns]
        common = edf.index.intersection(ddf.index)
        if common.empty:
            raise ValueError("DepMap expression and gene-effect files have no matching cell-line IDs")
        edf = edf.loc[common].fillna(0.0)
        ddf = ddf.loc[common].fillna(0.0)
        E_m = edf.values.astype(np.float32)
        D_m = ddf.values.astype(np.float32)
        E_mean = E_m.mean(axis=0)
        E_z = (E_m - E_mean[None, :]) / np.maximum(E_m.std(axis=0, keepdims=True), 1e-8)
        D_z = (D_m - D_m.mean(axis=0, keepdims=True)) / np.maximum(D_m.std(axis=0, keepdims=True), 1e-8)
        eg2i = {g: i for i, g in enumerate(edf.columns)}
        dg2i = {g: i for i, g in enumerate(ddf.columns)}
        n_cl = float(len(common))
        iea = np.array([eg2i.get(g, -1) for g in a_arr], dtype=np.int32)
        ieb = np.array([eg2i.get(g, -1) for g in b_arr], dtype=np.int32)
        ida = np.array([dg2i.get(g, -1) for g in a_arr], dtype=np.int32)
        idb = np.array([dg2i.get(g, -1) for g in b_arr], dtype=np.int32)
        m_ee = (iea >= 0) & (ieb >= 0)
        if m_ee.any():
            out["expr_coexp"][m_ee] = _profile_pair_dot(E_z, E_z, iea[m_ee], ieb[m_ee]) / n_cl
            ea, eb = E_mean[iea[m_ee]], E_mean[ieb[m_ee]]
            out["expr_lo"][m_ee] = np.minimum(ea, eb)
            out["expr_hi"][m_ee] = np.maximum(ea, eb)
            out["expr_abs_diff"][m_ee] = np.abs(ea - eb)
        c_ab = np.zeros(n_p, dtype=np.float32)
        c_ba = np.zeros(n_p, dtype=np.float32)
        m_ab = (iea >= 0) & (idb >= 0)
        if m_ab.any():
            c_ab[m_ab] = _profile_pair_dot(E_z, D_z, iea[m_ab], idb[m_ab]) / n_cl
        m_ba = (ieb >= 0) & (ida >= 0)
        if m_ba.any():
            c_ba[m_ba] = _profile_pair_dot(E_z, D_z, ieb[m_ba], ida[m_ba]) / n_cl
        out["expr_dep_buf_max"] = np.maximum(c_ab, c_ba)
        out["expr_dep_buf_mean"] = 0.5 * (c_ab + c_ba)
        built_groups.append("DepMap_Expr_Buffering(6)")

    # 9. Learned gene embeddings (optional --emb-dir). See THIRD_PARTY_NOTICES.md for provenance.
    if emb_dir and os.path.isdir(emb_dir):
        gf_st = os.path.join(emb_dir, "geneformer", "V2-104M.safetensors")
        gf_n2i = os.path.join(emb_dir, "geneformer", "gene_name_id_dict_gc104M.pkl")
        gf_i2t = os.path.join(emb_dir, "geneformer", "token_dictionary_gc104M.pkl")
        if all(os.path.exists(p) for p in (gf_st, gf_n2i, gf_i2t)):
            with open(gf_n2i, "rb") as f:
                # Only unpickle files downloaded from the official Geneformer source.
                name2id = pickle.load(f)
            with open(gf_i2t, "rb") as f:
                # Only unpickle files downloaded from the official Geneformer source.
                id2tok = pickle.load(f)
            w = _read_safetensor_matrix(gf_st, "bert.embeddings.word_embeddings.weight")
            E = np.zeros((n_u, w.shape[1]), dtype=np.float32)
            v = np.zeros(n_u, dtype=bool)
            for i, g in enumerate(univ_genes):
                eid = name2id.get(g)
                tok = id2tok.get(eid) if eid is not None else None
                if tok is not None and 0 <= tok < len(w):
                    E[i] = w[tok]; v[i] = True
            out["gf_cos"], _ = _emb_pair_feats(E, v, ia, ib, 5)
            built_groups.append("Geneformer(1)")

        sc_st = os.path.join(emb_dir, "scgpt", "tdc.safetensors")
        sc_vb = os.path.join(emb_dir, "scgpt", "vocab.json")
        if os.path.exists(sc_st) and os.path.exists(sc_vb):
            with open(sc_vb, encoding="utf-8") as f:
                vocab = json.load(f)
            w = _read_safetensor_matrix(sc_st, "gene_encoder.embedding.weight")
            E = np.zeros((n_u, w.shape[1]), dtype=np.float32)
            v = np.zeros(n_u, dtype=bool)
            for i, g in enumerate(univ_genes):
                tok = vocab.get(g)
                if tok is not None and 0 <= tok < len(w):
                    E[i] = w[tok]; v[i] = True
            out["scgpt_cos"], _ = _emb_pair_feats(E, v, ia, ib, 5)
            built_groups.append("scGPT(1)")

        gpt_p = find_genept(emb_dir)
        if gpt_p is not None:
            with open(gpt_p, "rb") as f:
                # Only unpickle files downloaded from the official GenePT source.
                gd = pickle.load(f)
            dim = len(next(iter(gd.values())))
            E = np.zeros((n_u, dim), dtype=np.float32)
            v = np.zeros(n_u, dtype=bool)
            for i, g in enumerate(univ_genes):
                vec = gd.get(g)
                if vec is not None:
                    E[i] = np.asarray(vec, dtype=np.float32); v[i] = True
            out["genept_cos"], out["genept_wcos"] = _emb_pair_feats(E, v, ia, ib, 5)
            built_groups.append("GenePT(2)")

    df = pd.DataFrame(out, index=uniq_keys)
    df.index.name = "key"
    print(f"Built 67 optional columns for {n_p} unique pairs in {time.time()-t0:.1f}s. Populated: {built_groups or ['none (all 0.0)']}", flush=True)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the optional external feature table for Opal v2.")
    ap.add_argument("--pairs", required=True, help="Input CSV with columns a, b (gene symbols).")
    ap.add_argument("--raw-dir", required=True, help="Directory containing downloaded open-licence raw databases.")
    ap.add_argument("--emb-dir", default=None, help="Optional directory containing Geneformer / scGPT / GenePT checkpoints.")
    ap.add_argument("--out", required=True, help="Output .csv.gz path.")
    args = ap.parse_args(argv)

    pairs_df = pd.read_csv(args.pairs)
    if not {"a", "b"}.issubset(pairs_df.columns):
        ap.error("PAIRS CSV must have columns 'a' and 'b'.")
    df = build_all_67(pairs_df, args.raw_dir, args.emb_dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, compression="gzip" if args.out.endswith(".gz") else None)
    print(f"Wrote {args.out} ({df.shape[0]} rows x {df.shape[1]} cols)", flush=True)


if __name__ == "__main__":
    main()
