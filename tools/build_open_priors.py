"""Build optional open-licence features for the Opal v2 default weights.

SPDX-License-Identifier: GPL-3.0-only

Usage (from a repository checkout):
  python tools/build_open_priors.py PAIRS.csv RAW_DIR OUT.csv.gz
    PAIRS.csv   columns a, b (gene symbols)
    RAW_DIR     folder with the public files listed in build_external_priors_from_raw
    OUT.csv.gz  table indexed by sorted pair key ('a|b') for OpalFewShot.featurize(..., external=table)

The default weights use 84 features. Opal computes 17 built-in features during featurization.
This tool emits the 67 optional external columns and builds 12 from BioGRID, gnomAD, CORUM and
Reactome. Missing inputs yield 0.0. The 55 optional features without a builder also yield 0.0.
Reactome uses BioGRID and can take the optional Homo_sapiens.gene_info.gz file for
the same mapping and pathway sizes as build_c8_features.py. See the function docstring.
"""
from __future__ import annotations

import gzip
import math
import os
import runpy
import sys

import numpy as np
import pandas as pd

runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "use_checkout.py"))   # not needed once opal is installed
from opal.fewshot import EXTERNAL_FEATURES

BUILT_HERE = ["bg_phys_cnt", "bg_phys_ltp", "bg_phys_aa", "bg_phys_deg_lo", "gn_loeuf_lo", "gn_loeuf_hi", "gn_pli_sum", "gn_mis_lo", "gn_mis_hi", "corum_any", "react_jacc", "react_inv_sz"]


def build_external_priors_from_raw(pair_list, raw_dir: str, norm_fn=lambda s: str(s).strip().upper()) -> dict[str, np.ndarray]:
    """Build 12 of the 67 optional features from downloaded public files.

    Each input is optional. Missing inputs and columns without builders yield 0.0.

    - BIOGRID-ORGANISM-Homo_sapiens-5.0.264.tab3.txt (MIT). The interaction features
      use physical interactions between distinct human genes (both taxa 9606).
    - gnomad.v4.1.constraint_metrics.tsv (CC0). Canonical rows with LOEUF, pLI and missense Z.
    - corum_human.txt (CC BY 4.0). Complex IDs and semicolon-separated subunit gene names.
    - NCBI2Reactome_All_Levels.txt (CC0). NCBI Gene IDs and pathway IDs from Homo sapiens rows.
      Without a usable BioGRID Entrez-to-symbol map, both features stay 0.0 and the
      builder warns on stderr. BioGRID maps only IDs that appear with a symbol in a
      human interactor column, regardless of the interaction type or partner.
    - Homo_sapiens.gene_info.gz (NCBI Gene, public domain, optional). With a usable
      BioGRID map and this file, Reactome uses the NCBI symbols and counts mapped
      human rows per pathway, just as build_c8_features.py does. Without this file,
      Reactome uses BioGRID for symbol lookups and counts all human Reactome rows
      per pathway. This keeps unmapped members in the size estimate, which can
      exceed the full builder's count. Genes missing from BioGRID get no memberships.
      In both cases, only sizes 2–250 contribute to either Reactome feature.
    """
    from collections import defaultdict

    n_p = len(pair_list)
    pair_set = set(pair_list)
    split_pairs = [tuple(k.split("|", 1)) for k in pair_list]
    out = {c: np.zeros(n_p, dtype=np.float32) for c in EXTERNAL_FEATURES}

    # Entrez-to-symbol map, filled from BioGRID below and used by the Reactome section.
    entrez_to_symbol: dict[str, str] = {}

    # 1. BioGRID (MIT): human symbols for Reactome, physical interactions for graph features.
    bg_path = os.path.join(raw_dir, "BIOGRID-ORGANISM-Homo_sapiens-5.0.264.tab3.txt")
    if os.path.exists(bg_path):
        bg_pubs = defaultdict(set); bg_ltp = set(); bg_adj = defaultdict(set)
        with open(bg_path, "r", errors="replace") as f:
            f.readline()
            for line in f:
                p = line.split("\t")
                if len(p) < 18:
                    continue
                ga, gb = norm_fn(p[7]), norm_fn(p[8])
                # Entrez IDs, official symbols and taxa for the two interactors.
                for entrez, symbol, taxon in ((p[1].strip(), ga, p[15]), (p[2].strip(), gb, p[16])):
                    if taxon == "9606" and entrez.isdigit() and symbol and symbol != "-":
                        entrez_to_symbol[entrez] = symbol
                if p[12] != "physical" or p[15] != "9606" or p[16] != "9606":
                    continue
                if not ga or not gb or ga == gb:
                    continue
                bg_adj[ga].add(gb); bg_adj[gb].add(ga)
                k = f"{ga}|{gb}" if ga < gb else f"{gb}|{ga}"
                if k in pair_set:
                    bg_pubs[k].add(p[14])
                    if "Low Throughput" in p[17]:
                        bg_ltp.add(k)
        inv_log_d = {g: 1.0 / math.log(len(nb) + 1.0) for g, nb in bg_adj.items() if nb}
        for i, (k, (a, b)) in enumerate(zip(pair_list, split_pairs)):
            if k in bg_pubs: out["bg_phys_cnt"][i] = math.log1p(len(bg_pubs[k]))
            if k in bg_ltp: out["bg_phys_ltp"][i] = 1.0
            out["bg_phys_deg_lo"][i] = min(math.log1p(len(bg_adj.get(a, ()))), math.log1p(len(bg_adj.get(b, ()))))
            na, nb = bg_adj.get(a), bg_adj.get(b)
            if na and nb:
                if len(na) > len(nb): na, nb = nb, na
                s = sum(inv_log_d.get(w, 0.0) for w in na if w in nb)
                if s > 0: out["bg_phys_aa"][i] = math.log1p(s)

    # 2. gnomAD v4.1 constraint (CC0)
    gn_path = os.path.join(raw_dir, "gnomad.v4.1.constraint_metrics.tsv")
    if os.path.exists(gn_path):
        gn = {}
        with open(gn_path, "r", errors="replace") as f:
            hdr = f.readline().rstrip("\n").split("\t")
            ci = {c: i for i, c in enumerate(hdr)}
            for line in f:
                p = line.rstrip("\n").split("\t")
                if p[ci.get("canonical", -1)] != "true":
                    continue
                g = norm_fn(p[ci["gene"]])
                def _f(col):
                    try: return float(p[ci[col]])
                    except Exception: return 0.0
                gn[g] = (_f("lof.oe_ci.upper"), _f("lof.pLI"), _f("mis.z_score"))
        for i, (a, b) in enumerate(split_pairs):
            ga, gb = gn.get(a), gn.get(b)
            if ga and gb:
                out["gn_loeuf_lo"][i] = min(ga[0], gb[0])
                out["gn_loeuf_hi"][i] = max(ga[0], gb[0])
                out["gn_pli_sum"][i] = ga[1] + gb[1]
                out["gn_mis_lo"][i] = min(ga[2], gb[2])
                out["gn_mis_hi"][i] = max(ga[2], gb[2])

    # 3. CORUM complexes (CC BY 4.0)
    corum_path = os.path.join(raw_dir, "corum_human.txt")
    if os.path.exists(corum_path):
        g2c = defaultdict(set)
        with open(corum_path, "r", errors="replace") as f:
            hdr = f.readline().strip().split("\t")
            ic, ig = hdr.index("complex_id"), hdr.index("subunits_gene_name")
            for line in f:
                p = line.strip().split("\t")
                if len(p) <= ig: continue
                gs = {norm_fn(x) for x in p[ig].split(";") if x.strip() and x.strip() != "None"}
                if len(gs) >= 2:
                    for g in gs: g2c[g].add(p[ic])
        for i, (a, b) in enumerate(split_pairs):
            if g2c.get(a) and g2c.get(b) and (g2c[a] & g2c[b]):
                out["corum_any"][i] = 1.0

    # 4. Reactome pathways (CC0)
    react_path = os.path.join(raw_dir, "NCBI2Reactome_All_Levels.txt")
    if os.path.exists(react_path) and not entrez_to_symbol:
        reason = "BioGRID has no usable human IDs" if os.path.exists(bg_path) else "BioGRID absent"
        print(f"build_open_priors: no Entrez-to-symbol map ({reason}); "
              "react_jacc and react_inv_sz stay 0.0", file=sys.stderr)
    elif os.path.exists(react_path):
        gene_info_path = os.path.join(raw_dir, "Homo_sapiens.gene_info.gz")
        use_ncbi_symbols = os.path.exists(gene_info_path)
        if use_ncbi_symbols:
            entrez_to_symbol = {}
            with gzip.open(gene_info_path, "rt", errors="replace") as f:
                f.readline()
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 6:
                        entrez_to_symbol[p[1]] = norm_fn(p[2])

        g2r = defaultdict(set)
        rsz = defaultdict(int)
        with open(react_path, "r", errors="replace") as f:
            for line in f:
                p = line.strip().split("\t")
                if len(p) < 6 or p[5] != "Homo sapiens":
                    continue
                g = entrez_to_symbol.get(p[0])
                rid = p[1]
                if g or not use_ncbi_symbols:
                    rsz[rid] += 1
                if g:
                    g2r[g].add(rid)
        specific = {rid for rid, size in rsz.items() if 2 <= size <= 250}
        for i, (a, b) in enumerate(split_pairs):
            ra, rb = g2r.get(a, set()) & specific, g2r.get(b, set()) & specific
            sh = ra & rb
            if sh:
                out["react_jacc"][i] = len(sh) / len(ra | rb)
                out["react_inv_sz"][i] = max(1.0 / math.log2(rsz[r] + 1.0) for r in sh)

    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[0] in ("-h", "--help"): raise SystemExit(__doc__)
    pairs = pd.read_csv(argv[0]); a = pairs.a.astype(str).values; b = pairs.b.astype(str).values
    keys = [f"{x}|{y}" if x < y else f"{y}|{x}" for x, y in zip(a, b)]
    out = build_external_priors_from_raw(keys, argv[1])
    table = pd.DataFrame({c: out[c] for c in EXTERNAL_FEATURES}, index=pd.Index(keys, name="key"))
    table = table[~table.index.duplicated()]; table.to_csv(argv[2])
    built = [c for c in BUILT_HERE if (table[c] != 0).any()]
    print(f"wrote {len(table)} pairs x {len(EXTERNAL_FEATURES)} external features to {argv[2]}; non-zero from raw files: {built}; always 0.0 (no builder): {len(EXTERNAL_FEATURES) - len(BUILT_HERE)} features")


if __name__ == "__main__":
    main()
