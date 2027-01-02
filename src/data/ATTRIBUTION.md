# Data files shipped with the model
| File | Content | Source | Licence | Cite |
|---|---|---|---|---|
| depmap_24q4_features.npz | z-scored CRISPR gene-effect profiles (17,916 genes × 1,178 lines, float32), the gene mean, and the common-essential flag | DepMap 24Q4 Public, figshare+ 10.25452/figshare.plus.27993248 | CC BY 4.0 | DepMap, Broad (2024). DepMap 24Q4 Public. |
| gene_pair_priors.csv.gz | 364,310 gene pairs: STRING v12 combined score ≥ 700 flag/score and Ensembl Compara paralogue identity | STRING v12 (string-db.org); Ensembl Compara | STRING: CC BY 4.0; Ensembl: no restrictions | Szklarczyk et al. 2023 NAR; Ensembl 2024 NAR |
| gene_synonyms.csv.gz | 65,690 symbol aliases → approved symbol | NCBI gene_info (Homo sapiens) | public domain | NCBI Gene |

`depmap_24q4_features.npz` is a release asset, not stored in git (see the repository README.md, "Getting the DepMap cache"). Rebuild it with tools/build_depmap_cache.py and the priors with tools/build_pair_priors.py.
None of these files contains combinatorial screen data.

The separate Opal v2 expression checkpoints use Norman et al. (2019), GEO `GSE133344`, and Tahoe Therapeutics (Tahoe Bio), `tahoebio/EmeraldBay` at revision `f2a0be6b02f731553657f0115c345b20bb020ede`, respectively. The Norman references were cross-checked against scPerturb v1.1, Zenodo `7278143` (CC BY 4.0). The EmeraldBay dataset card says `license: cc-by-4.0` and the pinned licence file says `CC0 1.0 Universal`. Opal attributes EmeraldBay under CC BY 4.0. The repository ships GPL-3.0-only inference code and fitted Opal weights for these two tracks. [Expression source notices](https://github.com/TheTinyIntelLab/opal/blob/ac6b2a8bb94dd806302f0042904c0221f070bee7/THIRD_PARTY_NOTICES.md#expression-tracks)

## Source inventory for the 84 default features

The research box's provenance audit recorded the sources and licences below for all 84 default features. The first four rows cover the 17 built-in features. The remaining rows cover the 67 optional inputs, which default to zero when absent. Release identifiers are included where the audit records them.

| Source and release | Licence recorded by the research box | Features |
| --- | --- | --- |
| Target-screen single-gene scores | User-supplied | `lo`, `hi` |
| STRING v12.0, bundled score | CC BY 4.0 | `str7` |
| Ensembl Compara, bundled paralogue identity | Open / no restrictions | `par20`, `pid` |
| DepMap Public 24Q4, built-in cache | CC BY 4.0 | `dmcor`, `dmlo`, `dmhi`, `dmce`, `dm_gls`, `dm_abs_gls`, `dm_skew_lo`, `dm_q05_sum`, `dm_min_lo`, `dm_kurt_hi`, `dm_emb_cos`, `dm_cond_tail` |
| STRING v12.0, human protein links | CC BY 4.0 | `str_comb`, `str_exp`, `str_db`, `str_aa`, `str_2hop_jacc`, `str_deg_lo`, `str_deg_hi`, `str_emb_cos` |
| Ensembl Compara, `hs_paralogs.tsv.gz` | Open / no restrictions | `para_inv_fam`, `para_closest`, `para_min_id` |
| Reactome, `NCBI2Reactome_All_Levels.txt` | CC0 | `react_jacc`, `react_inv_sz` |
| Gene Ontology Annotation, human, `goa_human.gaf.gz` | CC BY 4.0 | `go_bp_ic`, `go_cc_ic`, `go_mf_ic` |
| Reactome + GOA Human | CC0 + CC BY 4.0 | `path_emb_cos` |
| CORUM human complexes, `corum_human.txt` | CC BY 4.0 per the CORUM 2022 and 2024 papers; the website About page still shows a 2018 CC BY-NC 4.0 notice (see THIRD_PARTY_NOTICES.md, provenance notes) | `corum_any` |
| BioGRID v5.0.264 Human Physical | MIT | `bg_phys_cnt`, `bg_phys_ltp`, `bg_phys_aa`, `bg_phys_deg_lo` |
| BioGRID v5.0.264 Yeast SGA + Alliance of Genome Resources Orthology | MIT + CC BY 4.0 | `yeast_neg_gi` |
| gnomAD v4.1 Constraint Metrics | CC0 | `gn_loeuf_lo`, `gn_loeuf_hi`, `gn_pli_sum`, `gn_mis_lo`, `gn_mis_hi` |
| UniProtKB human InterPro, Pfam and subcellular location annotations | CC BY 4.0 | `ipr_jacc`, `ipr_ic`, `pfam_ic`, `subcell_jacc` |
| STRING v12.0 + BioGRID v5.0.264 Human Physical + CORUM + DepMap Public 24Q4 | CC BY 4.0 + MIT | `sh_ppi_n_ess05`, `sh_ppi_sum_neg`, `sh_ppi_n_ess08`, `sh_ppi_ess_jacc`, `sh_ppi_min_dep`, `sh_ppi_mean_dep`, `un_ppi_mean_dep` |
| STRING v12.0 + BioGRID v5.0.264 Human Physical + CORUM | CC BY 4.0 + MIT | `diff_p2_cos`, `diff_p2`, `diff_ppr_cos`, `diff_ppr`, `comb_spec_cos` |
| DepMap Public 24Q4, `CRISPRGeneEffect.csv` via the cache | CC BY 4.0 | `dm_abs_pcor`, `dm_pcor_05`, `dm_pcor_20`, `dm_w40`, `dm_w15`, `dm_clr_w15`, `dm_clr_pos` |
| GenePT (Chen & Zou 2024), v0 `GPT_3_5_gene_embeddings.pickle` (Zenodo 10030426) or v2 `GenePT_gene_embedding_ada_text.pickle` (Zenodo 10833191) | MIT (code) / CC BY 4.0 (Zenodo deposits); embeddings generated with OpenAI `text-embedding-ada-002` (see THIRD_PARTY_NOTICES.md, provenance notes) | `genept_wcos`, `genept_cos` |
| Geneformer V2-104M, `ctheodoris/Geneformer`, `V2-104M.safetensors` | Apache-2.0 | `gf_cos` |
| scGPT whole-human checkpoint (Cui et al. 2024, `bowang-lab/scGPT`), `tdc.safetensors` | MIT, as listed by the repository, Zenodo, PyPI and the CZI Virtual Cells Platform; the checkpoint folder has no separate weights licence file (see THIRD_PARTY_NOTICES.md, provenance notes) | `scgpt_cos` |
| MSigDB v2026.1.Hs WikiPathways, `c2.cp.wikipathways.v2026.1.Hs.symbols.gmt` | CC BY 4.0 / CC0 (MSigDB terms, see THIRD_PARTY_NOTICES.md, provenance notes) | `wikipw_ic`, `wikipw_jacc` |
| MSigDB v2026.1.Hs TF Targets, `c3.tft.v2026.1.Hs.symbols.gmt` | CC BY 4.0 | `tft_ic` |
| MSigDB v2026.1.Hs Hallmark, `h.all.v2026.1.Hs.symbols.gmt` | CC BY 4.0 | `hallmark_ic` |
| MSigDB v2026.1.Hs Positional Gene Sets, `c1.all.v2026.1.Hs.symbols.gmt` | CC BY 4.0 (HGNC/NCBI public domain) | `same_band`, `same_arm` |
| DepMap Public 24Q4, `OmicsExpressionProteinCodingGenesTPMLogp1.csv` and `CRISPRGeneEffect.csv` | CC BY 4.0 | `expr_coexp`, `expr_dep_buf_max`, `expr_dep_buf_mean`, `expr_lo`, `expr_hi`, `expr_abs_diff` |
