# Data files shipped with the model
| File | Content | Source | Licence | Cite |
|---|---|---|---|---|
| depmap_24q4_features.npz | z-scored CRISPR gene-effect profiles (17,916 genes × 1,178 lines, float32), the gene mean, and the common-essential flag | DepMap 24Q4 Public, figshare+ 10.25452/figshare.plus.27993248 | CC BY 4.0 | DepMap, Broad (2024). DepMap 24Q4 Public. |
| gene_pair_priors.csv.gz | 364,310 gene pairs: STRING v12 combined score ≥ 700 flag/score and Ensembl Compara paralogue identity | STRING v12 (string-db.org); Ensembl Compara | STRING: CC BY 4.0; Ensembl: no restrictions | Szklarczyk et al. 2023 NAR; Ensembl 2024 NAR |
| gene_synonyms.csv.gz | 65,690 symbol aliases → approved symbol | NCBI gene_info (Homo sapiens) | public domain | NCBI Gene |

`depmap_24q4_features.npz` is a release asset, not stored in git (see the repository README.md, "Getting the DepMap cache"). Rebuild it with tools/build_depmap_cache.py and the priors with tools/build_pair_priors.py.
None of these files contains combinatorial screen data.

## Source inventory for the 84 default features

The first four rows cover the 17 built-in features. The other 67 come from optional tables, with missing values set to 0.0. [The public builder](../../tools/build_open_priors.py) produces 12 of the 67 from BioGRID human physical interactions, gnomAD, CORUM and Reactome. The research box used all 84 features in evaluation. The release checkout does not contain the 67-feature reference table.

| Source or input family | Terms recorded in this repository | Features |
|---|---|---|
| Target-screen single-gene scores | User-supplied | `lo`, `hi` |
| STRING v12 bundled score | CC BY 4.0 | `str7` |
| Ensembl Compara bundled paralogue identity | Ensembl places no restrictions on use of the data | `par20`, `pid` |
| DepMap 24Q4 Public, built-in | CC BY 4.0 | `dmcor`, `dmlo`, `dmhi`, `dmce`, `dm_gls`, `dm_abs_gls`, `dm_skew_lo`, `dm_q05_sum`, `dm_min_lo`, `dm_kurt_hi`, `dm_emb_cos`, `dm_cond_tail` |
| STRING v12 extras | CC BY 4.0 | `str_comb`, `str_exp`, `str_db`, `str_aa`, `str_2hop_jacc`, `str_deg_lo`, `str_deg_hi`, `str_emb_cos` |
| Ensembl Compara extras | Apache 2.0, as recorded in the existing attribution | `para_inv_fam`, `para_closest`, `para_min_id` |
| Reactome | CC0 | `react_jacc`, `react_inv_sz` |
| Gene Ontology Annotation, human | CC BY 4.0 | `go_bp_ic`, `go_cc_ic`, `go_mf_ic` |
| Reactome and Gene Ontology Annotation | CC0 and CC BY 4.0 | `path_emb_cos` |
| CORUM | CC BY 4.0 | `corum_any` |
| BioGRID v5.0.264, human physical interactions | MIT | `bg_phys_cnt`, `bg_phys_ltp`, `bg_phys_aa`, `bg_phys_deg_lo` |
| BioGRID v5.0.264, yeast SGA, with Alliance of Genome Resources orthology | MIT and CC BY 4.0 | `yeast_neg_gi` |
| gnomAD v4.1 gene constraint | CC0 | `gn_loeuf_lo`, `gn_loeuf_hi`, `gn_pli_sum`, `gn_mis_lo`, `gn_mis_hi` |
| UniProtKB human InterPro/Pfam and subcellular location | CC BY 4.0 | `ipr_jacc`, `ipr_ic`, `pfam_ic`, `subcell_jacc` |
| PPI and essentiality | source and licence to be confirmed by the research box | `sh_ppi_n_ess05`, `sh_ppi_sum_neg`, `sh_ppi_n_ess08`, `sh_ppi_ess_jacc`, `sh_ppi_min_dep`, `sh_ppi_mean_dep`, `un_ppi_mean_dep` |
| Graph diffusion and spectral similarity | source and licence to be confirmed by the research box | `diff_p2_cos`, `diff_p2`, `diff_ppr_cos`, `diff_ppr`, `comb_spec_cos` |
| Dependency-derived priors | source and licence to be confirmed by the research box | `dm_abs_pcor`, `dm_pcor_05`, `dm_pcor_20`, `dm_w40`, `dm_w15`, `dm_clr_w15`, `dm_clr_pos` |
| Learned embeddings | source and licence to be confirmed by the research box | `genept_wcos`, `genept_cos`, `gf_cos`, `scgpt_cos` |
| Pathway and transcription-factor features | source and licence to be confirmed by the research box | `wikipw_ic`, `wikipw_jacc`, `tft_ic`, `hallmark_ic` |
| Cytogenetic location | source and licence to be confirmed by the research box | `same_band`, `same_arm` |
| Expression and dependency buffering | source and licence to be confirmed by the research box | `expr_coexp`, `expr_dep_buf_max`, `expr_dep_buf_mean`, `expr_lo`, `expr_hi`, `expr_abs_diff` |

For the learned embeddings, the model names alone do not establish the checkpoints, versions, training-data terms or rights to redistribute weights fitted on the derived features. The expression and dependency-buffering features also need the exact releases and derivation sources. The unconfirmed rows cannot establish GPL-3.0-only redistribution compatibility for the fitted artifact.
