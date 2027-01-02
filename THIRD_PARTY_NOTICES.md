# Third-party notices and licence status

Copyright (c) 2026 The Tiny Intelligence Project. This file records the licence status of the code and the weights, the third-party data that Opal v2 includes or uses, and the licences of its training sources. Predictions have no clinical-use validation. Not legal advice.

## Licence status

| Part | Licence | Facts |
|---|---|---|
| Code (`src/`, `tools/`, `tests/`, `examples/quickstart.py`) | **GPL-3.0-only**, the repository [LICENSE](LICENSE) | The repository licence covers the few-shot code. |
| Weights (`release-assets/fewshot/`) | **GPL-3.0-only**, the repository [LICENSE](LICENSE) | Opal-FewShot (`opal-fewshot.json`) is trained on 16 labs, 10 of which come from the SLKB data deposit (GPL-3.0+); the baseline weights (`nine-feature-baseline.json` and the ensemble members) are trained on 17, also 10 from SLKB. The repository marks the fitted artifact GPL-3.0-only. The other labs are CC BY 4.0 or public GEO data (table below). |
| Data files (`src/data/`, the example screen in `examples/`) | Their sources' terms | See [ATTRIBUTION.md](src/data/ATTRIBUTION.md) and the sections below. |

**The MIT text the box shipped.** The original box build of the model included an MIT licence file (`Copyright (c) 2026 Arjun Vijay Prakash / The Tiny Intelligence Lab`). Its last line said that it covered the code only and that data files keep their sources' licences. That MIT claim is **not adopted** here, and the file is no longer in the tree.

## Data included or used

Opal-FewShot uses 84 features. Opal builds 17 from single-gene scores, the bundled pair priors and the DepMap cache, and zero-fills missing optional inputs. [The open-priors builder](tools/build_open_priors.py) computes 12 optional inputs. [The full feature builder](tools/build_c8_features.py) writes all 67 optional columns and implements 62 from user-downloaded sources. The yeast interaction and four UniProt annotation columns stay at zero. See the [data attribution](src/data/ATTRIBUTION.md) for shipped files.

- **DepMap 24Q4 Public** (figshare+ 27993248, CC BY 4.0): z-scored gene-effect profiles, a gene mean and a common-essential flag in `depmap_24q4_features.npz`. This file is a release asset. It isn't stored in git or included in the package.
- **STRING v12** (CC BY 4.0): scores of at least 700 in `gene_pair_priors.csv.gz`.
- **Ensembl Compara** (no restrictions on use): paralogue identity in the same file.
- **NCBI Gene** (public domain): symbol synonyms in `gene_synonyms.csv.gz`.

- **SHEN26** (Shen et al., Natl Sci Rev 2026, PMC13715443, CC BY 4.0): the rescored HCT116 example screen in `examples/`.

Opal-Bench, which training and the end-to-end check use, is maintained separately and is not included; its data keep the terms below.

## Feature source inventory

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
| CORUM human complexes, `corum_human.txt` | CC BY 4.0 per the CORUM 2022 and 2024 papers; the website About page still shows a 2018 CC BY-NC 4.0 notice (see provenance notes below) | `corum_any` |
| BioGRID v5.0.264 Human Physical | MIT | `bg_phys_cnt`, `bg_phys_ltp`, `bg_phys_aa`, `bg_phys_deg_lo` |
| BioGRID v5.0.264 Yeast SGA + Alliance of Genome Resources Orthology | MIT + CC BY 4.0 | `yeast_neg_gi` |
| gnomAD v4.1 Constraint Metrics | CC0 | `gn_loeuf_lo`, `gn_loeuf_hi`, `gn_pli_sum`, `gn_mis_lo`, `gn_mis_hi` |
| UniProtKB human InterPro, Pfam and subcellular location annotations | CC BY 4.0 | `ipr_jacc`, `ipr_ic`, `pfam_ic`, `subcell_jacc` |
| STRING v12.0 + BioGRID v5.0.264 Human Physical + CORUM + DepMap Public 24Q4 | CC BY 4.0 + MIT | `sh_ppi_n_ess05`, `sh_ppi_sum_neg`, `sh_ppi_n_ess08`, `sh_ppi_ess_jacc`, `sh_ppi_min_dep`, `sh_ppi_mean_dep`, `un_ppi_mean_dep` |
| STRING v12.0 + BioGRID v5.0.264 Human Physical + CORUM | CC BY 4.0 + MIT | `diff_p2_cos`, `diff_p2`, `diff_ppr_cos`, `diff_ppr`, `comb_spec_cos` |
| DepMap Public 24Q4, `CRISPRGeneEffect.csv` via the cache | CC BY 4.0 | `dm_abs_pcor`, `dm_pcor_05`, `dm_pcor_20`, `dm_w40`, `dm_w15`, `dm_clr_w15`, `dm_clr_pos` |
| GenePT (Chen & Zou 2024), v0 `GPT_3_5_gene_embeddings.pickle` (Zenodo 10030426) or v2 `GenePT_gene_embedding_ada_text.pickle` (Zenodo 10833191) | MIT (code) / CC BY 4.0 (Zenodo deposits); embeddings generated with OpenAI `text-embedding-ada-002` (see provenance notes below) | `genept_wcos`, `genept_cos` |
| Geneformer V2-104M, `ctheodoris/Geneformer`, `V2-104M.safetensors` | Apache-2.0 | `gf_cos` |
| scGPT whole-human checkpoint (Cui et al. 2024, `bowang-lab/scGPT`), `tdc.safetensors` | MIT, as listed by the repository, Zenodo, PyPI and the CZI Virtual Cells Platform; the checkpoint folder has no separate weights licence file (see provenance notes below) | `scgpt_cos` |
| MSigDB v2026.1.Hs WikiPathways, `c2.cp.wikipathways.v2026.1.Hs.symbols.gmt` | CC BY 4.0 / CC0 (MSigDB terms, see provenance notes below) | `wikipw_ic`, `wikipw_jacc` |
| MSigDB v2026.1.Hs TF Targets, `c3.tft.v2026.1.Hs.symbols.gmt` | CC BY 4.0 | `tft_ic` |
| MSigDB v2026.1.Hs Hallmark, `h.all.v2026.1.Hs.symbols.gmt` | CC BY 4.0 | `hallmark_ic` |
| MSigDB v2026.1.Hs Positional Gene Sets, `c1.all.v2026.1.Hs.symbols.gmt` | CC BY 4.0 (HGNC/NCBI public domain) | `same_band`, `same_arm` |
| DepMap Public 24Q4, `OmicsExpressionProteinCodingGenesTPMLogp1.csv` and `CRISPRGeneEffect.csv` | CC BY 4.0 | `expr_coexp`, `expr_dep_buf_max`, `expr_dep_buf_mean`, `expr_lo`, `expr_hi`, `expr_abs_diff` |

### Provenance notes

The research box recorded these details from the upstream pages. They were not re-checked in this repository. No data or embeddings from these sources are redistributed here; the repository ships only the fitted tree weights and the code that builds the features.

- **MSigDB v2026.1.Hs** (`wikipw_ic`, `wikipw_jacc`, `tft_ic`, `hallmark_ic`, `same_band`, `same_arm`). The [MSigDB licence terms](https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp) place v2022.1 and later under CC BY 4.0. Extra restrictions apply only to KEGG_LEGACY, KEGG_MEDICUS (CC BY-SA 4.0) and BIOCARTA. Opal v2 uses none of those subcollections, only C1, C2:CP:WIKIPATHWAYS, C3:TFT and H.
- **GenePT** (`genept_cos`, `genept_wcos`). The research box trained `release-assets/fewshot/opal-fewshot.json` on GenePT v0 (`GPT_3_5_gene_embeddings.pickle`, Zenodo 10030426, CC BY 4.0). GenePT v2 (`GenePT_gene_embedding_ada_text.pickle`, Zenodo 10833191, CC BY 4.0) provides the equivalent `text-embedding-ada-002` embeddings of NCBI Gene summaries, with a slightly expanded gene list. The upstream embeddings were generated through OpenAI's `text-embedding-ada-002` API. `tools/build_c8_features.py` accepts either file name and prefers the v0 name when both are present.
- **scGPT** (`scgpt_cos`). The `bowang-lab/scGPT` repository, Zenodo 10466117, the PyPI package and the CZI Virtual Cells Platform all list the MIT licence. The downloaded whole-human checkpoint folder itself does not ship a separate weights licence file.
- **CORUM** (`corum_any` and the CORUM edges in the combined protein-interaction graph). The sources disagree. The CORUM 2022 and 2024 *Nucleic Acids Research* papers ([doi:10.1093/nar/gkac1015](https://doi.org/10.1093/nar/gkac1015), [doi:10.1093/nar/gkae1033](https://doi.org/10.1093/nar/gkae1033)) state that downloads are under CC BY 4.0. The [CORUM About page](https://mips.helmholtz-munich.de/corum/about) retains a 2018 notice stating CC BY-NC 4.0.

## Training and data source licences
Rechecked 2026-11-25 IST from primary records.
Checked through the Europe PMC REST API (article licence field), the figshare and Zenodo APIs (deposit licence), STRING's licensing page and the Ensembl disclaimer. The query script and raw responses are not shipped.

"Raw" means the published counts or phenotype tables. "Derived" means Opal-Bench's harmonised lab-level table and anything trained on it. Where an article licence and a data-deposit licence disagree, the **stricter** one is applied.

| Source (Opal-Bench id) | Primary record checked | Licence found | Redistribute raw / derived table? | Derivatives + commercial OK? | In Opal-Bench | In public baseline weights |
|---|---|---|---|---|---|---|
| WONG16, SHEN17, NAJM18, ZHAO18, HORLBECK18, THOMPSON21, DIEHL21, PARRISH21, ITO21, TANG22 (via SLKB) | figshare 10.6084/m9.figshare.22902839 (SLKB deposited data) | **GPL-3.0+** (data deposit). The SLKB paper (NAR 2024) is CC BY-NC; individual articles vary (e.g. Parrish 2021 Cell Rep CC BY-NC-ND; Thompson 2021 Nat Commun CC BY) | yes, under GPL-3.0+ with attribution | yes (copyleft) | shipped | yes |
| CHYMERA20 | GEO GSE144281 (Gonatopoulos-Pournatzis 2020, Nat Biotechnol) | GEO public data: NCBI places no restrictions (submitters may claim rights; none stated) | yes | yes | shipped | yes |
| SPIDR25 | Fielden 2025, Nature, PMC12018271 | **CC BY 4.0** | yes | yes | shipped | yes |
| IN4MER24 | Esmaeili Anvar 2024, Nat Commun, PMC11055879 | **CC BY 4.0** | yes | yes | shipped | yes |
| HARLE25 | Harle 2025, Genome Biol, PMC12445041 | **CC BY 4.0** | yes | yes | shipped | yes |
| BURGOLD25 | Burgold 2025, Nat Commun, PMC12808759; Zenodo 17191951 | **CC BY 4.0** (article and deposit) | yes | yes | shipped | yes |
| DEDE20 | Dede 2020, Genome Biol, PMC7558751; figshare 13101142 | **CC BY 4.0** (article); **CC BY + CC0** (figshare item) | yes (**upgraded** from script-only) | yes | shipped | yes |
| SLC25 | Wolf 2025, Mol Syst Biol, PMC12130552 (Dataset EV3) | **CC BY 4.0** (article, including EV files) | yes (**upgraded** from script-only) | yes | shipped | yes |
| SHEN26 (fresh confirmation screen) | Shen 2026, Natl Sci Rev, PMC13715443 (10.1093/nsr/nwag565) | **CC BY 4.0** | yes | yes | shipped as data/fresh (not in training) | not trained on |
| DepMap 24Q4 Public | figshare+ 27993248 | **CC BY 4.0** | yes (a z-scored derivative ships as depmap_24q4_features.npz) | yes | — | input features |
| STRING v12 | string-db.org licensing page | attribution-only licence covering data files and scores; commercial use allowed ("CC BY" terms) | yes | yes | priors | input features |
| Reactome, GOA (human), CORUM, BioGRID v5.0.264 (human physical; yeast SGA), Alliance orthology, gnomAD v4.1, UniProtKB | the resources' licence pages, as listed in the headers of tools/build_open_priors.py | CC0 (Reactome, gnomAD); CC BY 4.0 (GOA, CORUM, Alliance, UniProtKB); MIT (BioGRID). CORUM's sources disagree; see the provenance notes above | yes | yes | — | optional input features of Opal-FewShot |
| Ensembl Compara (paralogues) | ensembl.org legal disclaimer | "no restrictions on access to, or use of, the data" | yes | yes | priors | input features |
| NCBI gene_info (symbol synonyms) | NCBI | public domain (US government work) | yes | yes | synonyms table | symbol mapping |

**Summary**
- **17 labs ship as data:** 15 shipped before, plus DEDE20 and SLC25, upgraded after the recheck. Together that is 334,669 lab-level pairs, plus the SHEN26 fresh table.
- **Excluded script-only labs** are ABBVIE25, KLINGBEIL24, SCHEMATIC25, DU17 and HAN17. Their data were excluded from the redistributed weights. The previous source audit applied the stricter terms when the article and linked deposit disagreed.
- The 9-feature baseline uses the 17 shipped labs. Opal-FewShot uses 16 of them, excluding BURGOLD25. [The usage guide](docs/usage.md#retrain-the-weights) gives the commands for both trainers.
- The weights contain fitted values. The SLKB deposit terms are GPL-3.0+. The feature inventory records the research box's audit of the sources used for Opal-FewShot.
- Not legal advice: the licences are recorded as found on 2026-11-25.
## Expression tracks

Opal v2 code and fitted weights are GPL-3.0-only. Norman uses the K562 CRISPRa data from Norman et al., *Science* (2019), DOI `10.1126/science.aax4438`, NCBI GEO `GSE133344`. The historical build cross-checked gene order and measured singles against Opal v1 references derived from the scPerturb v1.1 Norman dataset, Zenodo `7278143` (Peidli et al., CC BY 4.0). [GEO deposition](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344) · [scPerturb v1.1](https://doi.org/10.5281/zenodo.7278143)

EmeraldBay uses data from Tahoe Therapeutics (Tahoe Bio), `tahoebio/EmeraldBay`, revision `f2a0be6b02f731553657f0115c345b20bb020ede`. The dataset card's YAML states `license: cc-by-4.0` while the same revision’s `LICENSE.md` states `CC0 1.0 Universal`. Opal uses the stricter CC BY 4.0 attribution terms. Opal redistributes neither upstream expression data nor third-party embeddings. [Pinned dataset card](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/README.md) · [Pinned licence](https://huggingface.co/datasets/tahoebio/EmeraldBay/blob/f2a0be6b02f731553657f0115c345b20bb020ede/LICENSE.md)

## Chemical combinations

Opal-Chem uses the NCI-ALMANAC combination screen from the National Cancer Institute's Developmental Therapeutics Program, released `ComboDrugGrowth_Nov2017.zip` (SHA-256 `69367a8b654908ebf70a752548c8d240fda2b751336eff0241a5986628696100`), described in Holbeck et al., *Cancer Research* 77(13):3564-3576 (2017), DOI `10.1158/0008-5472.CAN-17-0489`. Works of the US Government are not subject to copyright in the United States. Opal redistributes neither the upstream screen nor the prepared cache; `tools/chem/prepare_data.py` rebuilds the cache from the public archive. Opal v2 chemical code and fitted weights are GPL-3.0-only. [NCI-ALMANAC download](https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/338237347/NCI-ALMANAC) · [Holbeck et al. 2017](https://doi.org/10.1158/0008-5472.CAN-17-0489)
