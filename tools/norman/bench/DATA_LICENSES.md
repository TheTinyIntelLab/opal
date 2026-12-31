# Data Provenance & Licences — `norman-expression` Track

All upstream data and references are audited before scoring. No upstream raw single-cell matrices or third-party embeddings are redistributed in Opal releases; only reproduction/fetching code and fitted model weights are shipped.

| Asset | Source / Identifier | Licence / Terms | Redistribution in Opal? | Notes |
|---|---|---|---|---|
| **Norman et al. 2019 primary Perturb-seq counts** | NCBI GEO `GSE133344` (`GSE133344_filtered_{barcodes,genes,cell_identities,matrix}.*`), Norman et al., *Science* 2019 (`doi:10.1126/science.aax4438`) | Public NCBI GEO open-access research deposition (no restrictive licence; cite Norman et al. 2019) | **No** (fetched locally via script; SHA-256 verified) | 80,576 QC-passing K562 CRISPRa cells, 8,019 control cells, 105 singles, 126 pairs, 10,623 eligible Ensembl genes |
| **scPerturb v1.1 Norman h5ad** (Opal v1 provenance) | Zenodo record `7278143`, `NormanWeissman2019_filtered.h5ad` (Peidli et al., *Nature Methods* 2024) | **CC BY 4.0** | **No** (not required; GEO primary build matches v1 `references.npz` to `< 6.3e-6`) | Original source of Opal v1 `opal-norman` checkpoint |
| **Opal v1 `opal-norman` reference checkpoint** | `TheTinyIntelLab/opal-norman` (v1.0.0, manifest SHA-256 `b7ecce11de745bf3d89807a2dbcf97073512d2d05fb44090ec92310b95d75456`) | **CC BY 4.0** (weights/references); **MIT** (v1 code) | Reference baseline only | Audited locally; never previously scored on a sealed multi-regime benchmark |
| **Opal v2 Norman code & fitted weights** | The Tiny Intelligence Lab (this work) | **GPL-3.0-only** | Yes (code + fitted weights only; zero upstream raw data or embeddings) | Built strictly from public GEO `GSE133344` |
| **Restricted growth labs** (`ABBVIE25`, `KLINGBEIL24`, `SCHEMATIC25`, `DU17`, `HAN17`, `PARPI25`, `RAS+`, `ChemoGenix`) | N/A | Restricted (box-only) | **Never touched** | Strictly excluded from all Norman work |
