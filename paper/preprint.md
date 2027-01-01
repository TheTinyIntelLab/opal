# Opal v2 — Small, assay-specific models for combinatorial perturbation

**Arjun Vijay Prakash and [The Tiny Intelligence Lab](https://thetinyintelligencelab.vercel.app/)**

**1 January 2027** · **Repository release 2.0.0**

## Abstract

We evaluate five CPU models that use measured single-perturbation responses to predict paired perturbations. Each model starts from a simple assay-specific rule and adds a regularized correction. The default few-shot human growth model passed all three gates on the one-shot GSE154112 holdout. It also lost to the smaller baseline on clean GSE343308 in a retrospective diagnostic. Norman Balanced scored 149.392 against the incumbent’s 147.649 on the Norman expression confirmation and improved mean L2 from 2.2635 to 2.2399 on the Ahlmann-Eltze protocol. It missed the PerturBench cosine gate. Yeast CoComplex reached 0.05005 RMSE with a 245.4 KB compressed benchmark representation. Its human-to-yeast transfer candidate missed the unrounded zero-shot gate, and its full-spectrum estimator lost to the narrower incumbent under severe noise or sparse training. The chemical-combination spline reached RMSE 8.912, 8.531, and 9.612 on three NCI-ALMANAC splits. Its compressed benchmark representation was about 25.4 KB. On Linux its fast path scored 72,500 rows in 30.5–39.9 ms. Two larger surfaces improved two splits and failed the grouped Primary split. EmeraldBay reached 458.64 against 208.31 for ZERO and 361.88 for the CPA-style baseline, passing all four registered gates.

The historical Opal v2 growth evaluation ranked first in its standard and public-only scopes. The later three-track Opal-Bench board uses an architecture-exposed growth refit and retrospective cross-track completions. Singles-ridge leads that separate board at 153.511. It contains no Opal v2 suite row. We report the original scores, their measurement scopes, and the post-confirmation corrections separately.

**Keywords** · combinatorial perturbation · genetic interaction · few-shot calibration · dose response · benchmark governance

## 1. Introduction and lab principles

A single-perturbation assay can be much easier to collect than an exhaustive pair screen. The task is to predict the response of the pair from those singles and, where the protocol allows it, a small measured calibration set. The response varies by assay. Human and yeast growth are scalar but use different units. Norman and EmeraldBay predict population-mean expression vectors. NCI-ALMANAC measures percent growth at specific drug concentrations. These endpoints demand different null models and different tests of generalization.

We begin with a measured baseline. Additivity gives a reference for population-mean expression, multiplicative fitness is the yeast assay null, and the chemical growth benchmark supplies an expected-growth value. Human depletion screens use MID as a reference. An unordered pair ought to retain its prediction when both interventions and their attributes exchange columns. A query strain and an array strain in yeast have distinct experimental roles, so the corresponding symmetry check swaps the single-fitness values while retaining those roles.

Beating a strong simple baseline is the requirement for promotion in the stated regime. It is a testable design principle. It failed repeatedly here. A complex model can improve overall error while collapsing ranks, losing rare signals, or requiring a much larger working set. We report learned parameters, gzip size, peak resident memory, and CPU time with their measurement scopes. A deployment footprint can exclude local assay inputs required at inference, while process memory can include those inputs. Each finding should be read with both quantities in view.

The lab uses stone names for research projects. Opal is the shared repository name. Model names in this manuscript follow the assay: Norman, Growth, Chem, and EmeraldBay. The package version is 2.0.0. The [model cards and release inventory](#7-everything-shipping-in-opal-200) specify inputs and checkpoint scope. Historical labels appear in evidence tables where they identify the frozen entrant.

Figures 1–8 are specified in the [figure and table plan](figures_and_tables.md). The plots use observed values or explicitly labelled schematics. Missing entries remain missing.

## 2. Related work

Norman et al. used rich single-cell phenotypes to characterize genetic interaction manifolds and decomposed dual perturbations relative to measured singles [1]. Kuzmin et al. used systematic yeast genetic interaction screens to study digenic and trigenic effects [2]. These datasets motivate distinct response models: multivariate expression for CRISPRa and assay-scale fitness for yeast. De Kegel et al. showed how molecular and evolutionary features can inform predictions for paralog synthetic lethality [3]. The yeast cold-start comparison uses functional associations from STRING, which are priors rather than measurements of the held-out phenotype [4].

NCI-ALMANAC provides the chemical combination measurements [5]. Julkunen et al.’s comboFM models a higher-order tensor of drugs, doses, and cellular context [6]. That work motivates holding out matrices and drug pairs as distinct tasks. Its published scores do not substitute for an entrant evaluated on the exact Opal folds.

Ahlmann-Eltze, Huber, and Anders compared learned perturbation predictors with strong linear baselines and exposed the importance of the information available in each test regime [7]. PerturBench makes fitted error and retrieval or ranking performance separately visible [8]. Systema focuses evaluation on perturbation-specific effects and shows how shared response structure can inflate apparent agreement [9]. Those ideas matter in Norman: lower RMSE and better differential-expression agreement coexist with worse cosine ranking.

GEARS uses graph information for multigene prediction [10]. The compositional perturbation autoencoder, CPA, models combinations of perturbations and covariates [11]. Other published comparators include the pretrained models scGPT, Geneformer, UCE, and scFoundation [12–15]. The Ahlmann-Eltze results cited here are quoted measurements under that study’s protocol. Opal-Bench labels such as GEARS Lite and CPA Style denote local adaptations. They do not identify full implementations of the source papers.

## 3. Pre-registration, governance and verification

Every result has an evidence scope. Development includes model choice, sweeps, diagnostics, comparison of subgroups, and retrospective work on exposed splits. A sealed confirmation evaluates frozen choices under the declared split, baseline, metric, budget, and threshold. Once outcomes are inspected, all further use of that holdout is marked as spent. Recomputing a score on the same inputs can verify implementation parity. It does not create another independent test.

<a id="table-1"></a>

**Table 1. Primary and historical registration locks.** For the three primary tracks the ISO display uses `+05:30`. The raw lock strings, including unpunctuated offsets where recorded, are shown alongside them. Historical Frontier and transfer records use the archived timestamps. The digests identify protocols and files. The timestamps and run records supply the chronology.

| Protocol | SHA-256 | Locked IST | Source |
| --- | --- | --- | --- |
| Norman Balanced study | `ceff0d5aea01f13663bdf5e810ff68a78673170064511538600bd45b6e327481` | `2027-01-01T13:22:39+05:30` (raw `2027-01-01T13:22:39+05:30`) | [Repository lock](../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json) |
| Yeast Growth study | `9d8134b652676bd90799a63baa86d8f2f36302382c716eb035f56500360cef30` | `2027-01-01T13:15:00+05:30` (raw `2027-01-01T13:15:00+0530`) | [Repository lock](../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.sha256.json) |
| Chemical spline and surfaces | `26f3ae944687bd267661aed8a2e9669f93f940aa475be3c9e8b0dd5f7d240cc6` | `2027-01-01T13:33:31+05:30` (raw `2027-01-01T13:33:31+0530`) | [Repository lock](../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json) |
| Historical Norman and EmeraldBay GPU sweep | `59e3294c4fe53ebacba45fd803e8a4183c1d229342b6322c4f400b1e53b89a1a` | `2026-12-31T11:22:16+05:30` | Dossier Part 5 lock |
| Opal-Bench combined score | `5edf1ab296c66e9ccdcae336c6a60c969e5c59f4957ad69fce18d068ffdc2449` | `2026-12-31T13:13:15+05:30` | Dossier Part 6 lock |
| Stage 1 Norman | `b5bcde9d5822c87698b0a140c7bfc6840d5f8fe726f6863127450337c291327a` | `2026-12-31T14:57:44+0530` | `PREREGISTRATION_NORMAN_EXTERNAL.md` (dossier Part 4) |
| Stage 2a Growth | `e44241e5ce30dcbfd34262682df242da9199fe67e337f2454a920a56841d2e75` | `2026-12-31T15:03:47+0530` | `PREREGISTRATION_GROWTH_EXTERNAL.md` (dossier Part 4) |
| Stage 2b Growth | `ed00fc4f358e29040cc98fb7564d539ef956de15752d4c98f431f7edf508b2a0` | `2026-12-31T15:59:21+0530` | `PREREGISTRATION_GROWTH_V2_ANISO.md` (dossier Part 4) |
| Stage 3a Chemical | `1b6cf48739de4160d61f7619d781c10d8868bffc24d6b25f8edaa3e689255bbc` | `2026-12-31T15:23:13+0530` | `PREREGISTRATION_CHEM_EXTERNAL.md` (dossier Part 4) |
| Stage 3b Chemical | `e6c32e03093aa950effc76869a90edb5f0d4046526b55d4c7ee1e6d95b47cb87` | `2026-12-31T15:28:52+0530` | `PREREGISTRATION_CHEM_V2_BUGFIX.md` (dossier Part 4) |
| Stage 3c Chemical | `a55d884f026d32b4d5649de0f3d3ff7642c79065c1a6ecd72a564b521aa7146f` | `2026-12-31T15:39:35+0530` | `PREREGISTRATION_CHEM_V3_LOWRANK.md` (dossier Part 4) |
| Stage 3d Chemical | `a0c2be0df1a891ba222e3c3589d6f751a197b9a94ae06c5aab506b5f83658f9f` | `2026-12-31T16:06:24+0530` | `PREREGISTRATION_CHEM_V4_SPLINE.md` (dossier Part 4) |
| Historical Norman benchmark | `eacb15dada6a7cdfc135c1aa20d54f22950766057da3204f3ee5c6af4c99954b` | `2026-12-31T09:05:00+05:30` | [Repository lock](../tools/norman/bench/PREREGISTRATION.sha256.json) |
| Historical EmeraldBay benchmark | `180f7d292c3b28159a1e9119da8e5da15f17d509443e97cd90ceb09764292944` | `2026-12-31T09:01:26+05:30` | [Repository lock](../tools/emeraldbay/PREREGISTRATION_BENCH.sha256) |
| EmeraldBay preliminary protocol | No separate lock supplied | `2026-12-31T08:54:42+05:30` | [Protocol](../tools/emeraldbay/PREREGISTRATION.json) |
| Growth gene-disjoint refit | `a343fa6b16d14eb4e0a075c459e7ce18297a608a308def0f898f4a2b0e903524` | `2026-12-31T12:35:17+05:30` | Dossier Part 6, Growth leaderboard |

The Norman primary lock also pins the research implementation at `5fc7db2e036460ee917682fd8cf0b1e2ef635066b2f53beb64e687e3872626db`. The canonical unordered-pair patch is a recorded successor. Its evidence is a symmetry audit and agreement on the sorted inputs. The earlier verification bytes and scores remain available.

For historical growth, the [spent-holdout ledger](../docs/model_card.md) records previous exposures and the conditions of GSE154112. For Norman and EmeraldBay, the [Norman locked splits](../tools/norman/bench/splits.json) and [EmeraldBay locked splits](../tools/emeraldbay/splits_locked.json) define the replay. Fold identifiers and SHA-256-seeded sampling are part of the protocol. The separately registered combined score was defined after the original component scores had been observed.

Independent processes under `PYTHONHASHSEED=0` and `999` produced equal reported Norman and Growth confirmation metrics in the matching receipts. For Chem, the committed Linux evidence shows equality of the promoted model’s fold RMSE over the fifteen folds. The raw-array hash audit for the rejected surfaces covers only fold zero across the three splits. These controls address order and selected numerical repeatability under the recorded environment. BLAS implementation, thread settings, and compression libraries affect last bits or archive sizes. For the release fit we verify the original distributed archive digest independently of the local compressor’s output length.

## 4. Methods and complete results by track

### 4.1 Few-shot human gene-pair growth

The following chronological record retains the original human growth study and its evidence scopes. We use “growth-legacy” for the two historical Opal-Bench growth snapshots, standard and public-only. The later gene-disjoint growth board and the combined board are described in Section 5. The runnable example, trainer and replication materials are linked in Section 7.

#### Study protocol

The research box evaluated across held-out labs, compared against simple rules with equal calibration budgets, and recorded runtime and artifact size alongside accuracy. The promotion record specifies internal gates and a one-shot external test. The ledger marks each external evaluation as spent after exposure. Later scores on spent holdouts are retrospective results.

#### 2. Origins: The Pre-Registered Negative Benchmark (November 2026, Pilots 1–9)

Our work began with a blunt empirical question following Opal v1 (whose frozen K562 transfer was 1.08–2.15% worse than frozen main effects on 4 external cohorts): *Can a small model predict gene-pair growth scores in a new laboratory better than simple singles-only rules using only single-gene measurements, or a few pair labels?*

Between 2026-11-24 and early December 2026, we harmonized 10 public studies across 22 cell lines from SLKB (280,483 pair measurements) alongside the Horlbeck et al. GSE116198 study [17, 18], and ran **nine pre-registered pilots** with SHA-256 locks:

<a id="table-h1"></a>

**Table H1. Human growth pilot registration and outcomes.**

| Pilot | Question Tested | Pre-Registered Outcome | Key Quantitative Finding |
|---|---|---|---|
| **Pilot 1 & 1b** | K562 $\to$ Jurkat residual transfer using singles only | **FAIL** | Rank-8 / rank-4 residual tied or trailed 7-feature singles rule `B4` ($0.000991$ vs $0.000991$ / $0.001021$; noise floor $\approx 0.000578$). |
| **Pilot 2** | Pooled 7-param rule & 369-param MLP on SLKB LOLO (30 cohorts, 9 labs) | **FAIL** | Pooled 7-param rule lost to `MIN` by **73.0%** (8/30 wins); 369-param MLP lost to `MIN` by **2.4%** because the winning simple rule flips by laboratory. |
| **Pilot 3c** | Singles-distribution rule selector | **FAIL** | Lost to `MIN` by 19.4% (3/30 wins), though beat the best constant training rule by +35.7%. |
| **Pilot 3a** | $k = 25, 50$ pair labels to mix simple rules | **FAIL** | Beat label-picked baselines by only +12.5% to +13.0% (driven by Ito), below gate. |
| **Pilot 3b & 4** | Held-out sibling lines + per-pair Empirical Bayes shrinkage | **FAIL** | +3.9% to +16.6% vs carried-over interaction baselines, wide CIs crossing zero. |
| **Pilot 6 & 7** | Frozen `ATLAS-MID` (6,644 params) on untouched Dede 2020 / CHyMErA 2020 vs SPIDR CRISPRi | **MIXED / FAIL** | Beat `MID` by 27.8% on Dede/CHyMErA nuclease screens, but failed **~3$\times$ worse than `MIN`** on one-time SPIDR CRISPRi. |
| **Pilot 8 & 9** | Replication of frozen `ATLAS-MID` on independent nuclease labs (a mix of public and restricted cohorts) | **FAIL** | Failed to replicate in 3 of 4 independent nuclease cohorts; between-lab interaction agreement ($\rho = 0.24$) fell far below the within-lab replicate ceiling ($\rho = 0.50$). |
| **Foundation-Model Probe** | GBDTs, MLPs, Geneformer, scGPT, GenePT embeddings on raw error | **NEGATIVE** | Still lost to `MIN` and `MID` on raw zero-shot MSE, though ranking which pairs interact beat chance in 16/19 labs. |

**Core scientific lesson of Pilots 1–9:** Zero-shot cross-lab transfer fails because laboratories disagree on the *baseline functional mapping* from $(s_a, s_b)$ to $y_{ab}$ (CRISPRi favors `MIN`; some Cas9 screens favor `ADD`; others sit near `MID` or shift in slope/scale). Therefore, **few-shot calibration ($k \in \{5, 10, 20, 50\}$ labeled pairs from the target screen)** paired with a **symmetry-respecting 4-column basis** $Z_4 = [1, \text{lo}, \text{hi}, \text{lo} \cdot \text{hi}]$ (where $\text{lo} = \min(s_a, s_b), \text{hi} = \max(s_a, s_b)$) and **robust Bayesian shrinkage** became the foundation of Opal v2.

---

#### 3. The 9-feature baseline

The 9-feature baseline is a 496-parameter single-tree model with robust per-line calibration. It uses Huber reweighting, Tukey biweight and gene-level residual shrinkage. The historical release added the Tukey step after the Huber steps. Clean development error was 0.9993× the no-Tukey fit and the 10% corruption comparison was 0.953×. The comparison was selected on development data, and the Tukey pass bar was amended to match the frozen development rule after the cutoff had been seen.

The earlier confirmations numbered 19–31 belong to the FULL preset. Confirmations 32–39 belong to a 22-lab build. The release baseline trains on 17 redistributable labs. The shipped Opal v2 ensemble trains on 16 licence-clean labs and leaves BURGOLD25 out. Source-specific terms are recorded in the [third-party notices](../THIRD_PARTY_NOTICES.md).

Before the ensemble cycles, the baseline research evaluated several alternatives that missed their registered gates. The low-budget technology prior and zero-shot meta-priors failed, as did attempts to remove the atlas from the earlier atlas-based presets under the declared tolerance. Pair-derived singles adjustments, lost-lab fixes, the CRISPRi k = 5 MIN anchor, and two ITO21 fixes failed their development rules. A globally asymmetric interval improved strong-negative coverage by 0.089 on development against a 0.10 requirement. Neither the corresponding interval change nor the early adaptive Tukey step met its adoption rule.

#### 4. Complete Chronological Record: Cycles 1 through 8

The research box recorded pre-registered gates and used cumulative Holm-Bonferroni correction across 15 candidates for the final internal test. Historical candidate outcomes below come from the lifetime research record.

##### Cycle 1 (2026-12-26) — Linear oracle analysis (`0/7 PASS`)
- **Hypothesis:** Estimate the accuracy of a fitted linear oracle on 17 dev labs (LOLO) and test whether enriched biological priors + orthogonalized warm-start + Bayesian mixture-of-labs prior + adaptive Tukey could beat the 9-feature baseline (`0.5252`).
- **Ceiling Reality Check:** An in-sample 5-parameter linear oracle on $Z_g = [1, \text{lo}, \text{hi}, \text{lo}\cdot\text{hi}, \text{gbm}]$ achieved **0.3821** for that model class; adding 5-fold CV gene fixed effects ($u_a + u_b$) reached **0.3145**; the replicate-noise floor is **~0.062**.
- **Result & Verdict:** Best candidate the mixed-prior model reached **0.5108** (**0.9725$\times$**, **−2.75%** vs 9-feature baseline, improving every budget $k = 5, 10, 20, 50$), but missed the strict pre-registered promotion gate (**0/5 PASS** Wave 1, **0/2 PASS** Wave 2). **Verdict: DO NOT PROMOTE.**

##### Cycle 2 (2026-12-26) — Orthogonalized epistasis target (`0/6 PASS`)
- **Hypothesis:** Instead of training the warm-start on raw $y - \text{MID}$ (which mixes lab-specific baseline curvature with biology), train on **per-lab $Z_4$-orthogonalized, variance-standardized epistasis**:
  $$e^{\text{std}}_{i,l} = \text{clip}\!\left(\frac{y_{i,l} - Z_{4,i,l} \hat{\beta}_l}{\sigma_l},\; -5,\; 5\right)$$
  using expanded open-licence biological priors (Ensembl Compara, CORUM, Reactome, STRING v12, GOA Human, DepMap 24Q4 GLS/SVD).
- **Development result:** Out-of-lab residual correlation **doubled** ($+0.104 \to +0.202$, peaking at $r = +0.636$), improving on the prior $Z_g$ fit from **0.3821 $\to$ 0.3521 (−7.2%)** and driving dev17 $k5\text{--}50$ down to **0.4867** ( **0.9267$\times$ / −7.33%** vs 9-feature baseline, 13/17 wins, $p_{\text{Holm}} = 0.0466$).
- **Why It Failed Promotion:** All 6 candidates were caught by the **10% gross-corruption gate** (`cor/prior = 1.017–1.043x`) because Cycle 1's adaptive Tukey ($c = 4.685(1 + 0.015k)$, reaching $8.20$ at $k = 50$) weakened outlier rejection. **Verdict: DO NOT PROMOTE.**

##### Cycle 3 (26 December 2026) — Earlier ensemble and the GSE290153 miss
- **Hypothesis:** Expand to the earlier biological feature set (adding BioGRID v5.0.264 human physical-only interactions, BioGRID Yeast SGA + Alliance orthology `yeast_neg_gi`, gnomAD v4.1 constraint `LOEUF/pLI/mis`, UniProtKB InterPro/Pfam/subcellular compartments, and DepMap conditional tails), restore fixed Tukey $c = 4.685$, and ablate back from Cycle 2's 38-component mixture to a clean single-center BMA + a CRISPRi prior centre.
- **Registered development result:** All 3 candidates passed all 6 gates. The earlier ensemble reached **0.4748** (**−9.60%** vs 9-feature baseline, 15/17 wins, $p_{\text{cum14}} = 0.0056$, worst lab `SLC25 = 1.034`, 10% corruption **0.9199$\times$**).
- **One-shot external holdout (`GSE290153`, now spent):** The earlier candidate missed the registered confirmation rule. Later diagnostics recorded zero-shot errors of $5.53\times$ MID on `FORD23` and $1.25\times$ MID on the `GSE343308` RPE1 screen.

##### Cycle 4 (2026-12-26) — 78–84 Features & The `GSE343308` External Failure (`DO NOT PROMOTE`)
- **Hypothesis:** Add 29 rich network/co-essentiality/expression priors (shared-PPI essentiality, graph diffusion `p2/ppr/spectral`, DepMap partial correlations & CLR, gene-expression co-expression & dependency buffering, cosine features named for GenePT, Geneformer and scGPT, WikiPathways/TFT/Hallmark IC, chromosomal band/arm) and switch strictly to the licence-clean `clean16` training cohort.
- **Dev Result:** The two-regime Bayesian ensemble passed 6/6 internal gates on `clean16` (**0.4529**, **0.862$\times$** 9-feature baseline, **0.955$\times$** Cycle 3).
- **One-Shot External Holdout (`GSE343308` / `DDR26`, MCF10A + RPE1 — SPENT #6):** **FAILED both pre-registered criteria**—scoring **1.061$\times$** 9-feature baseline on clean $k5\text{--}50$ (**0.5566** vs **0.5246**) and **1.095$\times$** under 10% corruption (**0.7171** vs **0.6549**).
- **Verdict: DO NOT PROMOTE.** Rather than discarding the 84-feature biological warm start, we launched a Phase 1 factorial autopsy in Cycle 5.

##### Cycle 5 (2026-12-26) — Covariance-Collapse Autopsy, 2025–2026 Frontier Benchmark & `FORD23` (`DO NOT PROMOTE`)
- **Retrospective factorial diagnostic on `GSE343308`:**
  - The biological warm start transferred residual signal: on external `GSE343308`, it had **7–20$\times$ stronger orthogonal biological signal** ($r_{\text{orth}} = +0.158$ on MCF10A, $+0.222$ on RPE1) than the 9-feature baseline ($+0.021, -0.010$), and `gene_prop` helped (**−1.8%**).
  - Cycles 3 and 4 were sensitive to a drop in prior covariance. Switching column 5 from a raw fitness prediction to a centered epistasis residual $e$ collapsed $S_{\text{emp}}[1,1]$ (the prior variance of $b_{\text{lo}}$) to **$0.0129$**, pinning $k = 5$ calibration near $b_{\text{lo}} \approx 0.95$ on external screens whose true slope was $\approx 0.63$.
  - Simply reparameterizing column 5 to $\text{MID} + \alpha e$ flipped pooled `GSE343308` from a $1.102\times$ loss straight to a **0.9576$\times$ (−4.2%) win** over the 9-feature baseline.
- **2025–2026 Frontier Benchmark (`clean16` LOLO):** We reimplemented four contemporary 2025–2026 frontier baselines cleanly on `clean16`: `ParalogMap_RF` (2025/2026, 136.0 KB), `TL_iGeneCombo` (Oct 2026, 210.9 KB), `GAIN_MLP` (Nov 2026, 72.0 KB), and `AhlmannEltze_FM_Ridge` (2025, 6,447.0 KB). Even the 18.6 KB 9-feature baseline beat all four by **10.4–17.6% clean** and **21.2–27.7% corrupted**; Cycle 5 (**0.4378**, **−16.6%**, 15/16 wins, LOFO-OOD **0.5607 / 0.9295$\times$**) widened that lead to **24.5–29.1% clean** and **27.6–31.3% corrupted**.
- **One-Shot External Holdout (`FORD23`, Ford et al. 2023 [19], CC BY 4.0, 3 TNBC lines $\times$ 325 CDK/AR pairs — SPENT #7):**
  - Passed Criterion 2 (10% corruption): **1.0488** vs 9-feature baseline **1.0875** (**0.9645$\times$**, **−3.6%**; frontier baselines collapsed to **1.79–1.88**).
  - Missed Criterion 1 (clean $k5\text{--}50$) by **0.49%**: **0.8168** vs 9-feature baseline **0.8129** (**1.0049$\times$**, effectively tied; beat all 4 frontier baselines `0.8529–0.8647`, but strongly additive `FORD23` [$r_{\text{add}} = 0.94\text{--}0.97$] favored 2-parameter `ADD+k` at `0.7617`).
- **Verdict: DO NOT PROMOTE.** The diagnostic motivated low-DOF 2- and 3-parameter canonical sub-models (`ADD`, `MID`, `MIN`, with and without $e$) alongside the hybrid $\text{MID} + \alpha e$ block inside a single exact-marginal-likelihood BMA.

##### Cycle 6 (2026-12-26) — 9-Block Heterogeneous-DOF BMA, #1/13 on Primary Human CAR-T `GSE272884`, & Catching the 1-Line `k = 0` Bug (`DO NOT PROMOTE`)
- **Architecture (568.3 KiB):**
  - 84-feature 3-family warm start (3 LightGBM L2 + 2 HistGradientBoosting + 2 LightGBM ExtraTrees, all 120 trees, 15 leaves, pure-NumPy runtime parity `4.30e-9`).
  - 9-block heterogeneous-DOF exact marginal-likelihood BMA: 3 full 5-parameter blocks ($Z_m$ with $\text{MID} + \alpha e$, $Z_e$ empirical covariance, $Z_e$ isotropic OOD covariance) + 3 two-parameter canonical blocks ($[1, \text{ADD}]$, $[1, \text{MID}]$, $[1, \text{MIN}]$) + 3 three-parameter canonical+epistasis blocks ($[1, \text{ADD}, e]$, $[1, \text{MID}, e]$, $[1, \text{MIN}, e]$).
- **Internal Gates (`m = 12`, 6/6 PASS):** `clean16` **0.4378** (**−16.65%**, $p_{\text{Holm}}(m=12) = 0.00696$), LOFO-OOD **0.5598** (**0.9281$\times$**), 10% corruption **0.4936** (**0.7623$\times$ / −23.77%**), **29% faster** than 9-feature baseline.
- **One-Shot External Holdout (`GSE272884`, public June 2026, primary human CAR-T cells, 3 donors $\times$ 2,485 immune-checkpoint pairs, 0.68% pair overlap — SPENT #8):**
  - **Criterion 1 (Clean $k5\text{--}50$ — PASS):** **0.4974** (**#1 of 13 models**, **0.9532$\times$ / −4.68%** vs 9-feature baseline `0.5218`, **3/3 donors**, **195/240 draws**, beating every simple and frontier baseline).
  - **Criterion 2 (10% Corruption — PASS):** **0.5473** (**#1 of 13**, **0.9160$\times$ / −8.40%** vs `0.5975`).
  - **Criterion 3 (Zero-Shot $k = 0$ Safety — FAIL):** **1.5632** pooled (**1.7847** max donor) vs threshold $\le 1.020$.
- **Exact 1-Line Root Cause:** `predict_c6c` anchored $k = 0$ on $Z_4 \mu_{\text{reg}, :4}$ (a depletion-trained slope/intercept fitted on negative-LFC cancer screens), which extrapolated off-scale on primary CAR-T **positive-enrichment** screens ($\overline{s}_a = +0.64$ to $+1.03$).
- **Verdict: DO NOT PROMOTE.** Caught a real user-facing zero-shot bug before it could ever ship.

##### Cycle 7 (2026-12-26/27) — Zero-shot gate and grid sensitivity on `GSE215347` (`DO NOT PROMOTE`)
- **Hypothesis:** Fix $k = 0$ with a $\text{MID}$-anchored depletion gate (only applying bounded epistasis correction on negative depletion screens) and restore the 9-feature baseline's wide $8 \times 11$ marginal-likelihood grid ($\tau \le 1000, s^2 \ge 2^{-8}$).
- **One-Shot External Holdout (`GSE215347`, Najm et al. 2023 [20], CC BY 4.0, 36,046 chromatin-regulator pairs $\times$ `THP-1` & `Reh`, 94.5% unseen pairs — SPENT #9):**
  - **Criterion 3 ($k = 0$ Safety — PASS):** **0.9995** pooled (`THP-1 0.9999`, `Reh 0.9991`), recording near-MID error across **11/11** external human screens (all in $[0.9953, 1.0041]$).
  - **Criterion 2 (10% Corruption — PASS):** **1.0061** (**0.8938$\times$ / −10.6%** vs 9-feature baseline `1.1257`; frontier exploded to **2.02–2.13**).
  - **Criterion 1 (Clean $k5\text{--}50$ — FAIL):** the wider-grid candidate scored **0.8485** (beating 9-feature baseline `0.9005`, **0.9423$\times$**, but losing to frontier baselines `0.8318–0.8374`).
- **Grid diagnostic:** In the same evaluation, the earlier compact-grid ensemble ranked first of 14 on clean error (0.8243, 0.9313 under corruption). The candidate with the wider grid adopted a less constrained fit on noisy small-$k$ draws. The wider-grid candidate also missed internal zero-shot gate G4 in the sign-flip stress test (1.00155 vs the 1.000 threshold).
- **Verdict: DO NOT PROMOTE.** The diagnostic motivated combining the bounded grid with the MID gate.

##### Cycle 8 (2026-12-27) — Bounded grid and zero-shot gate: `PROMOTE`
Cycle 8 combined the bounded grid with the zero-shot gate:
1. **Bounded $5 \times 8$ marginal-likelihood grid:** `ROBUST_TAU = (0.05, 0.2, 0.6, 2.0, 5.0)` prevents near-OLS collapse on noisy small-$k$ draws while `ROBUST_S2 = (2^-5 .. 2^2)` preserves full dynamic range for ultra-clean screens like `NAJM18`.
2. **Zero-shot gate for left-skewed depletion screens.** Anchors $k = 0$ on `MID`, applying bounded epistasis correction (`K0_GAIN_MULT = 0.25`, `K0_SD_CAP = 0.03`) *only* when $\text{mean}(\text{MID}) < -0.40 \cdot \text{sd}(\text{MID})$ and $q_{05}(\text{MID}) + q_{95}(\text{MID}) < 0$; otherwise pure `MID` ($1.0000$).

---

#### 5. Registered results for the default weights

##### 5.1 Internal gates

The research-box report records 6 of 6 gates passed. Lower values denote lower MSE unless indicated.

<a id="table-h2"></a>

**Table H2. Internal selection gates for the default model.**

| Gate | Registered requirement | Recorded result |
|---|---|---|
| Clean, held-out labs, k = 5–50 | At most 0.445 and 0.85× the baseline, and better than the earlier ensemble | 0.42968, or 0.8181× the 9-feature baseline |
| Held-out assay families | Pooled at most 0.96× and worst family at most 1.03× | 0.55523 pooled (0.9205×), worst family 1.0036× |
| Wilcoxon | Two-sided Holm-adjusted p < 0.01 across 15 candidates | Raw p = 0.000580, adjusted p = 0.00870 |
| Breadth and zero-shot stress | At least 13 of 16 wins, worst lab at most 1.05×, geometric mean at most 1.000× MID and worst lab at most 1.020× MID across 4 regimes | 13 of 16 wins, SLC25 at 1.0121×. Worst k = 0 result across the 4 regimes was 1.00000× MID |
| 10% corruption | Pooled at most 0.85× the 9-feature baseline | 0.47117, or 0.7276× the baseline |
| CPU, artifact and parity | At most 1.50× baseline CPU and 750 KB raw, warm-start and calibration parity differences below 1e-8 and 1e-12 | 1.049× CPU, 568.4 KiB raw, parity 4.30e-9 and 0.0 |

The held-out assay family ratios were 0.7448× for Cas12a, 0.9657× for non-paralogue screens, 0.9946× for CRISPRi and 1.0036× for paralogue-only screens. A separate adversarial sign reversal of the epistasis term reached 1.01599× MID pooled and 1.10279× MID on the worst lab. Those runs characterize the gate on their test conditions.

##### 5.2 One-Shot Sealed External Confirmation: `GSE154112` (SPENT #10) — **3 / 3 PASS**
Zhou et al. (2020) *Cell Reports* [16] (NCBI GEO public data): 4 human Cas9 screens spanning two disease models and both LFC signs—`OVCAR8_D21` ovarian cancer (1,326 pairs, positive LFC $+0.393$) and 3 `SH-SY5Y` Parkinson's neuroblastoma screens (378 pairs each, negative LFC); 91–97% unseen pairs, the report records zero overlap with prior spent holdouts. All 10 SHA-256 locks verified prior to scoring:

The benchmark used the screen labels shown in the record. At least one deposited Parkinson-model sample identifies the line as SK-N-MC, while the benchmark record labels it SH-SY5Y. The precise sample-to-derived-cohort mapping is unresolved, so the published cohort labels and scores are retained for tracing. [GEO sample GSM4664080](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4664080)

<a id="table-h3"></a>

**Table H3. One-shot GSE154112 promotion criteria.**

| Pre-Registered Criterion | Opal v2 (Cycle 8) | The 9-feature baseline | Frontier Baselines | Verdict |
|---|---:|---:|---:|:---:|
| **C1: Clean $k5\text{--}50$** | **0.5858** (**0.9968$\times$**, 169/320 draw wins, majority of draws in each screen) | 0.5877 | 0.623–0.637 *(relative gain of 6.0–8.1%)* | **PASS** |
| **C2: 10% Corruption** | **0.6650** (**0.9570$\times$ / −4.30%**, 4/4 screens won) | 0.6949 | 0.799–0.814 *(relative gain of 16.8–18.3%)* | **PASS** |
| **C3: Zero-Shot $k = 0$** | **0.9986** pooled, **1.0000** max unit (`OVCAR8_D21 = 1.0000`; the earlier compact-grid ensemble scored `1.3928`) | 1.0000 | — | **PASS** |


The 15-model pooled comparison placed Opal v2 fourth on clean error. Its pooled win over the 9-feature baseline was 0.32% (0.9968×). Two screens had higher mean clean error than the 9-feature baseline (1.0042× and 1.0059×), even though Opal v2 won clean pooled.

<a id="table-h4"></a>

**Table H4. GSE154112 entrant results by calibration and corruption scope.**

| Model | k = 0 | Clean k = 5–50 | 10% corruption |
|---|---:|---:|---:|
| Earlier ensemble with bounded grid | 1.3928 | 0.57865 | 0.64637 |
| Earlier dual-prior ensemble | 0.9973 | 0.58332 | 0.65918 |
| Earlier tree ensemble | 0.6260 | 0.58457 | 0.70116 |
| Opal v2 | 0.99859 | 0.58576 | 0.66497 |
| The 9-feature baseline | 1.00000 | 0.58767 | 0.69487 |
| Earlier ensemble with gated MID and wide grid | 0.99859 | 0.58860 | 0.70497 |
| TL_iGeneCombo | 0.9947 | 0.62323 | 0.80185 |
| ParalogMap_RF | 0.9927 | 0.63047 | 0.79923 |
| AhlmannEltze_FM_Ridge | 0.9968 | 0.63316 | 0.80341 |
| Z4-ridge | 1.0000 | 0.63553 | 0.85135 |
| GAIN_MLP | 1.0055 | 0.63721 | 0.81439 |
| MID + k-shot | 1.0000 | 0.63773 | 0.85148 |
| ADD + k-shot | 1.8729 | 0.65360 | 0.87207 |
| MID | 1.0000 | 1.00000 | 1.00000 |
| ADD | 1.8729 | 1.87311 | 1.87311 |

##### 5.3 One-shot confirmation and spent-holdout diagnostic

<a id="table-h5"></a>

**Table H5. Independent and spent-screen comparisons.**

| External Holdout (Screens) | Status | $k = 0$ (earlier compact-grid ensemble → Opal v2) | Prior Clean | Opal v2 clean | Opal v2 / baseline Clean | Opal v2 / baseline Cor10 |
|---|---|---:|---:|---:|---:|---:|
| `GSE154112` (4 screens: OVCAR8 + 3× SH-SY5Y) | **One-Shot Confirmation** | `1.3928` $\to$ **0.9986** | 0.5877 | **0.5858** | **0.9968$\times$** | **0.9570$\times$ (−4.3%)** |
| `GSE215347` (2 screens: THP-1, Reh; 36k pairs) | Spent Diagnostic | `0.9157` $\to$ **0.9995** | 0.9005 | **0.8309** | **0.9228$\times$ (−7.7%)** | **0.7231$\times$ (−27.7%)** |
| `GSE272884` (3 screens: primary CAR-T donors) | Spent Diagnostic | `1.5632` $\to$ **0.9999** | 0.5218 | **0.5138** | **0.9847$\times$ (−1.5%)** | **0.9631$\times$ (−3.7%)** |
| `FORD23` (3 screens: TNBC CDK/AR) | Spent Diagnostic | `1.5009` $\to$ **0.9995** | 0.8129 | **0.7840** | **0.9645$\times$ (−3.6%)** | **0.8239$\times$ (−17.6%)** |
| `GSE290153` (1 screen, cohort identity unresolved) | Spent Diagnostic | `0.9951` $\to$ **1.0000** | 1.0435 | **1.0232** | **0.9805$\times$ (−2.0%)** | **0.9443$\times$ (−5.6%)** |
| `GSE343308` (2 screens: MCF10A, RPE1) | Spent Diagnostic | `1.5647` $\to$ **0.9993** | 0.5303 | 0.5514 | `1.0397x`  | **0.9731$\times$ (−2.7%)** |

Among the six public datasets in this section, Opal v2 won 5 of 6 clean comparisons and 6 of 6 under 10% corruption. Zero-shot ratios on the 15 screens ranged from 0.9953 to 1.0041× MID.

---

##### Feature availability ablation

The research box recorded this leave-one-lab-out ablation on clean16. It was not re-run in this repository. Each fold trained on all 84 features from the other 15 clean16 labs, then varied feature availability at inference. The research box used 20 draws per k at k = 5, 10, 20 and 50, with the same 10% calibration-pair corruption protocol as the registered evaluation. Errors are MSE relative to MID. Baseline ratios, lab wins and worst-lab ratios use the 9-feature baseline. GM denotes geometric mean. The full-feature row uses the research box's inputs. The checkout's builder leaves five optional columns at zero, so it cannot reproduce that tier on its own. The baseline pooled MSE ratios were 0.5252 clean and 0.6476 with 10% corruption.

<a id="table-h6"></a>

**Table H6. Development accuracy by feature availability.**

| Setting | Populated / zero-filled | Clean k = 5–50 | Clean vs baseline | 10% corruption | Corrupted vs baseline | Lab wins | Worst lab vs baseline | k = 0 original GM / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Built-in only | 17 / 67 | 0.4986 | 0.9493× | 0.5432 | 0.8388× | 10/16 | HARLE25 1.1507× | 0.9973 / 1.0050 |
| With open priors | 29 / 55 | 0.4953 | 0.9430× | 0.5392 | 0.8327× | 11/16 | HARLE25 1.1238× | 0.9955 / 1.0022 |
| Full features | 84 / 0 | 0.4297 | 0.8181× | 0.4712 | 0.7276× | 13/16 | SLC25 1.0121× | 0.9855 / 1.0000 |

<a id="table-h7"></a>

**Table H7. Zero-shot sensitivity by feature availability.**

| k = 0 regime | Built-in only GM / max | With open priors GM / max | Full features GM / max |
| --- | ---: | ---: | ---: |
| Original | 0.9973 / 1.0050 | 0.9955 / 1.0022 | 0.9855 / 1.0000 |
| Sign flip | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| +1.5 shift | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 3× scale | 0.9991 / 1.0016 | 0.9985 / 1.0006 | 0.9877 / 1.0000 |

The built-in-only tier had a smaller clean gain and lost to the 9-feature baseline on some labs, with HARLE25 reaching 1.1507×. Reproducing the full tier requires separately prepared yeast and UniProt features alongside the 62 inputs implemented in the [builder](../tools/build_c8_features.py). See the [usage guide](../docs/usage.md#optional-external-features) for the builder commands.

#### Opal-Bench evaluation

The research box scored the frozen artifact through the registered worker. The replay of the registered Overall scores had a maximum absolute difference of 2.84e-14. Overall is higher-is-better. Scores are comparable within each scope.

The individual ranking adds Opal v2 to the 26 registered methods. The joint ranking also adds the 9-feature baseline, for 28 methods. The standard scope includes the full registered cohorts. The public-only scope includes licence-clean labs.

##### Standard scope

<a id="table-h8"></a>

**Table H8. Historical standard-scope overall ranks.**

| Joint rank | Model | Overall |
|---:|---|---:|
| 1 | Opal v2 | 157.446 |
| 2 | The 9-feature baseline | 145.207 |
| 3 | ADD | 126.757 |
| 4 | MID | 126.073 |
| 5 | Singles-ridge | 124.783 |
| 6 | NG-MC | 122.732 |
| 7 | UCE-33L-ridge | 122.326 |
| 8 | Opal v1 API (K562) | 121.444 |
| 9 | MIN | 121.140 |
| 10 | scFoundation-ridge | 120.811 |

<a id="table-h9"></a>

**Table H9. Historical standard-scope per-track ratios.**

| Track | Measured pairs | Opal v2 MSE / MID | 9-feature baseline MSE / MID | Opal v2 individual rank |
|---|---:|---:|---:|---:|
| dev | 0 | 0.9863 | 0.9338 | 1 / 26 |
| dev | 5 | 0.5225 | 0.6682 | 1 / 53 |
| dev | 10 | 0.4595 | 0.5577 | 1 / 53 |
| dev | 20 | 0.4039 | 0.4816 | 1 / 53 |
| dev | 50 | 0.3616 | 0.4238 | 1 / 53 |
| test | 0 | 0.9993 | 1.0000 | 1 / 26 |
| test | 5 | 0.5753 | 0.5921 | 1 / 53 |
| test | 10 | 0.4915 | 0.5211 | 1 / 53 |
| test | 20 | 0.4371 | 0.4599 | 1 / 53 |
| test | 50 | 0.4005 | 0.4122 | 1 / 53 |
| fresh | 0 | 0.9818 | 1.0000 | 1 / 26 |
| fresh | 5 | 0.8745 | 0.9973 | 1 / 53 |
| fresh | 10 | 0.8632 | 0.9796 | 1 / 53 |
| fresh | 20 | 0.8532 | 0.9490 | 1 / 53 |
| fresh | 50 | 0.8307 | 0.9329 | 1 / 53 |

##### Public-only scope

<a id="table-h10"></a>

**Table H10. Historical public-only overall ranks.**

| Joint rank | Model | Overall |
|---:|---|---:|
| 1 | Opal v2 | 233.010 |
| 2 | The 9-feature baseline | 232.705 |
| 3 | Singles-ridge | 204.082 |
| 4 | ADD | 202.523 |
| 5 | Geneformer-v2-ridge | 202.329 |
| 6 | UCE-33L-ridge | 202.282 |
| 7 | MID | 201.802 |
| 8 | scGPT-pancancer-ridge | 201.250 |
| 9 | scGPT-human-ridge | 200.944 |
| 10 | GeneCompass-ridge | 200.639 |

<a id="table-h11"></a>

**Table H11. Historical public-only per-track ratios.**

| Track | Measured pairs | Opal v2 MSE / MID | 9-feature baseline MSE / MID | Opal v2 individual rank |
|---|---:|---:|---:|---:|
| dev | 0 | 0.9855 | 0.9728 | 1 / 26 |
| dev | 5 | 0.5227 | 0.6743 | 1 / 53 |
| dev | 10 | 0.4583 | 0.5582 | 1 / 53 |
| dev | 20 | 0.3997 | 0.4801 | 1 / 53 |
| dev | 50 | 0.3561 | 0.4211 | 1 / 53 |
| test | 0 | 1.0000 | 1.0000 | 2 / 26 |
| test | 5 | 0.3681 | 0.2623 | 25 / 53 |
| test | 10 | 0.2434 | 0.2217 | 1 / 53 |
| test | 20 | 0.1693 | 0.1677 | 1 / 53 |
| test | 50 | 0.1418 | 0.1379 | 1 / 53 |
| fresh | 0 | 0.9818 | 1.0000 | 1 / 26 |
| fresh | 5 | 0.8745 | 0.9973 | 1 / 53 |
| fresh | 10 | 0.8632 | 0.9796 | 1 / 53 |
| fresh | 20 | 0.8532 | 0.9490 | 1 / 53 |
| fresh | 50 | 0.8307 | 0.9329 | 1 / 53 |

Opal v2 ranked first on the standard scope’s 3 frozen zero-shot tables and 12 calibrated few-shot tables. On the public-only test lab BURGOLD25, the 9-feature baseline scored lower error at each nonzero budget in the table. Opal v2 placed 25th of 53 at k = 5, and its pooled k = 5–50 score was 0.2154 versus 0.1915 for the 9-feature baseline. At k = 0, frozen MIN reached 0.6741× MID on that lab. SHEN26 pooled k = 5–50 error was 0.8552× MID versus 0.9644× for the baseline. The standard locked test was 0.4717 versus 0.4918.

The Opal-Bench workers peaked at 1,450.15 MiB on the fresh track and 1,473.93 MiB on the standard test track with cohort tables loaded. Inference used 0.01202 s and 0.01039 s CPU per 1,000 pairs, respectively. The 16 development refits took 113.9 s wall time across 6 cores (528.3 s total CPU). These are benchmark-worker measurements.

#### 7. Spent holdouts

The research-box ledger lists 10 spent holdouts. The table shows the public records. The historical look counts, before the December descriptive re-looks, were 4 pre-lock and 24 post-lock locked-test sessions, about 17 SHEN26 looks, and 5 and 4 looks on two other spent holdouts, with additional exploratory training use on the former. Those counts precede the 5 Dec descriptive re-look and the additional 26 Dec public locked-test and SHEN26 look. More than 50 historical hypothesis families reused the same development labs.

<a id="table-h12"></a>

**Table H12. Historical spent-holdout ledger excerpt.**

| # | Holdout | Biological Regime | Cycle Unsealed | Outcome Summary |
|---:|---|---|---|---|
| 2 | `SHEN26` | Human combinatorial screen | Prior | SPENT (Opal-Bench prospective `fresh`) |
| 5 | `GSE290153` | Cohort identity unresolved | Cycle 3 | SPENT (C3 mixed; C8 `0.9805x` clean / `0.9443x` cor10) |
| 6 | `GSE343308` | Human MCF10A + RPE1 DDR | Cycle 4 | SPENT (C4 FAILED `1.061x`, exposed covariance collapse) |
| 7 | `FORD23` | Human 3× TNBC CDK/AR | Cycle 5 | SPENT (C5 passed cor10 `0.9645x`, tied clean `1.0049x`) |
| 8 | `GSE272884` | Primary human CAR-T (3 donors) | Cycle 6 | SPENT (C6 #1/13 clean `0.9532x` & cor10 `0.9160x`, FAILED `k=0 = 1.5632`) |
| 9 | `GSE215347` | Human AML/B-ALL (36,046 pairs) | Cycle 7 | SPENT (C7 recorded `k=0 = 0.9995`, exposed $5\times 5$ vs $8\times 11$ grid) |
| 10 | `GSE154112` | Human OVCAR8 (+LFC) + 3× SH-SY5Y (−LFC) | **Cycle 8** | **SPENT — C8 PASSED ALL 3/3 ONE-SHOT CRITERIA $\to$ PROMOTE** |

---

#### 8. Honest Limitations & Open Problems

1. **`GSE343308` clean gap (`1.0397x`):** The 9-feature baseline had lower clean error on this retrospective holdout. Opal v2 had lower error under 10% corruption (`0.9731x`).
2. **Public-only test loss on `BURGOLD25`.** The 9-feature baseline had lower pooled error. Opal v2 ranked first against the registered methods at k = 10, 20 and 50, a ranking that excludes the separately added 9-feature baseline.
3. **`SLC25` worst dev lab (`1.0121x`):** Solute-carrier transporter screens remain modestly harder than paralog/cancer-essentiality screens for general biological priors.
4. **Feature provenance and runtime.** The [feature inventory](../src/data/ATTRIBUTION.md) records the research box's provenance audit for all 84 features. The research-box footprint of the frozen artifact and the benchmark-worker footprint measure different workloads.

---

##### Retrospective follow-up on low-data calibration

The research log records the unsuccessful and mixed experiments from the release study and later development replays. [Negative findings](../docs/research/negative_findings.md)

We tested a residual correction on six pinned public cancer-cell-line growth studies using the scale-invariant research model at `74dabc3` as the comparator. Each fold held out one whole study. A second panel also removed every target pair from the source studies before fitting. Both models received the same 5, 10, 20 or 50 calibration labels in each draw. The correction used a small forest fitted to source-study residuals and used target calibration labels to adjust the weight of its lower-tail prediction. The six studies informed candidate selection, so these results describe development performance.

<a id="table-h13"></a>

**Table H13. Retrospective held-out-study residual correction.**

| Clean panel | Scale-invariant comparator | Residual correction | Error reduction | Paired whole-study 95% error-ratio interval |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.459977 | 0.447484 | 2.72% | 0.94001–0.99648 |
| Pair-purged | 0.530231 | 0.517374 | 2.42% | 0.94109–0.99679 |

An independent reimplementation reproduced the aggregate scores within `2.8e-16`. The correction won five of six studies on both panels and passed the pooled and five-label noise checks. DEDE20 contributed 67.2% of the standard and 76.9% of the pair-purged improvement on the log-error scale. Excluding DEDE20 reduced the gains to 1.08% and 0.68%. The paired intervals and new draws measure variability within these six reused studies.

**Decision.** Keep the scale-invariant research comparator. The correction missed the 5% clean improvement required on each panel. Error on previously seen pairs rose 0.93%, and the pair-purged error ratio on fresh draws was 0.980012 against a ceiling of 0.98. The forest added 0.79–1.28 MiB, and median time per draw rose from 0.417 to 0.484 ms. [Aggregate replay](../docs/research/residual_correction_replay.json) · [Frozen gate decisions](../docs/research/residual_correction_gates.json)

### 4.2 Norman expression

The task is to predict population-mean expression change for a CRISPRa gene pair in K562. The inputs are measured single-target effects, their sampling scales, and when available the pair support. The first stage uses empirical-Bayes variance shrinkage and an SVD-Wiener filter fitted on the single-target context. Cis-target preservation keeps strong measured on-target activation from being attenuated with weak trans signal. The second stage adds regularized symmetric epistatic dominance and partner suppression to the singles-derived backbone. The third stage predicts residuals with a normalized, multi-view pair kernel over identities, geometry, pair-state, signal-to-noise, and differential-expression views. The nonlinear and emergent-gene components model residual directions that do not lie in the linear singles span. The final floor prevents predictions below physically possible expression relative to control.

The split-half development analysis found incumbent LOCO MSE 0.005245 and a 0.002614 measurement floor. The orthogonal component retained more absolute reducible MSE than the in-subspace component in that decomposition. On strong cis targets the measured double-to-additive ratio was 0.9951, while the incumbent predicted 0.8104. That targeted failure justified shielding measured cis activation. The kernel ablations showed that adding multiple normalized views helped more than imposing global attenuation or smoothing epistasis along a transcriptional graph. The run register records 13 hypotheses and 102 evaluation rows through four rounds, including repeated reference rows. See Appendix A for the individual configurations and their evidence status.

<a id="table-2"></a>

**Table 2. Norman sealed expression results on Opal-Bench.**

| Entrant | Score | All | DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | r all | r DE20 | Parameters | Gzip bytes unless noted | Original symmetry residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Opal-Norman Balanced | 149.392 | 136.642 | 163.331 | 124.53 | 141.53 | 148.02 | 157.06 | 181.60 | 0.8450 | 0.9458 | 20,072 | 38710 | 5.28e-10 |
| Opal-Norman Small | 148.714 | 134.898 | 163.944 | 123.77 | 140.54 | 147.16 | 156.52 | 181.55 | 0.8444 | 0.9458 | 19,752 | 38140 | 2.95e-10 |
| Opal-Norman RankCal | 141.225 | 125.556 | 158.849 | 119.82 | 133.31 | 139.91 | 147.85 | 170.02 | 0.8330 | 0.9448 | 19,857 | 38599 | 1.76e-11 |
| Earlier small incumbent | 147.649 | 136.688 | 159.490 | 124.45 | 140.15 | 146.06 | 155.34 | 177.31 | 0.8451 | 0.9460 | 20,816 | 39927 | 4.44e-16 |
| Earlier rank-calibrated incumbent | 140.571 | 125.694 | 157.209 | 119.74 | 132.75 | 139.26 | 147.41 | 168.21 | 0.8333 | 0.9441 | 20,816 | 39876 | 4.44e-16 |
| Historical Norman expression | 138.564 | 123.885 | 154.983 | 117.99 | 130.58 | 136.81 | 146.30 | 165.65 | 0.8310 | 0.9435 | 23,560 | 44.0 KB as reported | — |
| Blind refit of Opal v1 kernel | 116.434 | — | — | — | — | — | — | — | — | — | — | — | — |

Source: [confirmation, Bench A](../docs/norman/receipts/confirm_results_seed0.json) and dossier Part 1 §4A for historical rows. The original symmetry values precede canonicalization.

Balanced improved overall score and DE20 and led the incumbent at every recorded budget. The incumbent retained a small advantage on the all-gene subscore, 136.688 versus 136.642. Small cleared the score comparison, missed the strict symmetry gate with a residual of `2.95e-10`, and failed the external significance criterion. The early research narrative describes its score comparison as a pass. The locked conjunction requires both score and symmetry.

The locked Balanced implementation could differ by about `5.3e-10` after pair reversal. Near-zero squared distances in a square-root kernel amplified floating-point variation introduced by the order of the operands. Canonical pair ordering made the audit residual exactly `0.0e+00` and agreed exactly on sorted inputs. This is a post-confirmation implementation correction, with the measured scores and original lock retained. [Norman audits](../docs/norman/receipts/audit_results.json)

<a id="table-3"></a>

**Table 3. Norman external comparison on Ahlmann-Eltze Panel B.**

| Entrant | Mean L2 | Vs additive | rΔ | GI residual r | GI top-1% ROC AUC | Paired p vs incumbent | Parameters / gzip bytes unless noted | Fit seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Opal-Norman Balanced | 2.2399 | 0.7789 | 0.9026 | 0.6264 | 0.8801 | 0.000246 | 17,332 / 33,572 | 0.291 |
| Opal-Norman Small | 2.2512 | 0.7828 | 0.9020 | 0.6222 | 0.8784 | 0.191 | 17,012 / 32,970 | 0.274 |
| Opal-Norman RankCal | 2.2621 | 0.7866 | 0.9004 | 0.6203 | 0.8703 | 0.93 | 17,117 / 33,447 | 0.225 |
| Earlier small incumbent | 2.2635 | 0.7871 | 0.9017 | 0.6138 | 0.8719 | — | 18,396 / 35,335 | 0.097 |
| Earlier rank-calibrated incumbent | 2.2767 | 0.7916 | 0.9002 | 0.6133 | 0.8675 | 1 | 18,396 / 35,316 | 0.078 |
| Additive, matched 302 pairs | 2.8759 | 1.0000 | — | 0.0000 | — | — | 0 / — | — |
| Additive, published 310 pairs | 2.7658 | — | 0.892 | — | — | — | 0 / — | — |
| Earlier Norman expression, frontier replay | 2.2978 | 0.7990 | 0.8982 | 0.6017 | 0.8633 | — | 21,060 / 39.4 KB | 0.309 |
| Geneformer (quoted) | 3.4785 | — | 0.773 | — | — | — | — | — |
| GEARS (quoted) | 4.0956 | — | 0.631 | — | — | — | — | — |
| scBERT (quoted) | 4.2793 | — | — | — | — | — | — | — |
| UCE (quoted) | 4.2794 | — | — | — | — | — | — | — |
| scGPT (quoted) | 4.6159 | — | — | — | — | — | — | — |
| scFoundation (quoted) | 4.7216 | — | — | — | — | — | — | — |
| CPA (quoted) | 12.2047 | — | — | — | — | — | — | — |

Sources: [confirmation, Bench B](../docs/norman/receipts/confirm_results_seed0.json); dossier Part 4 §2A for quoted models and the earlier frontier replay.

Panel B evaluated 302 pairs and 1,000 genes on the natural-log scale. Balanced won 57.9% of pairs against the incumbent with paired Wilcoxon `p = 2.46e-4`, GI residual correlation 0.6264, and top-1% GI AUC 0.8801. Its fit took 0.291 s with 17,332 parameters and a 32.8 KB gzip footprint. The 20,072 parameters and 37.8 KB in Table 2 describe the separate Opal-Bench fit. The individual L2 results for the seven external learned comparators come from the published comparison transcribed in dossier Part 4 §2A. Its range is 3.4785–12.2047. The reported 32–70 GB GPU-memory range covers the group, and individual memory measurements are unavailable in this record.

<a id="table-4"></a>

**Table 4. PerturBench and Systema metrics by split generator and gene panel.**

| Protocol | Entrant | Cosine | CosRank | RMSE | RMSE Rank | DEG@20 | Pearson Δ all | Pearson Δ DE20 | Centroid accuracy | Norm ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exact default_rng, HVG-5000 | Additive | 0.8381 | 0.0058 | 0.07745 | 0.0143 | 0.6758 | 0.7511 | 0.9216 | 0.9857 | 1.1225 |
| Exact default_rng, HVG-5000 | Opal-Norman Balanced | 0.8608 | 0.0136 | 0.06395 | 0.0189 | 0.7120 | 0.7974 | 0.9393 | 0.9811 | 0.9444 |
| Exact default_rng, HVG-5000 | Opal-Norman RankCal | 0.8541 | 0.0112 | 0.06557 | 0.0150 | 0.7109 | 0.7897 | 0.9401 | 0.9850 | 0.9729 |
| Exact default_rng, HVG-5000 | Earlier small incumbent | 0.8611 | 0.0117 | 0.06419 | 0.0196 | 0.7126 | 0.7954 | 0.9390 | 0.9804 | 0.9381 |
| RandomState, HVG-5000 | Additive | 0.8394 | 0.0073 | 0.07704 | 0.0134 | 0.6828 | 0.7516 | 0.9265 | 0.9866 | 1.1392 |
| RandomState, HVG-5000 | Opal-Norman Balanced | 0.8628 | 0.0136 | 0.06303 | 0.0122 | 0.7217 | 0.7979 | 0.9418 | 0.9878 | 0.9689 |
| RandomState, HVG-5000 | Opal-Norman Small | 0.8619 | 0.0139 | 0.06331 | 0.0121 | 0.7165 | 0.7968 | 0.9416 | 0.9879 | 0.9707 |
| RandomState, HVG-5000 | Opal-Norman RankCal | 0.8560 | 0.0110 | 0.06488 | 0.0106 | 0.7167 | 0.7904 | 0.9424 | 0.9894 | 0.9950 |
| RandomState, HVG-5000 | Earlier small incumbent | 0.8626 | 0.0109 | 0.06321 | 0.0133 | 0.7152 | 0.7965 | 0.9413 | 0.9867 | 0.9598 |
| RandomState, HVG-5000 | Earlier rank-calibrated incumbent | 0.8570 | 0.0095 | 0.06505 | 0.0103 | 0.7178 | 0.7892 | 0.9419 | 0.9897 | 1.0011 |
| RandomState, all 10,623 genes | Additive | 0.8056 | 0.0096 | 0.05996 | 0.0168 | 0.6827 | 0.7116 | 0.9265 | 0.9832 | 1.1313 |
| RandomState, all 10,623 genes | Opal-Norman Balanced | 0.8360 | 0.0161 | 0.04914 | 0.0170 | 0.7214 | 0.7646 | 0.9418 | 0.9830 | 0.9458 |
| RandomState, all 10,623 genes | Opal-Norman Small | 0.8350 | 0.0162 | 0.04933 | 0.0168 | 0.7167 | 0.7636 | 0.9416 | 0.9832 | 0.9472 |
| RandomState, all 10,623 genes | Opal-Norman RankCal | 0.8254 | 0.0135 | 0.05102 | 0.0146 | 0.7168 | 0.7524 | 0.9424 | 0.9854 | 0.9810 |
| RandomState, all 10,623 genes | Earlier small incumbent | 0.8355 | 0.0136 | 0.04928 | 0.0182 | 0.7151 | 0.7630 | 0.9412 | 0.9818 | 0.9365 |
| RandomState, all 10,623 genes | Earlier rank-calibrated incumbent | 0.8265 | 0.0119 | 0.05112 | 0.0146 | 0.7178 | 0.7514 | 0.9419 | 0.9854 | 0.9866 |
| Published comparison | LA (quoted) | 0.79 | 0.005 | — | — | — | — | — | — | — |

Sources: [exact split audit](../docs/norman/receipts/audit_results.json) and [RandomState confirmation](../docs/norman/receipts/confirm_results_seed0.json). Published LA values are quoted from dossier Part 1 §4C.

Balanced had lower RMSE, lower RMSE Rank, and better Systema Pearson Δ, but cosine logFC 0.8608 missed the locked incumbent threshold of 0.8611. CosRank worsened to 0.0136 from 0.0117, and the simple additive predictor scored 0.0058 on that measure. RankCal’s development-only mean subtraction reached 0.0071 on inner CV but produced 0.0110 in the RandomState confirmation and 0.0112 in the exact `default_rng` audit, missing the locked 0.0058 gate. This loss is consistent with excessive shrinkage toward a shared response direction. It survives the favorable scores on other metrics. [Norman confirmation](../docs/norman/receipts/confirm_results_seed0.json) · [Research record](../docs/norman/RESEARCH_RECORD.md)

### 4.3 Yeast SGA growth matrix

Yeast plate fitness uses a multiplicative null. The models evaluate digenic rows from Kuzmin et al. (2018) with the original assay roles. The main G2-A comparison holds out observed strain pairs. The strict replay groups reciprocal ORF pairs together to prevent a training measurement from revealing the opposite direction of a test interaction. G2-B holds out whole query strains. A further audit partitions those queries by whether the ORF also exists in the array library. G1 evaluates transfer from human screen priors at limited yeast calibration budgets.

CoComplex fits a symmetric spline correction and empirical-Bayes strain terms. It uses partial row and column variance balancing (`gamma = 0.40`) and a Wiener-like spectral shrinker `s^3 / (s^2 + lambda^2)`, with `lambda = 1.55` in the selected fit. A dual-sided, sharpened correlation of residual profiles captures local co-complex structure. Compact-r64 and Tiny-r32 distill the fitted interaction matrix into quantized factors. ColdStart-PPI uses the separate STRING prior with direct network features and multihop query similarity to propagate residuals only from observed queries. Its 1,209-parameter head and the residual bank are distinct resource costs. The archived receipt records 2,667 and 219,312 gzip bytes for the parametric and full model representations, respectively. Its network inputs are separate.

<a id="table-5"></a>

**Table 5. Yeast G2-A unseen-pair results with no external prior.**

| Model | Source | RMSE (↓) | Idx vs Mult (↑) | Fitness r (↑) | GI r (↑) | GI ρ (↑) | Neg-GI AUROC (↑) | Neg-GI AUPR (↑) | Footprint (gz) | CPU Fit / Pred |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Multiplicative` | Prior baseline | 0.06292 | 100.00 | 0.9135 | 0.0000 | 0.0000 | 0.5000 | 0.0226 | 0 B | — |
| `Singles-Ridge` | Prior baseline | 0.06260 | 101.03 | 0.9135 | 0.0451 | 0.0109 | 0.7534 | 0.0690 | <1 KB | 0.04 s / 0.8 ms |
| `RandomForest` (100 trees) | Prior Stage 2a | 0.05841 | 116.05 | 0.9252 | 0.4117 | 0.2408 | 0.8241 | 0.2512 | 417,552 nodes, **10.9 MB** | 16.28 s / 136.8 ms |
| `HistGradientBoosting` (300 iters) | Prior Stage 2a | 0.05719 | 121.06 | 0.9284 | 0.4162 | 0.2530 | 0.7863 | 0.2466 | 18,300 nodes, **533.3 KB** | 4.03 s / 243.5 ms |
| `Earlier Aniso-r16` | Prior Stage 2b | 0.05544 ± 0.00047 | 128.82 | 0.9329 | 0.4697 | 0.3085 | 0.8259 | 0.3024 | 26,234p, **48.7 KB** | 1.58 s / 30.0 ms |
| `Earlier Aniso-r32` | Prior champion (re-run) | 0.05376 ± 0.00048 | 137.00 | 0.9370 | 0.5145 | 0.3479 | 0.8502 | 0.3440 | 50,906p, **93.7 KB** | 2.07 s / 26.8 ms |
| **`Opal-Growth Tiny-r32`** | **New (H-A3)** | **0.05250 ± 0.00043** | **143.61** | **0.9400** | **0.5501** | **0.3859** | **0.8622** | **0.3786** | 50,970p, **44.0 KB** | **1.19 s** |
| **`Opal-Growth Compact-r64`** | **New (H-A2)** | **0.05102 ± 0.00045** | **152.11** | **0.9434** | **0.5826** | **0.4248** | **0.8782** | **0.4102** | 100,378p, **85.0 KB** | **1.20 s** |
| `Opal-Growth r128` | New (Pareto) | 0.05027 ± 0.00049 | 156.68 | 0.9451 | 0.5973 | 0.4450 | 0.8848 | 0.4239 | 199,194p, **168.9 KB** | 1.20 s |
| **`Opal-Growth Full`** | **New Champion (H-A1)** | **0.05005 ± 0.00051** | **158.08** | **0.9456** | **0.6019** | **0.4513** | **0.8861** | **0.4270** | 427,904p, **245.4 KB** | **1.19 s** |

Source: dossier Part 2 and the [sealed Growth receipt](../docs/growth/receipts/results_growth_v3_frontier.json).

The full estimator reached 0.05005 ± 0.00051 RMSE, index 158.08, GI Pearson 0.6019, AUROC 0.8861 and AUPR 0.4270. It fit in 1.19 s with a 245.4 KB benchmark gzip footprint and exact symmetry. The observed reciprocal experimental correlation was 0.5592 on 8,814 unordered ORF pairs. Model-to-label correlation and reciprocal measurement agreement are different estimands. The comparison motivates studying noise reduction but cannot establish that the predictor beats its assay’s measurement ceiling. Under strict grouping the full model reached 0.05046 RMSE and GI Pearson 0.5930 against 0.05411 and 0.5054 for Aniso-r32. Shuffled training residuals gave near-null predictions. That sanity check does not exclude every structural leak.

<a id="table-6"></a>

**Table 6. Yeast G2-B unseen-query results with prior scope.**

| Model | Prior Source | RMSE (↓) | Idx vs Mult (↑) | GI r (↑) | GI ρ (↑) | Neg-GI AUROC (↑) | Neg-GI AUPR (↑) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Multiplicative` | None | 0.06284 | 100.00 | 0.0000 | 0.0000 | 0.5000 | 0.0227 |
| `Aniso without external priors` | None (old ceiling) | 0.06236 ± 0.00357 | 101.56 | 0.0906 | 0.0579 | 0.6931 | 0.0531 |
| **`Opal-Growth ColdStart-PPI`** | **MIT DANGO STRING v9.1 (2013)** | **0.05949 ± 0.00326** | **111.58** | **0.3129** | **0.1456** | **0.8026** | **0.2073** |

Source: dossier Part 2 and the [sealed Growth receipt](../docs/growth/receipts/results_growth_v3_frontier.json).

For the 219 query ORFs absent from the array library, ColdStart-PPI reached RMSE 0.05300, GI Pearson 0.2366, AUROC 0.7814 and AUPR 0.1331. For the 137 overlapping ORFs the corresponding values were 0.06807, 0.3734, 0.8143 and 0.2711. The STRING release predates the Kuzmin paper. That timing protects against learning directly from the later study through the named prior and does not establish independence from all biological knowledge shared between datasets.

<a id="table-7"></a>

**Table 7. G1 human-to-yeast transfer and the literal zero-shot threshold.**

| Budget | Earlier transfer RMSE | Assay-scale transfer RMSE | Locked gate | Outcome |
| --- | --- | --- | --- | --- |
| k=0 | 0.06562 | 0.06292385749939415 | ≤ 0.06292 | **Fail** |
| k=20 | 0.06934 ± 0.00931 | 0.06321 ± 0.00046 | < 0.06400, SD < 0.001 | Pass |
| k=100 | 0.06507 ± 0.00159 | 0.06331 ± 0.00077 | < 0.06360 | Pass |
| k=500 | 0.06512 | 0.06291 ± 0.00024 | ≤ 0.06292 | Pass |

Sources: dossier Part 2 §4, the [G1 receipt](../docs/growth/receipts/results_growth_v3_frontier.json), and [locked gates](../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.md).

The transferred human model combined an unsuitable scale, MID at zero shot, near-collinear residual predictions at small calibration budgets, and insufficient gene-level shrinkage at larger budgets. The corrected multiplicative anchor with a tight Bayesian calibration reduced error at each recorded budget. The literal zero-shot result `0.06292385749939415` still exceeds the locked `0.06292` limit. The disposition is **reject**. The dossier’s rounded executive table labels it a pass, which does not follow the preregistered inequality.

In fold-zero stress tests, the full estimator lost to Aniso-r32 at label noise 0.05 (0.05906 vs 0.05687), at noise 0.10 (0.08849 vs 0.06969), and with 10% of the training rows (0.06374 vs 0.06311). A data-adaptive Marchenko–Pastur edge remains an unconfirmed proposal. Development weighting by colony SD suppressed signal from strong negative interactions, full row and column normalization hurt RMSE and AUPR, PSD PPR-KRR lost to localized propagation, and sick-mutant scaling lost once combined with the Wiener model.

The earlier implementation kept the last residual for a repeated strain pair. Canonical accumulation now averages within each cell. Permuting a synthetic screen with repeats changed predictions by roughly 6% before the fix and `5.6e-16` after it. The pinned Kuzmin screen contains 407,046 distinct assay strain pairs, so the duplicate handling does not change its fits. Across three G2-A variants and ColdStart-PPI, all 20 replayed fold RMSE values agreed with the sealed confirmations within `7e-18`. The full-data G2-A release checkpoints have a different fit scope. [Growth confirmation](../docs/growth/receipts/results_growth_v3_frontier.json) · [Growth release manifest](../release-assets/growth/manifest.json)

### 4.4 Chemical combinations

The NCI-ALMANAC / comboFM analysis predicts percent growth for two drugs at measured concentrations in a specified cell line. The pinned preprocessed panel contains 362,754 entries, 50 drugs, 617 drug pairs, and 60 cell lines. The assay’s expected growth provides the offset. Primary holds out grouped dose matrices using `GroupKFold` on matrix ID, Balanced uses a separate deterministic matrix split, and C groups by unordered drug pair. There is no chemical viability component in the Opal-Bench geometric mean.

The Frontier sequence started with a raw drug–cell residual table. Its cold-pair score was encouraging, but the grouped known-pair task failed the null. Damping the Jacobi update reduced instability without solving confounding between drug–cell and drug-pair effects. The low-rank drug interaction head compressed Stage 2 while still missing the incumbent on key splits. A shrinkage spline learned dose dependence per observed pair and displaced those residual blocks. The final model combines a shared ridge over growth and log-dose spline features with mono-therapy latent features and shrinkage terms, a regularized low-rank drug-pair correction, and a small per-observed-pair spline. In C, an unseen pair has no learned pair-specific spline. See Appendix A for the earlier split-specific rows and their baselines.

<a id="table-8"></a>

**Table 8. Chemical combinations accuracy, symmetry and inference resources by split.**

| Split & Model | RMSE (↓) | Pearson r (↑) | Spearman ρ (↑) | Synergy r (↑) | Symmetry Err | Params / Gzip | Fit / Pred (Win) | Pred (Linux Box) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Scen B Primary (`GroupKFold(mat_id)`)** | | | | | | | | |
| `nci_expectedgrowth` (null) | 10.584 ± 0.480 | 0.9752 | 0.9470 | 0.0000 | 0.0 | 0p / 0 B | — | — |
| `RandomForest` (Bench 3) | 9.221 ± 0.455 | 0.9807 | 0.9531 | 0.4895 | — | ~4.2 MB | — | 200.5 ms |
| `HistGradientBoosting` (Bench 3) | 8.932 ± 0.481 | 0.9819 | 0.9557 | 0.5263 | — | ~351 KB | — | 1.13 s |
| Opal-Chem reference | **8.912 ± 0.467** | **0.9821** | **0.9560** | 0.5317 | 2.8e-14 | 12,527p / 25.4 KB | 5.20 s / 543.4 ms | 639.3 ms |
| **Opal-Chem fast (H1)** | **8.912 ± 0.467** | **0.9821** | **0.9560** | 0.5317 | 2.8e-14 | 12,527p / **25.4 KB** | 5.20 s / **53.2 ms** | **39.5 ms** |
| Surface-Lite (H2) | 8.923 ± 0.485 | 0.9820 | 0.9548 | 0.5373 | 2.8e-14 | 33,834p / 66.3 KB | 67.47 s / 237.0 ms | 120.6 ms (f0) |
| Surface (H3) | 8.920 ± 0.483 | 0.9820 | 0.9549 | **0.5401** | 4.3e-14 | 80,546p / 143.7 KB | 94.19 s / 476.7 ms | 207.0 ms (f0) |
| **Scen B Balanced (SHA-256 Unseen Matrix)** | | | | | | | | |
| `RandomForest` (Stage 3d) | 9.102 ± 0.095 | 0.9814 | 0.9548 | 0.5101 | — | 165,610 nodes / 4.16 MB | — | 59.4 ms |
| `HistGradientBoosting` (Stage 3d) | 8.677 ± 0.070 | 0.9831 | 0.9572 | 0.5677 | — | 9,150 nodes / 351.0 KB | — | 122.3 ms |
| Opal-Chem reference | 8.531 ± 0.087 | 0.9837 | 0.9592 | 0.5804 | 2.8e-14 | 12,527p / 25.3 KB | 5.41 s / 570.9 ms | 591.6 ms |
| **Opal-Chem fast (H1)** | 8.531 ± 0.087 | 0.9837 | 0.9592 | 0.5804 | 2.8e-14 | 12,527p / **25.3 KB** | 5.41 s / **50.1 ms** | **39.9 ms** |
| **Surface-Lite (H2)** | **8.214 ± 0.081** | 0.9849 | 0.9608 | 0.6208 | 4.3e-14 | 33,834p / **66.8 KB** | 67.26 s / 226.5 ms | 155.5 ms (f0) |
| **Surface (H3)** | **8.132 ± 0.086** | **0.9852** | **0.9615** | **0.6306** | 4.3e-14 | 80,546p / **145.6 KB** | 93.53 s / 474.0 ms | 275.7 ms (f0) |
| **Scen C (Unseen Drug Pair, `GroupKFold(pair_id)`)** | | | | | | | | |
| `nci_expectedgrowth` (null) | 10.583 ± 0.501 | 0.9756 | 0.9470 | 0.0000 | 0.0 | 0p / 0 B | — | — |
| `RandomForest` (Bench 3) | 9.839 ± 0.540 | 0.9783 | — | 0.3484 | — | ~4.2 MB | — | — |
| `HistGradientBoosting` (Bench 3) | 9.683 ± 0.465 | 0.9790 | — | 0.3827 | — | ~351 KB | — | — |
| Opal-Chem reference | 9.612 ± 0.537 | 0.9793 | 0.9532 | 0.3979 | 2.8e-14 | 10,559p / 21.8 KB | 5.32 s / 536.0 ms | 620.5 ms |
| Earlier raw drug–cell model (prev Scen C best) | 9.570 | 0.9795 | 0.9533 | 0.4122 | — | 12,907p / 25.5 KB | — | — |
| **Opal-Chem fast (H1)** | 9.612 ± 0.537 | 0.9793 | 0.9532 | 0.3979 | 2.8e-14 | 10,559p / **21.8 KB** | 5.32 s / **39.2 ms** | **30.5 ms** |
| **Surface-Lite (H2)** | **9.296 ± 0.548** | 0.9806 | 0.9551 | 0.4614 | 4.3e-14 | 31,866p / **63.5 KB** | 67.18 s / 200.6 ms | 105.6 ms (f0) |
| **Surface (H3)** | **9.235 ± 0.548** | **0.9809** | **0.9554** | **0.4725** | 2.8e-14 | 76,610p / **138.1 KB** | 93.69 s / 439.8 ms | 189.0 ms (f0) |

Source: dossier Part 3 §3, [sealed Windows receipt](../docs/chem/receipts/results_chem_v5_surface.json), and [Linux audit](../docs/chem/receipts/bitexact_seed0.json). Rows marked f0 use one fold for the timing.

The fast path folds weights into lookup arrays, reuses the same stage-one features as the reference, and avoids materializing the dense feature blocks. The maximum difference across sealed comparisons was `1.71e-13`–`1.85e-13`. Pair swap symmetry peaked at `2.8e-14` for the champion in the sealed Windows receipt and `5.68e-14` in the Linux audit. For Balanced, Primary, then C, Windows runtime changed from 570.9 / 543.4 / 536.0 ms to 50.1 / 53.2 / 39.2 ms per 72,500 rows. Linux changed from 591.6 / 639.3 / 620.5 ms to 39.9 / 39.5 / 30.5 ms. The Balanced RandomForest and HistGradientBoosting runs took 59.4 ms and 122.3 ms with footprints of 4.16 MB and 351 KB. Those are protocol-specific CPU measurements. The shipped float64 checkpoint differs from its reference path by `1.99e-13` and occupies 111,956 bytes. The compressed 25.3–25.4 KB benchmark representation uses float16, and gzip sizes vary by compressor build.

Surface and Surface-Lite both reduced RMSE on Balanced and C and increased Balanced synergy correlation. Primary rose to 8.920 ± 0.483 and 8.923 ± 0.485 respectively, against 8.912 ± 0.467 for the spline. Their locked improvement thresholds were below 8.712 and below 8.812 respectively. Lite also missed the Windows runtime gate. Their all-split gate failed. Fold grouping left twelve poorly represented lines per fold: 82.4–82.9% of test rows fell in lines with fewer than 2,000 training rows, 7.4–19.4% had unobserved drug–cell pairings, and the median drug–cell count was 15 versus about 200 on Balanced. During joint block-coordinate fitting the surface can absorb main effects that training-starved lines then lack.

An inner-development remedy uses a lean seven-feature cell block with `lam_c = 250`, two first-stage coordinate passes, and a post-residual drug–cell surface with zero-mean cell centering. The Primary mimic moved from 8.4720 to 8.3613 while Balanced was 8.3322 and C was 8.9014. This is **development-only and unconfirmed on the sealed splits**. Column-centered multi-view monotherapy SVD and a four-pass fit also failed to generalize across the development splits. At 0.5 log-unit dose jitter, Lite led the compared splines at 8.765 while the full surface degraded to 8.874. [Chemical record](../docs/chem/RESEARCH_RECORD.md) · [Sealed receipt](../docs/chem/receipts/results_chem_v5_surface.json)

### 4.5 EmeraldBay chemical expression

EmeraldBay uses matched vehicle and single-drug expression to predict a population-mean gene-response vector for a two-compound treatment. The vehicle-selected main panel contains 1,024 genes. Track A holds out cell-line contexts and evaluates few-shot recovery. Tracks B, C, and D distinguish unseen combinations, unseen drugs, and unseen doses. The historical model separates a denoised symmetric singles backbone from a compact synergy residual with its own basis. Drug and dose gating limits the residual outside support and the few-shot affine update adjusts the residual prediction. A shared basis underfit synergy, and wide gates allowed residuals to fire too often on unseen drugs.

<a id="table-9"></a>

**Table 9. EmeraldBay original sealed entrants at the frozen resource scope.**

| Rank | Entrant | Score | A(k=0) | A(k=2) | A(k=5) | A(k=10) | B (combo) | C (drug) | D (dose) | Top-50 DE MSE | Pearson r | Params | Gzipped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Opal v2 EmeraldBay** | **458.64** | **0.2278** | **0.2242** | **0.2160** | **0.2049** | **0.4202** | **0.4300** | **0.4096** | **0.0807** | **0.7267** | **70,140** | **125.2 KB** |
| 2 | `CPA_STYLE` | 361.88 | 0.2979 | 0.2847 | 0.2677 | 0.2568 | 0.5743 | 0.6470 | 0.4911 | 0.1375 | 0.5984 | 51,744 | 188.2 KB |
| 3 | `SINGLES_RIDGE` | 251.04 | 0.3942 | 0.4058 | 0.3988 | 0.3947 | 0.4531 | 0.4750 | 0.4116 | 0.1978 | 0.4025 | 3,072 | 11.2 KB |
| 4 | `DEEPCE_MULTIDCP_STYLE` | 247.08 | 0.4243 | 0.4124 | 0.3983 | 0.3849 | 0.8350 | 0.8969 | 0.7079 | 0.0808 | 0.5929 | 61,528 | 221.8 KB |
| 5 | `CHEMCPA_STYLE` | 244.09 | 0.4281 | 0.4173 | 0.4040 | 0.3904 | 0.7126 | 0.7347 | 0.6330 | 0.0904 | 0.5657 | 39,192 | 140.6 KB |
| 6 | `COMBOSC_STYLE` | 236.58 | 0.4428 | 0.4304 | 0.4165 | 0.4022 | 0.7112 | 0.7502 | 0.5811 | 0.1014 | 0.5372 | 35,872 | 130.3 KB |
| 7 | `LOEWE_EXPR` | 232.98 | 0.4328 | 0.4352 | 0.4280 | 0.4209 | 0.4355 | 0.4364 | 0.4314 | 0.2720 | 0.2620 | 2 | 0.0 KB |
| 8 | `OPAL_V1_EMERALDBAY` | 231.14 | 0.4339 | 0.4367 | 0.4343 | 0.4257 | 0.7328 | 0.7981 | 0.7227 | 0.1092 | 0.5404 | 1,864,704 | 6756.0 KB |
| 9 | `ZERO` | 208.31 | 0.4836 | 0.4886 | 0.4781 | 0.4702 | 0.4836 | 0.4836 | 0.4956 | 0.3141 | 0.0000 | 0 | 0.0 KB |
| 10 | `MID` | 200.14 | 0.5031 | 0.5033 | 0.4994 | 0.4929 | 0.5031 | 0.5031 | 0.5038 | 0.2671 | 0.2665 | 0 | 0.0 KB |
| 11 | `MAX_ABS` | 124.40 | 0.8055 | 0.8066 | 0.8024 | 0.8010 | 0.8055 | 0.8055 | 0.8003 | 0.3554 | 0.2405 | 0 | 0.0 KB |
| 12 | `BLISS_EXPR` | 101.13 | 0.9911 | 0.9887 | 0.9894 | 0.9860 | 1.0128 | 1.0144 | 0.9489 | 0.4319 | 0.2593 | 1 | 0.0 KB |
| 13 | `ADD` | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4092 | 0.2665 | 0 | 0.0 KB |

Source: [EmeraldBay sealed receipts](../docs/emeraldbay/receipts) and the original model card’s frozen entrant summary.

The corrected sealed score was 458.64, and all four registered gates passed on 12 cell lines. DEV CV scored 430.63. The secondary 2,048-gene sealed check reached 411.38. The weak ADD anchor scored 100 by construction; ZERO scored 208.31 because addition propagates noisy single-drug estimates. CPA Style reached 361.88 and supplies a stronger practical comparison. In the corrected champion row, A at zero shot was 0.2278 relative to ADD, with B, C, and D ratios 0.4202, 0.4300, and 0.4096. The separate fitted export count is 70,140 and the complete fitted footprint is 82,105. The later research successor under a different registration scored 474.578. That result is not the shipped model or a new independent holdout. [Model and gates](../docs/emeraldbay/MODEL_CARD.md) · [Development and correction record](../docs/emeraldbay/RESEARCH_RECORD.md)

The promotion rules require an A zero-shot ratio at most 0.900 with the upper confidence bound below 1.000 and improvement over the named baselines, preservation of top-50 differential expression and Pearson delta, generalization on B/C/D, and the single-thread resource and symmetry contract. The historical serialized export uses the frozen Track A scope. Peak RAM was 459.46 MB and inference was 0.118 ms per pair in the historical receipt. The mean population response and measured expression-matched contexts delimit its interpretation. A secondary panel, dose extrapolation within the assay, and a bootstrap across cell lines do not establish single-cell, new-platform, or clinical validity. [Benchmark registration](../tools/emeraldbay/PREREGISTRATION_BENCH.json) · [Corrected sealed receipt](../docs/emeraldbay/receipts/OPAL_V2_EMERALDBAY__sealed.json)

## 5. Opal-Bench combined and per-track leaderboards

The retrospective composite is `(growth * norman-expression * emeraldbay-chem)**(1/3)`, an equally weighted geometric mean of positive component scores. It was registered at 13:13 IST on 31 December 2026, after the component scores were observed. The registration timestamp in Table 1 is more precise. Component protocols differ, and the overall result is a descriptive point rank. The current board leaves out the historical Opal v2 growth, Norman Balanced, and EmeraldBay champion rows. It would be invalid to combine their earlier results into an invented current-board rank. Tables 10–15 reproduce the supplied benchmark snapshot at commit `0d9a995`.

<a id="table-10"></a>

**Table 10. Combined descriptive leaderboard, all eligible entrants.**

| Rank | Entrant | growth | norman-expression | emeraldbay-chem | Combined | Growth protocol | Qualification |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | Singles-ridge | 127.593 | 112.943 | 251.036 | **153.511** | sealed blind | grandfathered_baseline |
| 2 | Opal v1 | 127.803 | 116.434 | 231.138 | **150.949** | sealed blind | grandfathered_baseline |
| 3 | LOEWE_EXPR | 139.567 | 104.875 | 232.985 | **150.520** | sealed blind | below_prospective_floor |
| 4 | CPA_STYLE | 135.078 | 63.274 | 361.877 | **145.699** | sealed blind | below_prospective_floor |
| 5 | PCA_LINEAR_RIDGE | 126.283 | 98.539 | 216.489 | **139.143** | sealed blind | below_prospective_floor |
| 6 | CPA_BIOLORD_CPU | 125.627 | 105.415 | 199.617 | **138.270** | sealed blind | below_emeraldbay_floor |
| 7 | COMBOSC_STYLE | 127.598 | 86.487 | 236.577 | **137.697** | sealed blind | below_prospective_floor |
| 8 | GEARS_LITE_CPU | 124.633 | 108.338 | 185.362 | **135.772** | sealed blind | below_emeraldbay_floor |
| 9 | SCLAMBDA_LATENT_CPU | 127.604 | 88.112 | 206.122 | **132.335** | sealed blind | below_emeraldbay_floor |
| 10 | FS_LIN5_LAM | 113.822 | 72.214 | 267.930 | **130.104** | sealed blind | below_prospective_floor |
| 11 | MID | 136.040 | 67.039 | 200.141 | **122.211** | sealed blind | below_emeraldbay_floor |
| 12 | MAX_ABS | 111.128 | 98.558 | 124.399 | **110.861** | sealed blind | below_emeraldbay_floor |
| 13 | ADD | 132.716 | 100.000 | 100.000 | **109.894** | sealed blind | below_emeraldbay_floor |
| 14 | BLISS_EXPR | 115.330 | 93.400 | 101.132 | **102.895** | sealed blind | below_emeraldbay_floor |
| 15 | MIN | 124.416 | 36.757 | 163.902 | **90.838** | sealed blind | below_emeraldbay_floor |
| 16 | TRAIN_MEAN | 13.586 | 29.199 | 230.172 | **45.030** | sealed blind | below_prospective_floor |
| 17 | ZERO | 7.288 | 21.613 | 208.307 | **32.014** | sealed blind | below_emeraldbay_floor |

<a id="table-11"></a>

**Table 11. Modality-ineligible entrants.**

| Rank | Entrant | growth | norman-expression | emeraldbay-chem | Combined | Reason |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| — | CHEMCPA_STYLE | — | — | 244.089 | — | Modality-ineligible (chem-only): requires RDKit small-molecule chemical fingerprints (SMILES) and Hill drug doses, which do not exist on CRISPR gene-perturbation tracks (growth, norman-expression). Zeroing those inputs would collapse it into PCA_LINEAR_RIDGE. |
| — | DEEPCE_MULTIDCP_STYLE | — | — | 247.082 | — | Modality-ineligible (chem-only): requires RDKit small-molecule chemical fingerprints (SMILES) gated against multi-cell-line basal context expression, which do not exist on growth or single-context K562 norman-expression. |

The growth component uses the 96,978-pair gene-purged refit, with 184,951 held-out pairs from four screens and no lab, gene, or pair-key overlap. The architecture had seen those screens during development in the historical `clean16` pool. The board describes the weight refit as blind, with architecture exposure. In addition, cross-track completions on 1 January 2027 used already spent datasets. They are monitoring runs, even where the table keeps the original “sealed blind” field for its growth protocol. Expression entrants evaluated on growth are scalar adaptations of their native methods. Some latent models collapse to rank-one features of two single-gene values, and GEARS Lite loses its coexpression graph because the held-out genes are disjoint from training.

Qualification is separate from score rank. Under the recorded benchmark policy, EmeraldBay must strictly exceed ZERO at the unrounded score with positive Pearson delta at A zero shot. Prospective entries also have to beat zero-shot MID on growth and ADD on every Norman subscore. Some higher-rank rows do not qualify, and missing modality inputs are never imputed. [Combined board](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/combined_leaderboard.md)

<a id="table-12"></a>

**Table 12. Growth gene-disjoint refit leaderboard.**

| Rank | Entrant | Growth Score ↑ | Adapted GM ↓ | k=0 ↓ | k=5 ↓ | k=10 ↓ | k=20 ↓ | k=50 ↓ | Params | Gzip KB | Train CPU s | Score CPU s | Peak RAM (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | LOEWE_EXPR | 139.567 | 0.7165 | 0.9996 | 0.9167 | 0.7775 | 0.6450 | 0.5733 | 8 | 0.1 | 0.02 | 2.69 | 59.7 |
| 2 | MID | 136.040 | 0.7351 | 1.0000 | 0.9467 | 0.8074 | 0.6602 | 0.5785 | 6 | 0.0 | 0.00 | 2.53 | 37.9 |
| 3 | CPA_STYLE | 135.078 | 0.7403 | 1.8094 | 1.0107 | 0.7841 | 0.6561 | 0.5777 | 8 | 0.1 | 0.02 | 4.00 | 59.7 |
| 4 | ADD | 132.716 | 0.7535 | 1.3654 | 1.0644 | 0.7935 | 0.6602 | 0.5781 | 6 | 0.0 | 0.00 | 2.36 | 37.9 |
| 5 | OPAL_V1_GROWTH | 127.803 | 0.7825 | 2.7786 | 1.1983 | 0.8156 | 0.6622 | 0.5792 | 16 | 0.2 | 0.02 | 3.02 | 40.2 |
| 6 | SCLAMBDA_LATENT_CPU | 127.604 | 0.7837 | 2.8050 | 1.2041 | 0.8166 | 0.6623 | 0.5792 | 10 | 0.1 | 0.02 | 4.33 | 59.7 |
| 7 | COMBOSC_STYLE | 127.598 | 0.7837 | 2.8063 | 1.2042 | 0.8166 | 0.6623 | 0.5792 | 10 | 0.1 | 0.02 | 4.36 | 59.7 |
| 8 | SINGLES_RIDGE | 127.593 | 0.7837 | 2.8077 | 1.2044 | 0.8166 | 0.6623 | 0.5792 | 12 | 0.1 | 0.02 | 3.25 | 40.2 |
| 9 | PCA_LINEAR_RIDGE | 126.283 | 0.7919 | 3.0225 | 1.2444 | 0.8233 | 0.6627 | 0.5791 | 9 | 0.1 | 0.00 | 2.52 | 59.7 |
| 10 | CPA_BIOLORD_CPU | 125.627 | 0.7960 | 3.1535 | 1.2553 | 0.8275 | 0.6666 | 0.5798 | 12 | 0.1 | 0.02 | 4.94 | 59.7 |
| 11 | GEARS_LITE_CPU | 124.633 | 0.8024 | 3.3250 | 1.2948 | 0.8321 | 0.6642 | 0.5792 | 136 | 1.3 | 19.42 | 20.84 | 118.0 |
| 12 | MIN | 124.416 | 0.8038 | 1.5802 | 1.1354 | 0.9041 | 0.6938 | 0.5860 | 6 | 0.0 | 0.00 | 2.27 | 37.9 |
| 13 | BLISS_EXPR | 115.330 | 0.8671 | 2.1807 | 1.3603 | 0.9138 | 0.7386 | 0.6156 | 7 | 0.0 | 0.00 | 2.69 | 59.7 |
| 14 | FS_LIN5_LAM | 113.822 | 0.8786 | 1.0000 | 1.5778 | 0.9295 | 0.6949 | 0.5846 | 6 | 0.0 | 0.00 | 2.17 | 37.9 |
| 15 | MAX_ABS | 111.128 | 0.8999 | 1.3717 | 1.1913 | 0.9975 | 0.7839 | 0.7039 | 6 | 0.0 | 0.00 | 2.48 | 40.2 |
| 16 | TRAIN_MEAN | 13.586 | 7.3605 | 30.7636 | 7.8657 | 7.4878 | 7.1877 | 6.9336 | 1 | 0.0 | 0.00 | 1.59 | 35.8 |
| 17 | ZERO | 7.288 | 13.7210 | 13.7227 | 13.7233 | 13.7194 | 13.7228 | 13.7184 | 0 | 0.0 | 0.00 | 1.47 | 35.8 |

The growth score uses equally weighted screen results, calibrated budgets of 5, 10, 20, and 50 pairs, and an uncalibrated MID denominator. The zero-shot column remains separate. The [growth leaderboard](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/growth/leaderboard.md) gives the per-screen rows and split lock. LOEWE Style led this board, and MID exceeded several learned entrants. These results do not supersede the older human growth evaluation reproduced in Section 4.1.

<a id="table-13"></a>

**Table 13. Norman expression leaderboard at the combined-board revision.**

| Rank | Entrant | Sealed Norman | Score All | Score DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | r_all | r_de20 | 0-seen (all/de20) | 1-seen (all/de20) | 2-seen (all/de20) | Full LOCO (all/de20) | Params | Gzip (KB) | CPU (s) | RAM (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | OPAL_V1_KERNEL | **116.434** | 103.501 | 130.984 | 100.00 | 103.73 | 114.88 | 124.27 | 144.49 | 0.8122 | 0.9388 | 0.943/0.676 | 0.784/0.519 | 0.746/0.415 | 0.683/0.491 | 924,287 | 6920.4 | 14.50 | 189.6 |
| 2 | SINGLES_RIDGE | **112.943** | 103.999 | 122.657 | 100.00 | 107.79 | 114.61 | 118.53 | 125.50 | 0.8150 | 0.9340 | 0.905/0.708 | 0.892/0.705 | 0.878/0.650 | 0.871/0.728 | 21,246 | 76.8 | 3.72 | 157.9 |
| 3 | GEARS_LITE_CPU | **108.338** | 100.289 | 117.032 | 100.00 | 99.13 | 107.39 | 114.93 | 121.98 | 0.8027 | 0.9310 | 1.002/0.747 | 0.873/0.713 | 0.903/0.541 | 0.839/0.706 | 214,432 | 782.5 | 31.49 | 157.5 |
| 4 | CPA_BIOLORD_CPU | **105.415** | 101.224 | 109.779 | 100.00 | 102.57 | 106.33 | 107.56 | 110.96 | 0.8072 | 0.9304 | 1.001/0.892 | 0.961/0.903 | 0.917/0.599 | 0.842/0.746 | 214,080 | 780.9 | 29.85 | 154.0 |
| 5 | LOEWE_EXPR | **104.875** | 114.575 | 95.996 | 100.00 | 100.01 | 105.26 | 109.04 | 110.52 | 0.8164 | 0.9300 | 0.741/0.882 | 0.821/1.024 | 0.846/0.942 | 0.829/1.084 | 2 | 0.2 | 17.56 | 163.4 |
| 6 | ADD | **100.000** | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.8178 | 0.9312 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 0 | 0.0 | 0.55 | 146.3 |
| 7 | MAX_ABS | **98.558** | 103.797 | 93.584 | 98.56 | 98.56 | 98.56 | 98.56 | 98.56 | 0.7861 | 0.9163 | 0.829/0.794 | 0.945/1.025 | 1.114/1.408 | 1.039/1.257 | 0 | 0.0 | 0.77 | 152.2 |
| 8 | PCA_LINEAR_RIDGE | **98.539** | 88.645 | 109.537 | 100.00 | 93.98 | 95.70 | 97.80 | 105.61 | 0.7911 | 0.9313 | 1.099/0.730 | 1.086/0.923 | 0.894/0.574 | 0.848/0.653 | 350,559 | 1275.5 | 31.89 | 173.1 |
| 9 | BLISS_EXPR | **93.400** | 99.001 | 88.115 | 100.00 | 92.29 | 90.62 | 92.48 | 91.90 | 0.8179 | 0.9277 | 0.991/1.183 | 1.019/1.155 | 1.009/1.185 | 1.002/1.047 | 1 | 0.2 | 9.52 | 173.1 |
| 10 | SCLAMBDA_LATENT_CPU | **88.112** | 85.986 | 90.291 | 100.00 | 68.13 | 79.24 | 90.03 | 109.28 | 0.8111 | 0.9303 | 0.970/0.824 | 0.964/0.949 | 0.871/0.539 | 0.887/0.806 | 256,704 | 936.0 | 29.05 | 154.4 |
| 11 | COMBOSC_STYLE | **86.487** | 75.352 | 99.268 | 100.00 | 68.75 | 80.09 | 81.95 | 107.24 | 0.7996 | 0.9330 | 1.007/0.825 | 1.079/0.923 | 0.811/0.542 | 0.818/0.744 | 343,040 | 1250.2 | 92.61 | 280.8 |
| 12 | FS_LIN5_LAM | **72.214** | 101.730 | 51.262 | 67.04 | 51.67 | 73.04 | 80.78 | 96.09 | 0.7979 | 0.8513 | 0.783/2.458 | 0.793/1.178 | 0.764/0.637 | 0.759/1.235 | 63,738 | 232.6 | 69.28 | 244.8 |
| 13 | MID | **67.039** | 97.902 | 45.905 | 67.04 | 67.04 | 67.04 | 67.04 | 67.04 | 0.8178 | 0.9312 | 0.855/2.630 | 1.050/2.030 | 1.096/2.481 | 1.010/2.301 | 0 | 0.0 | 0.58 | 146.1 |
| 14 | CPA_STYLE | **63.274** | 84.848 | 47.186 | 100.00 | 39.91 | 52.80 | 63.37 | 75.95 | 0.7383 | 0.7628 | 1.097/6.401 | 0.859/1.241 | 0.822/0.983 | 0.754/1.193 | 340,992 | 1242.9 | 19.48 | 161.0 |
| 15 | MIN | **36.757** | 68.385 | 19.757 | 36.76 | 36.76 | 36.76 | 36.76 | 36.76 | 0.6890 | 0.7185 | 1.092/7.530 | 1.578/4.594 | 1.513/5.372 | 1.511/5.667 | 0 | 0.0 | 1.19 | 122.6 |
| 16 | TRAIN_MEAN | **29.199** | 50.349 | 16.933 | 21.61 | 29.57 | 31.93 | 31.99 | 32.50 | 0.4518 | 0.3980 | 1.487/8.231 | 1.810/4.615 | 1.793/6.600 | 1.658/5.243 | 10,623 | 39.1 | 0.75 | 147.1 |
| 17 | ZERO | **21.613** | 37.840 | 12.344 | 21.61 | 21.61 | 21.61 | 21.61 | 21.61 | 0.0000 | 0.0000 | 2.209/11.667 | 2.730/6.978 | 2.807/10.304 | 2.452/8.126 | 0 | 0.0 | 0.58 | 146.6 |

This [Norman snapshot](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/norman-expression/leaderboard.md) anchors ADD at 100, combines all-gene and DE20 error ratios, and retains the 40-pair holdout’s support regimes. Some entries are approximate CPU analogues. Table 2 gives a different confirmation lineage with the specific Norman successor models and local receipts.

<a id="table-14"></a>

**Table 14. EmeraldBay chemical expression leaderboard at the combined-board revision.**

| Rank | Entrant | Sealed score ↑ | DEV score ↑ | A k=0 [95% CI] ↓ | A k=2 ↓ | A k=5 ↓ | A k=10 ↓ | B combo ↓ | C drug ↓ | D dose ↓ | Top-50 DE MSE ↓ | Pearson Δ r ↑ | Cell lines beating ADD (k=0) | Params | Gzip KB | Fit CPU s | Infer ms/pair | Peak RAM MB | Resource scope | v2.1 floor |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | CPA_STYLE | 361.88 | 346.58 | 0.2979 [0.2510, 0.3452] | 0.2847 | 0.2677 | 0.2568 | 0.5743 | 0.6470 | 0.4911 | 0.1375 | 0.5984 | 12/12 | 51,744 | 188.2 | 0.4368 | 0.014 | 322.68 | v2.0.0-track-a | qualified |
| 2 | FS_LIN5_LAM | 267.93 | 267.24 | 0.3765 [0.3435, 0.4093] | 0.3810 | 0.3707 | 0.3650 | 0.4435 | 0.4587 | 0.4127 | 0.2057 | 0.4251 | 12/12 | 7,168 | 30.3 | 2.7656 | 0.113 | 383.13 | full-a-d-process-cpu-v1 | qualified |
| 3 | SINGLES_RIDGE | 251.04 | 243.48 | 0.3942 [0.3681, 0.4216] | 0.4058 | 0.3988 | 0.3947 | 0.4531 | 0.4750 | 0.4116 | 0.1978 | 0.4025 | 12/12 | 3,072 | 11.2 | 0.0504 | 0.011 | 305.57 | v2.0.0-track-a | qualified |
| 4 | DEEPCE_MULTIDCP_STYLE | 247.08 | 220.86 | 0.4243 [0.3402, 0.5082] | 0.4124 | 0.3983 | 0.3849 | 0.8350 | 0.8969 | 0.7079 | 0.0808 | 0.5929 | 12/12 | 61,528 | 221.8 | 0.3996 | 0.019 | 328.02 | v2.0.0-track-a | qualified |
| 5 | CHEMCPA_STYLE | 244.09 | 218.91 | 0.4281 [0.3458, 0.5109] | 0.4173 | 0.4040 | 0.3904 | 0.7126 | 0.7347 | 0.6330 | 0.0904 | 0.5657 | 12/12 | 39,192 | 140.6 | 0.2307 | 0.017 | 320.73 | v2.0.0-track-a | qualified |
| 6 | COMBOSC_STYLE | 236.58 | 213.68 | 0.4428 [0.3616, 0.5229] | 0.4304 | 0.4165 | 0.4022 | 0.7112 | 0.7502 | 0.5811 | 0.1014 | 0.5372 | 12/12 | 35,872 | 130.3 | 0.8974 | 0.013 | 393.85 | v2.0.0-track-a | qualified |
| 7 | LOEWE_EXPR | 232.98 | 241.53 | 0.4328 [0.3945, 0.4776] | 0.4352 | 0.4280 | 0.4209 | 0.4355 | 0.4364 | 0.4314 | 0.2720 | 0.2620 | 12/12 | 2 | 0.0 | 0.0693 | 0.014 | 305.52 | v2.0.0-track-a | qualified |
| 8 | OPAL_V1_EMERALDBAY | 231.14 | 207.03 | 0.4339 [0.3545, 0.5059] | 0.4367 | 0.4343 | 0.4257 | 0.7328 | 0.7981 | 0.7227 | 0.1092 | 0.5404 | 12/12 | 1,864,704 | 6756.0 | 0.1282 | 0.099 | 336.82 | v2.0.0-track-a | qualified |
| 9 | TRAIN_MEAN | 230.17 | 240.32 | 0.4363 [0.3836, 0.4982] | 0.4407 | 0.4318 | 0.4291 | 0.4665 | 0.4701 | 0.4726 | 0.2744 | 0.2713 | 12/12 | 1,024 | 3.7 | 0.0469 | 0.005 | 347.50 | full-a-d-process-cpu-v1 | qualified |
| 10 | PCA_LINEAR_RIDGE | 216.49 | 197.12 | 0.4795 [0.3994, 0.5594] | 0.4702 | 0.4564 | 0.4423 | 0.7671 | 0.8050 | 0.6374 | 0.1174 | 0.5061 | 12/12 | 51,200 | 190.0 | 7.1875 | 0.048 | 396.32 | full-a-d-process-cpu-v1 | qualified |
| 11 | ZERO | 208.31 | 220.35 | 0.4836 [0.4172, 0.5658] | 0.4886 | 0.4781 | 0.4702 | 0.4836 | 0.4836 | 0.4956 | 0.3141 | 0.0000 | 12/12 | 0 | 0.0 | 0.0000 | 0.000 | 298.53 | v2.0.0-track-a | below_emeraldbay_floor |
| 12 | SCLAMBDA_LATENT_CPU | 206.12 | 190.76 | 0.5062 [0.4348, 0.5778] | 0.4946 | 0.4788 | 0.4621 | 0.6953 | 0.7156 | 0.5921 | 0.1405 | 0.4368 | 12/12 | 27,352 | 103.6 | 9.5469 | 0.081 | 396.07 | full-a-d-process-cpu-v1 | below_emeraldbay_floor |
| 13 | MID | 200.14 | 201.72 | 0.5031 [0.4865, 0.5228] | 0.5033 | 0.4994 | 0.4929 | 0.5031 | 0.5031 | 0.5038 | 0.2671 | 0.2665 | 12/12 | 0 | 0.0 | 0.0000 | 0.018 | 294.18 | v2.0.0-track-a | below_emeraldbay_floor |
| 14 | CPA_BIOLORD_CPU | 199.62 | 186.93 | 0.5199 [0.4503, 0.5914] | 0.5104 | 0.4952 | 0.4793 | 0.7027 | 0.7276 | 0.5948 | 0.1497 | 0.4146 | 12/12 | 23,124 | 88.2 | 13.2656 | 0.081 | 396.96 | full-a-d-process-cpu-v1 | below_emeraldbay_floor |
| 15 | GEARS_LITE_CPU | 185.36 | 177.46 | 0.5552 [0.4865, 0.6251] | 0.5475 | 0.5349 | 0.5210 | 0.7720 | 0.8024 | 0.6955 | 0.1611 | 0.4152 | 12/12 | 23,676 | 90.3 | 14.6719 | 0.102 | 397.63 | full-a-d-process-cpu-v1 | below_emeraldbay_floor |
| 16 | MIN | 163.90 | 166.14 | 0.6068 [0.5978, 0.6161] | 0.6090 | 0.6086 | 0.6161 | 0.6068 | 0.6068 | 0.6429 | 0.2729 | 0.2434 | 12/12 | 0 | 0.0 | 0.0000 | 0.005 | 347.29 | full-a-d-process-cpu-v1 | below_emeraldbay_floor |
| 17 | MAX_ABS | 124.40 | 126.11 | 0.8055 [0.7926, 0.8197] | 0.8066 | 0.8024 | 0.8010 | 0.8055 | 0.8055 | 0.8003 | 0.3554 | 0.2405 | 12/12 | 0 | 0.0 | 0.0000 | 0.035 | 304.77 | v2.0.0-track-a | below_emeraldbay_floor |
| 18 | BLISS_EXPR | 101.13 | 100.93 | 0.9911 [0.9738, 1.0069] | 0.9887 | 0.9894 | 0.9860 | 1.0128 | 1.0144 | 0.9489 | 0.4319 | 0.2593 | 8/12 | 1 | 0.0 | 0.0314 | 0.013 | 304.66 | v2.0.0-track-a | below_emeraldbay_floor |
| 19 | ADD | 100.00 | 100.00 | 1.0000 [1.0000, 1.0000] | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4092 | 0.2665 | 0/12 | 0 | 0.0 | 0.0000 | 0.016 | 304.65 | v2.0.0-track-a | below_emeraldbay_floor |

The [EmeraldBay board](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/emeraldbay-chem/leaderboard.md) separates the historical `v2.0.0-track-a` measurements, which cover first-fit weights, Track A fit and zero-shot inference, from `full-a-d-process-cpu-v1`, which includes adapted state and process CPU across Tracks A–D. Resources are comparable only within a single scope. Old receipts keep their values. Repeated CPU measurements in the successor audit are fresh timing samples and should not be interpreted as an isolated effect of restoring a learned array.

<a id="table-15"></a>

**Table 15. EmeraldBay footprint undercount correction, frozen versus successor serialization.**

| Entrant | Parameters | Raw bytes | Gzip bytes | Unchanged score | Omitted array | Prediction hashes |
| --- | --- | --- | --- | --- | --- | --- |
| CPA_BIOLORD_CPU | 23,124 → 23,144 | 96,592 → 96,672 | 90,355 → 90,432 | 199.616503 | scale | Identical |
| GEARS_LITE_CPU | 23,676 → 23,696 | 98,800 → 98,880 | 92,444 → 92,524 | 185.362109 | H_scale | Identical |

CPA BioLord and GEARS Lite had each omitted a 20-value normalization array required by prediction. Adding that learned array changes parameter totals and serialized sizes. Scores and prediction hashes match before and after. The correction is an additive record, not an edit to the sealed receipts. [Footprint correction file](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/emeraldbay_footprint_corrections.json)

## 6. Negative and mixed results

**Human growth.** Simpler zero-shot MID remains a reference to beat. The negative pilot series exposed sensitivity to feature provenance, screen transfer, pair selection, and reduced calibration. Linear and orthogonal-residual cycles failed their registered gates. Some larger ensembles improved global development means while failing clean external conditions. GSE290153 was an earlier missed gate, GSE343308 was a clean loss, and GSE215347 exposed zero-shot instability and grid sensitivity. Wide-prior covariance, a degraded zero-shot branch, and pre- and post-lock holdout exposure have distinct consequences. The final development recipe passed its one-shot gate, but later looks on spent screens are descriptive. The residual-forest follow-up missed the effect-size rule after the pair-purged split. Section 4.1 and Appendix A retain the rejected and intermediate results. [Human growth negative record](../docs/research/negative_findings.md)

**Norman expression.** Global manifold attenuation hurt top-DE genes, graph-smoothed epistasis underperformed, a learned gene-wise basis sacrificed DE20 performance, and additional alternation, inverse-variance weighting, and per-mode adaptive penalties failed to improve the development comparison. Graph diffusion and emergent-gene selection variants also lost. Protected cis activation and the multi-view kernel were useful, while the spike-and-slab variant traded its stronger DE20 result against misses on symmetry and external significance. Balanced and RankCal did not clear the relevant PerturBench gates. Good pooled error and good retrieval ranks require separate tests. [Norman research record](../docs/norman/RESEARCH_RECORD.md)

**Yeast growth.** Human-to-yeast transfer missed the unrounded zero-shot requirement even after correcting the assay anchor. The full CoComplex design was vulnerable to severe label noise and extreme assay sparsity. Colony SD weighting suppressed a biologically associated tail, complete variance normalization traded off RMSE against selected rank metrics, PSD propagation failed against local weighting, and sick-mutant scaling failed with spectral completion. The rank-128 result offers a measured intermediate resource trade-off without a separate promoted archive. A tested PPI prior is useful in one cold-start protocol. It changes the prior footprint and supplies no broad evidence for successful human transfer. [Growth research record](../docs/growth/RESEARCH_RECORD.md)

**Chemical combinations.** Matrix-grouped Primary exposed weakness that Balanced and unseen-pair summaries obscured. Raw drug–cell tables and damping failed to fix it. Surface and Surface-Lite improved both Balanced and C and still failed the all-split contract. Four coordinate passes, mono-therapy multi-view centering, and selected block changes underperformed in development. Changing cell shrinkage and fitting a centered surface post-residual is a useful hypothesis with an inner-development result only. Input corruption makes the practical trade-off sharper: more capacity improved some measured fits and did not uniformly improve resilience. [Chemical research record](../docs/chem/RESEARCH_RECORD.md)

**EmeraldBay.** The older latent fit overfit noisy inputs, the shared residual basis lost to separate bases, a wide chemical gate overfired outside support, and a tree variant was stopped for CPU cost. Stronger development variants and the later GPU successor are separate from the shipped checkpoint and its original holdout gates. Single-thread process cost, first fitted archive size, adapted-state size, and learned-state count give different pictures. The later EmeraldBay footprint audit shows how a missing learned array can leave scores fully correct and still bias a resource comparison. [EmeraldBay research record](../docs/emeraldbay/RESEARCH_RECORD.md)

Across the assays, the strongest negative is specific rather than global. Fit improvements are easiest to obtain where train and test support overlap. They are least reliable when entire contexts, query identities, drug pairs, or rare effects are withheld. This record keeps those failures visible and leaves the registered rule in place even when a rounded or pooled score would suggest promotion.

## 7. Everything shipping in Opal 2.0.0

The checkout contains the `opal.fewshot`, `opal.norman`, `opal.norman_expression`, `opal.growth`, `opal.chem`, and `opal.emeraldbay` implementations under [src](../src/). The wheel bundles default few-shot weights, its baseline and auxiliary weights, and pair priors. The separate files under [release-assets](../release-assets/) cover promoted inference fits and historical releases. The complete Norman and yeast Growth refits and the Chem full-data fit include rows from the benchmarking population. Use the sealed receipts for held-out claims.

<a id="table-16"></a>

**Table 16. Release weight inventory and archived sizes.** “File bytes” measures the actual distributed file. Benchmark counts or gzip sizes retain their original scope. Auxiliary package JSON files are listed separately within the table.

| Weight file | File bytes | Learned parameter count | Fit or measurement scope |
| --- | --- | --- | --- |
| [baseline.json](../src/weights/baseline.json) | 18,635 | 496 | Nine-feature baseline; historical 285 MiB worker |
| [default.json](../src/weights/default.json) | 582,069 | 36,231 | Default clean16 shipped ensemble; 193.9 KiB gzip in release notes |
| [default_seed1.json](../src/weights/ensemble/default_seed1.json) | 18,290 | 496 | Optional baseline ensemble member |
| [default_seed2.json](../src/weights/ensemble/default_seed2.json) | 18,214 | 496 | Optional baseline ensemble member |
| [default_seed3.json](../src/weights/ensemble/default_seed3.json) | 18,261 | 496 | Optional baseline ensemble member |
| [default_seed4.json](../src/weights/ensemble/default_seed4.json) | 18,170 | 496 | Optional baseline ensemble member |
| [prior_only.json](../src/weights/prior_only.json) | 1,246 | 15 | Prior-only diagnostic |
| [opal_v2_norman_dev86.npz](../release-assets/norman/opal_v2_norman_dev86.npz) | 45,729 | 23,560 | Historical Norman, 86 measured support pairs |
| [opal_v2_norman_full126.npz](../release-assets/norman/opal_v2_norman_full126.npz) | 55,152 | 28,560 | Historical Norman, 126 measured support pairs |
| [opal-norman-balanced-full126.npz](../release-assets/norman/opal-norman-balanced-full126.npz) | 50,154 | 25,552 | Balanced full-126 inference refit |
| [opal_v2_chem_weights.npz](../release-assets/chem/opal_v2_chem_weights.npz) | 111,956 | 12,527 | Full-data float64 Chem inference refit |
| [opal-growth-full.npz](../release-assets/growth/opal-growth-full.npz) | 258,749 | 427,904 | Full-data yeast G2-A inference refit |
| [opal-growth-compact-r64.npz](../release-assets/growth/opal-growth-compact-r64.npz) | 95,957 | 100,378 | Full-data yeast G2-A inference refit |
| [opal-growth-tiny-r32.npz](../release-assets/growth/opal-growth-tiny-r32.npz) | 53,836 | 50,970 | Full-data yeast G2-A inference refit |
| [opal_v2_emeraldbay_weights.npz](../release-assets/emeraldbay/opal_v2_emeraldbay_weights.npz) | 130,046 | 70,140 export / 82,105 full fitted state | Historical EmeraldBay fitted export |

The models and assays are documented in the [few-shot growth card](../docs/model_card.md), [Norman card](../docs/norman/MODEL_CARD.md), [assay-scale Growth card](../docs/growth/MODEL_CARD.md), [Chem card](../docs/chem/MODEL_CARD.md), and [EmeraldBay card](../docs/emeraldbay/MODEL_CARD.md). Track records and receipts live alongside these cards. Protocols and builders are under [tools](../tools/). Owners can find the original versioned filenames through the published archive manifests and the traceability matrix. ColdStart-PPI and the rejected G1 calibration are source implementations. The former must fit locally to construct its observation-level residuals.

### Reproduce or verify the release

1. Check out the intended repository commit and Python environment. The package metadata declares version 2.0.0. Install with `python -m pip install -e .` and install the test and build tools.
2. Run the package, archive, and integrity checks from the repository root. The second checkout of the source archive can run the tests again. Tests that require separately distributed assets or the externally prepared Norman data are skipped when unavailable.

   ```bash
   python -m pip install pytest build "setuptools>=77.0.3"
   python -m pytest -q
   python tools/check_release.py
   python -m build --outdir release-dist
   python tools/check_release.py --artifacts release-dist
   ```

3. For the few-shot example, follow the [usage guide](../docs/usage.md). The public build verifies the packaged model and recorded fixture, and documents the public reconstruction’s divergences. An exact original retrain requires the research cache and its target definition. With that cache the recorded recipe runs `python tools/train_c8.py --cache /path/to/clean16_cache_84.pkl --out /tmp/opal-default.json`. Keep the default release weights in place during replay. [Replication record](../docs/replication/REPLICATION.md)
4. For Norman, provide the original ordered log2 context and byte-exact prepared data. Run `python tools/norman/reproduce.py --data /path/to/norman_log2.npz` to replay the historical confirmation and `python tools/norman/build_balanced_checkpoint.py --data /path/to/norman_log2.npz --out-dir /tmp/opal-norman` to rebuild the separate inference checkpoint. Load the latter with `OpalNorman.from_checkpoint` and its sibling manifest. [Norman loading and replay](../docs/norman/MODEL_CARD.md#load-or-replay-the-release)
5. For yeast Growth, fetch the [pinned DANGO data](https://github.com/ma-compbio/DANGO/tree/8104e37f8d5566b830f463b667271612ad39743a/data). The screen and optional STRING directory hashes are validated by the builder. Run the command below with `--ppi-dir` for both G2-A and G2-B replay. Fitted checkpoints are generated for G2-A only.

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/growth/build_release.py \
     --screen /path/to/AdditionalDataS1.tsv --ppi-dir /path/to/yeast_network \
     --out-dir /tmp/opal-growth
   ```

6. For Chem, supply the pinned preprocessed NCI-ALMANAC cache externally. The builder verifies the input hash, fits all eligible rows, and emits the checkpoint and manifest. This command reconstructs the inference export. The individual split results come from the archived research runner and receipts.

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/chem/build_release.py \
     --cache /path/to/nci_almanac_top50_617.npz --out-dir /tmp/opal-chem
   ```

7. For EmeraldBay, obtain the four hash-identified inputs from the [provenance notice](../docs/emeraldbay/PROVENANCE_AND_LICENSES.md). Verify or replay under the prescribed isolated process.

   ```bash
   python tools/emeraldbay/REPRODUCE.py --data-npz /path/to/emeraldbay_full_2048.npz \
     --group-counts /path/to/group_counts.parquet --drug-metadata /path/to/drug_metadata.parquet \
     --cell-line-metadata /path/to/cell_line_metadata.parquet
   ```

## 8. Limitations, data provenance and licensing

The models depend on matched singles and assay-specific scales. A fitted weight archive alone cannot recreate a new cell context. Few-shot human growth describes the screened phenotype rather than a pharmacological endpoint. The yeast residual matrix generalizes under its observed training distribution and can overfit after substantial sparsification. Norman and EmeraldBay predict population means, with no guarantee about single-cell distributions. Chem uses assay-specific expected growth and dose coverage. Its gains do not demonstrate clinical synergy or a causal mechanism. Correlation and pooled ranking across multiple scales should not replace per-assay errors, calibration and stress tests.

Opal code and model weights are [GPL-3.0-only](../LICENSE). The [benchmark data audit](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/DATA_LICENSES.md) specifies Apache-2.0 for the original Opal-Bench growth code; the expression harnesses carry GPL-3.0-only terms. Source data retain their own terms. NCI-ALMANAC source data are recorded as US Government public domain. Norman uses the Norman et al. (2019) K562 study, GEO GSE133344, with a [context provenance record](../tools/norman/bench/DATA_LICENSES.md). Kuzmin uses the 2018 digenic assay rows obtained through the MIT-licensed DANGO distribution. The six STRING network channels used by DANGO are derived from STRING v9.1, with upstream STRING attribution terms. The MIT repository licence and upstream data attribution are separate.

Restricted-lab material for `ABBVIE25`, `KLINGBEIL24`, `SCHEMATIC25`, `DU17`, `HAN17`, `PARPI25`, `RAS+` (recorded in the project brief as CC-BY-NC-ND), and `ChemoGenix` (recorded as `cc_no`) is excluded from this repository and the training data used for shipped weights. When supported by a record, restricted evaluations were research-box only and are represented here by published aggregate evidence. The benchmark audit explicitly marks some restricted IDs as candidates or excluded and lists PARPI25 as absent from the current split roster. It does not substantiate that every restricted ID received a completed score. This paper does not independently establish the terms for RAS+ or ChemoGenix. No restricted raw or row-level screen data accompanies the manuscript, release, or repository. [Third-party notices](../THIRD_PARTY_NOTICES.md)

The evidence record mixes full run logs, rank-limited summaries, fixed confirmations, and narrative findings. Appendix A distinguishes them. We have no row-level result for some reported search settings, and archived numbers from separate configurations or harnesses are never backfilled into those rows. Archive sizes and running times depend on numerical environment and process boundaries. Scores on previously exposed holdouts belong to verification or monitoring. These limits constrain any claim that a model will lead on a future screen.

**Data and code availability.** Code, licences, model cards, protocol locks, aggregate receipts, and release checkpoints are in this repository. Original assay sources and cache builders are linked above. Prepared assay inputs and restricted screen tables remain outside the repository.

**Study scope and declarations.** The analysis reuses existing laboratory assay records. The dossier supplies no new human-participant recruitment or intervention. It identifies Arjun Vijay Prakash and The Tiny Intelligence Lab as the authors and laboratory. Funding and competing-interest declarations are not supplied in the available record.

## References

1. Norman TM, Horlbeck MA, Replogle JM, et al. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* (2019). [doi:10.1126/science.aax4438](https://doi.org/10.1126/science.aax4438)
2. Kuzmin E, VanderSluis B, Wang W, et al. Systematic analysis of complex genetic interactions. *Science* (2018). [doi:10.1126/science.aao1729](https://doi.org/10.1126/science.aao1729)
3. De Kegel B, Quinn N, Thompson NA, Adams DJ, Ryan CJ. Comprehensive prediction of robust synthetic lethality between paralog pairs in cancer cell lines. *Cell Systems* (2021). [doi:10.1016/j.cels.2021.08.006](https://doi.org/10.1016/j.cels.2021.08.006)
4. Franceschini A, Szklarczyk D, Frankild S, et al. STRING v9.1: protein-protein interaction networks, with increased coverage and integration. *Nucleic Acids Research* (2013 issue, online 2012). [doi:10.1093/nar/gks1094](https://doi.org/10.1093/nar/gks1094)
5. Holbeck SL, Camalier R, Crowell JA, et al. The National Cancer Institute ALMANAC: A Comprehensive Screening Resource for the Detection of Anticancer Drug Pairs with Enhanced Therapeutic Activity. *Cancer Research* (2017). [doi:10.1158/0008-5472.CAN-17-0489](https://doi.org/10.1158/0008-5472.CAN-17-0489)
6. Julkunen H, Cichonska A, Gautam P, et al. Leveraging multi-way interactions for systematic prediction of pre-clinical drug combination effects. *Nature Communications* (2020). [doi:10.1038/s41467-020-19950-z](https://doi.org/10.1038/s41467-020-19950-z)
7. Ahlmann-Eltze C, Huber W, Anders S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nature Methods* (2025). [doi:10.1038/s41592-025-02772-6](https://doi.org/10.1038/s41592-025-02772-6)
8. Wu Y, Wershof E, Schmon S, et al. PerturBench: Benchmarking Machine Learning Models for Cellular Perturbation Analysis. *Advances in Neural Information Processing Systems*, Datasets and Benchmarks Track (2025). [Proceedings](https://proceedings.nips.cc/paper_files/paper/2025/hash/8aee537279a66ced96319dfca3c00002-Abstract-Datasets_and_Benchmarks_Track.html) · [doi:10.52202/085713-3225](https://doi.org/10.52202/085713-3225)
9. Viñas Torné R, Wiatrak M, Piran Z, et al. Systema: a framework for evaluating genetic perturbation response prediction beyond systematic variation. *Nature Biotechnology* (online 2025, issue 2026). [doi:10.1038/s41587-025-02777-8](https://doi.org/10.1038/s41587-025-02777-8)
10. Roohani Y, Huang K, Leskovec J. Predicting transcriptional outcomes of novel multigene perturbations with GEARS. *Nature Biotechnology* (online 2023, issue 2024). [doi:10.1038/s41587-023-01905-6](https://doi.org/10.1038/s41587-023-01905-6)
11. Lotfollahi M, Klimovskaia Susmelj A, De Donno C, et al. Predicting cellular responses to complex perturbations in high-throughput screens. *Molecular Systems Biology* (2023). [doi:10.15252/msb.202211517](https://doi.org/10.15252/msb.202211517)
12. Cui H, Wang C, Maan H, et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* (2024). [doi:10.1038/s41592-024-02201-0](https://doi.org/10.1038/s41592-024-02201-0)
13. Theodoris CV, Xiao L, Chopra A, et al. Transfer learning enables predictions in network biology. *Nature* (2023). [doi:10.1038/s41586-023-06139-9](https://doi.org/10.1038/s41586-023-06139-9)
14. Rosen Y, Roohani Y, et al. Universal Cell Embeddings: A Foundation Model for Cell Biology. *bioRxiv* (2023 preprint). [doi:10.1101/2023.11.28.568918](https://doi.org/10.1101/2023.11.28.568918) · Peer-reviewed as *Universal cell embedding provides a foundation model for cell biology*, *Nature* (2026). [doi:10.1038/s41586-026-10689-z](https://doi.org/10.1038/s41586-026-10689-z)
15. Hao M, Gong J, Zeng X, et al. Large-scale foundation model on single-cell transcriptomics. *Nature Methods* (2024). [doi:10.1038/s41592-024-02305-7](https://doi.org/10.1038/s41592-024-02305-7)
16. Zhou P, Chan BKC, Wan YK, et al. A Three-Way Combinatorial CRISPR Screen for Analyzing Interactions among Druggable Targets. *Cell Reports* (2020). [doi:10.1016/j.celrep.2020.108020](https://doi.org/10.1016/j.celrep.2020.108020)
17. Gökbağ B, Tang S, Fan K, et al. SLKB: synthetic lethality knowledge base. *Nucleic Acids Research* (2024). [doi:10.1093/nar/gkad806](https://doi.org/10.1093/nar/gkad806)
18. Horlbeck MA, Xu A, Wang M, et al. Mapping the Genetic Landscape of Human Cells. *Cell* (2018). [doi:10.1016/j.cell.2018.06.010](https://doi.org/10.1016/j.cell.2018.06.010)
19. Ford K, Munson BP, Fong SH, et al. Multimodal perturbation analyses of cyclin-dependent kinases reveal a network of synthetic lethalities associated with cell-cycle regulation and transcriptional regulation. *Scientific Reports* (2023). [doi:10.1038/s41598-023-33329-2](https://doi.org/10.1038/s41598-023-33329-2)
20. Najm FJ, DeWeirdt PC, Moore MM, et al. Chromatin complex dependencies reveal targeting opportunities in leukemia. *Nature Communications* (2023). [doi:10.1038/s41467-023-36150-7](https://doi.org/10.1038/s41467-023-36150-7)

## Appendix A. Run-by-run experimental record

Results are listed at the resolution of the surviving sources. DEV scores are selection evidence. A candidate screened only in development has no sealed verdict. A dash means the field is absent or inapplicable in that source. Archive file names identify the recorded artifacts. They are not entry points in the released package.

### A.1 Norman expression

#### Hypothesis-level decisions

The deeper Norman programme followed the incumbent-small analytic fit. On the 86 development pairs, the incumbent’s leave-one-combination-out MSE of 0.005245 included a split-half noise estimate of 0.002614. In the singles-SVD subspace, the observed MSE and floor were 0.001268 and 0.000130. In the orthogonal subspace they were 0.003977 and 0.002484, leaving more absolute reducible error outside the subspace. On the top 20 DE genes, MSE was 0.122144 against a 0.011198 floor. These decompositions motivated preserving strong cis responses and extending the residual basis.

Measured expression included 101 of the 105 CRISPRa targets, and 55.6% of these targets appeared among the top-20 DE genes. In the strong-cis diagnostic, measured double expression divided by the additive estimate was 0.9951, while the incumbent gave 0.8104. That discrepancy motivates the cis correction in this dataset. Mean off-diagonal cosine was 0.3209 for measured doubles, 0.3280 for addition, and 0.3932 for the incumbent. The last comparison explains why improving absolute expression accuracy can coexist with worse neighbour discrimination.

<a id="table-a1"></a>

**Table A1. Norman hypotheses, recorded development effects, and decisions.** Deltas are the comparisons reported in the [Norman research record](../docs/norman/RESEARCH_RECORD.md), originally reproduced in dossier Part 1 §3. Multi-change comparisons in this record need not equal the delta of an isolated row in Table A2.

| Hypothesis | Change | Reported DEV comparison | Decision and evidence |
| --- | --- | --- | --- |
| H1 | Protect measured cis targets from trans shrinkage and epistasis | +0.400 | Adopted. It preserved strong measured cis effects without increasing the stored parameter count. |
| H2 | Sparse spike-and-slab and Wiener residual protection | +0.257 overall, +1.36 DE20 | Mixed. Stronger thresholds improved development and some sealed DE20 results. Balanced omitted them and had lower Panel-B L2 than Small (2.2399 vs 2.2512). |
| H3 | Apply a physical lower floor from the control expression | +0.027 | Adopted. Removes impossible negative expression at no additional parameter cost. |
| H4 | Global interaction manifold, with optional regulator-edge terms | −5.163 to −8.075 | Rejected. Global attenuation disproportionately suppressed the largest DE20 responses. |
| H5 | Graph-Laplacian smoothing of epistatic dominance | −0.661 to −1.925 | Rejected. Smoothing across adjacent target profiles reduced the score. |
| H6 | Learn a compact gene-wise symmetric nonlinear basis | −1.153 to −1.723 | Rejected. A small all-gene improvement coexisted with about four points of DE20 loss. |
| H7 | Add pair-state, signal-to-noise, and DE-weighted kernel views | +1.460 in the report’s staged comparison | Adopted for selected views. The diffusion-only candidate lost 0.506 points in the report comparison. |
| H8 | Construct orthogonal nonlinear features from observed single contexts and compress coefficients | +0.472, +1.98 at k=50 | Adopted. The basis is reconstructed, while the fitted coefficient head contributes stored parameters. |
| H9 | Analytic leave-one-out regularization, global and per mode | −0.139 to −0.272 | Rejected. Development performance deteriorated at small support budgets. |
| H10 | Reduce shared-mode attraction with systematic-mean subtraction and attenuated shrinkage | −1.745, inner-CV CosRank 0.0071 | Rejected on the locked rank gate. CosRank was 0.0110 at confirmation and 0.0112 in the separate split-generator audit. |
| H11 | Alternate epistasis estimation with a kernel refit | −0.179 | Rejected. The repeat pass did not improve the development score. |
| H12 | Inverse single-noise-variance weights for pairs | −0.102 | Rejected. Reweighting lowered the development score. |
| H13 | Choose emergent genes from residual signal predictable by the kernel | +0.020, one-third fewer emergent-head parameters | Adopted. Leave-one-out and signal-to-noise ranking arms lost about 0.51 to 0.56 points in the report comparison. |

#### Four rounds of individual development configurations

The complete original sweep files record 34, 28, 28, and 12 evaluations in order by round. These are 102 evaluation rows and 99 distinct archived labels, with the incumbent rerun in each round. The dossier preserves 66 named rows, including three last rows with truncated fields. The complete figures below come from the source result files named in dossier Part 1 §7. Comparison with the intact excerpt fields agreed before the missing rows were restored from the research archive.

Settings are the explicit overrides in the companion sweep drivers. “Anchor” in Rounds 3–4 is the inherited normalized, cis-preserving, floor-clipped stack with the signal-to-noise quadratic/ReLU basis (rank 60, coefficient rank 16), kernel-predictable emergent selection, pair-state and pair-state SNR weights 5, SNR weight 4, DE weight 2, and regularization settings `alpha_base=0.04`, `alpha_k=0.45`, `alpha_nl_mult=5`. Drivers provide the remaining default settings. The table reports the development inner cross-validation PerturBench CosRank separately from any later held-out evaluation. The candidate names are recorded experiment labels.

<a id="table-a2"></a>

**Table A2. All 102 Norman development evaluations.** DEV is the aggregate expression score with its all-gene and DE20 components. PB is the Seed-42 development cross-validation cosine and CosRank. Archive size is the fit’s recorded gzip bytes, recovered from KiB by exact conversion. Entries marked “DEV only” have no individual confirmation verdict. Selection went through the three locked candidates rather than automatically promoting the highest expression score.

| Round | Recorded configuration | Settings changed | DEV / all / DE20 | PB cosine / CosRank | Params / gzip B | Disposition |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `H7e_all_new_kernels` | `w_pair_state=3.0`, `w_snr_k=2.0`, `w_diff_k=1.5` | 132.848 / 134.115 / 131.593 | 0.87011 / 0.01067 | 20,820 / 39,996 | DEV only; omitted from candidate lock |
| 1 | `H7c_snr_k_2` | `w_snr_k=2.0` | 132.491 / 134.170 / 130.833 | 0.87068 / 0.00996 | 20,820 / 39,990 | DEV only; omitted from candidate lock |
| 1 | `H7b_pair_state_5` | `w_pair_state=5.0` | 132.447 / 133.573 / 131.332 | 0.86939 / 0.01067 | 20,820 / 39,993 | DEV only; omitted from candidate lock |
| 1 | `H7a_pair_state_2` | `w_pair_state=2.0` | 132.374 / 133.836 / 130.928 | 0.87027 / 0.01067 | 20,820 / 40,022 | DEV only; omitted from candidate lock |
| 1 | `H8c_orth_sq_r50_a8` | `orth_ctx_mode='sq'`, `orth_ctx_rank=50`, `alpha_nl_mult=8.0` | 132.042 / 133.943 / 130.167 | 0.87133 / 0.01138 | 25,120 / 48,072 | DEV only; omitted from candidate lock |
| 1 | `H1d_cis_in_seb_only` | `cis_mode='eb'`, `cis_protect_epi=False` | 131.970 / 133.665 / 130.296 | 0.87144 / 0.00996 | 20,820 / 39,983 | DEV only; omitted from candidate lock |
| 1 | `H1b_cis_raw_protect` | `cis_mode='raw'`, `cis_protect_epi=True`, `cis_gain_init=0.98` | 131.946 / 133.677 / 130.237 | 0.87139 / 0.01067 | 20,820 / 40,028 | DEV only; omitted from candidate lock |
| 1 | `H1a_cis_eb_protect` | `cis_mode='eb'`, `cis_protect_epi=True`, `cis_gain_init=0.98` | 131.945 / 133.677 / 130.236 | 0.87139 / 0.01067 | 20,820 / 40,016 | DEV only; omitted from candidate lock |
| 1 | `H1c_cis_eb_learn` | `cis_mode='eb'`, `cis_protect_epi=True`, `learn_cis_gain=True` | 131.830 / 133.660 / 130.025 | 0.87136 / 0.01067 | 20,820 / 40,021 | DEV only; omitted from candidate lock |
| 1 | `H8b_orth_abs_r30` | `orth_ctx_mode='abs'`, `orth_ctx_rank=30`, `alpha_nl_mult=15.0` | 131.722 / 133.864 / 129.615 | 0.87157 / 0.01067 | 23,400 / 44,869 | DEV only; omitted from candidate lock |
| 1 | `H8a_orth_sq_r30` | `orth_ctx_mode='sq'`, `orth_ctx_rank=30`, `alpha_nl_mult=15.0` | 131.662 / 133.855 / 129.505 | 0.87125 / 0.01138 | 23,400 / 44,848 | DEV only; omitted from candidate lock |
| 1 | `H2c_spike_z4_wsp3` | `spike_z=4.0`, `wiener_spike_z=3.0` | 131.660 / 131.820 / 131.500 | 0.87100 / 0.01067 | 20,820 / 40,001 | DEV only; omitted from candidate lock |
| 1 | `H3_floor_clip` | `clip_floor=True` | 131.596 / 133.680 / 129.545 | 0.87109 / 0.01067 | 20,820 / 40,006 | DEV only; omitted from candidate lock |
| 1 | `BASE_V2P_SMALL` | Incumbent settings | 131.569 / 133.625 / 129.545 | 0.87103 / 0.01067 | 20,820 / 40,006 | DEV incumbent reference |
| 1 | `H2d_spike_z3_wsp25` | `spike_z=3.0`, `wiener_spike_z=2.5` | 131.488 / 131.428 / 131.548 | 0.87100 / 0.01067 | 20,820 / 40,000 | DEV only; omitted from candidate lock |
| 1 | `H10c_aniso12_sp3` | `aniso_beta=1.2`, `spike_z=3.0`, `wiener_spike_z=2.5` | 131.476 / 131.425 / 131.527 | 0.87099 / 0.01067 | 20,820 / 39,984 | DEV only; omitted from candidate lock |
| 1 | `H12_hetero_w` | `hetero_w=True` | 131.467 / 133.684 / 129.286 | 0.87093 / 0.01067 | 20,820 / 40,017 | DEV only; omitted from candidate lock |
| 1 | `H10a_wmu0` | `w_mu=0.0` | 131.466 / 133.725 / 129.244 | 0.87117 / 0.01067 | 20,820 / 39,981 | DEV only; omitted from candidate lock |
| 1 | `H9b_loocv_permode` | `loocv_permode=True` | 131.431 / 133.543 / 129.351 | 0.87085 / 0.00996 | 20,820 / 40,002 | DEV only; omitted from candidate lock |
| 1 | `H11_iter2` | `iter2=True` | 131.391 / 133.325 / 129.484 | 0.87100 / 0.01067 | 20,820 / 40,013 | DEV only; omitted from candidate lock |
| 1 | `H9a_loocv_alpha` | `loocv_alpha=True` | 131.298 / 133.472 / 129.159 | 0.87104 / 0.01067 | 20,820 / 40,073 | DEV only; omitted from candidate lock |
| 1 | `H2b_spike_z4` | `spike_z=4.0` | 131.091 / 131.859 / 130.328 | 0.87055 / 0.01067 | 20,820 / 40,008 | DEV only; omitted from candidate lock |
| 1 | `H7d_diff_k_2` | `w_diff_k=2.0` | 131.064 / 133.408 / 128.761 | 0.87125 / 0.00996 | 20,820 / 40,007 | DEV only; omitted from candidate lock |
| 1 | `H5a_graph_epi_03` | `graph_epi_rho=0.3` | 130.909 / 132.951 / 128.898 | 0.87087 / 0.01067 | 20,820 / 40,320 | DEV only; omitted from candidate lock |
| 1 | `H2a_spike_z3` | `spike_z=3.0` | 130.786 / 131.468 / 130.108 | 0.87054 / 0.01067 | 20,820 / 39,983 | DEV only; omitted from candidate lock |
| 1 | `H6a_nonlin_lam20` | `use_nonlin_basis=True`, `lam_nonlin=20.0` | 130.417 / 134.039 / 126.893 | 0.87104 / 0.01067 | 20,825 / 40,079 | DEV only; omitted from candidate lock |
| 1 | `H5b_graph_epi_10` | `graph_epi_rho=1.0` | 130.222 / 132.479 / 128.003 | 0.87083 / 0.01067 | 20,820 / 40,353 | DEV only; omitted from candidate lock |
| 1 | `H10b_wmu0_w015_sp3` | `w_mu=0.0`, `wiener=0.15`, `spike_z=3.0`, `wiener_spike_z=2.5` | 129.883 / 128.475 / 131.306 | 0.86778 / 0.00925 | 20,820 / 40,001 | DEV only; omitted from candidate lock |
| 1 | `H6b_nonlin_lam5` | `use_nonlin_basis=True`, `lam_nonlin=5.0` | 129.847 / 134.279 / 125.561 | 0.87110 / 0.00996 | 20,825 / 40,068 | DEV only; omitted from candidate lock |
| 1 | `H5c_graph_epi_30` | `graph_epi_rho=3.0` | 129.827 / 132.223 / 127.476 | 0.87081 / 0.01067 | 20,820 / 40,286 | DEV only; omitted from candidate lock |
| 1 | `H5d_graph_epi_100` | `graph_epi_rho=10.0` | 129.644 / 132.106 / 127.229 | 0.87081 / 0.01067 | 20,820 / 40,301 | DEV only; omitted from candidate lock |
| 1 | `H4a_manifold_epi` | `manifold_epi=True`, `lam_manifold=5.0` | 126.406 / 133.445 / 119.739 | 0.87061 / 0.01067 | 20,820 / 40,029 | DEV only; omitted from candidate lock |
| 1 | `H4c_manifold_plus_reg` | `manifold_epi=True`, `reg_edge_epi=True`, `lam_manifold=5.0` | 126.172 / 133.236 / 119.481 | 0.87055 / 0.01067 | 20,820 / 40,014 | DEV only; omitted from candidate lock |
| 1 | `H4b_manifold_epi_lam2` | `manifold_epi=True`, `lam_manifold=2.0` | 123.494 / 132.485 / 115.113 | 0.87048 / 0.01067 | 20,820 / 40,015 | DEV only; omitted from candidate lock |
| 2 | `S7_S4_normK_a04` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=5.0`, `w_ps_snr=5.0`, `w_snr_k=4.0`, `w_de_k=2.0`, `norm_k=True`, `alpha_base=0.04`, `alpha_k=0.45`, `orth_ctx_mode='sq_relu_snr'`, `orth_ctx_rank=60`, `alpha_nl_mult=5.0`, `em_sel='pred'` | 133.866 / 134.589 / 133.147 | 0.87076 / 0.01067 | 25,976 / 49,623 | DEV only; omitted from candidate lock |
| 2 | `S8_S7_c16_small` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=5.0`, `w_ps_snr=5.0`, `w_snr_k=4.0`, `w_de_k=2.0`, `norm_k=True`, `alpha_base=0.04`, `alpha_k=0.45`, `orth_ctx_mode='sq_relu_snr'`, `orth_ctx_rank=60`, `alpha_nl_mult=5.0`, `nl_coef_rank=16`, `em_sel='pred'` | 133.819 / 134.521 / 133.122 | 0.87048 / 0.01067 | 23,152 / 44,426 | DEV only; omitted from candidate lock |
| 2 | `S4_S2_plus_empred` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `em_sel='pred'` | 133.762 / 134.470 / 133.057 | 0.87075 / 0.00996 | 25,976 / 49,622 | DEV only; omitted from candidate lock |
| 2 | `S2_S1_plus_H8f` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0` | 133.760 / 134.460 / 133.065 | 0.87069 / 0.01067 | 25,976 / 49,603 | DEV only; omitted from candidate lock |
| 2 | `S3_S1_plus_H8h_c16` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `nl_coef_rank=16` | 133.662 / 134.370 / 132.957 | 0.87032 / 0.01067 | 23,152 / 44,458 | DEV only; omitted from candidate lock |
| 2 | `S6_S4_plus_sp6` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `em_sel='pred'`, `spike_z=6.0`, `wiener_spike_z=5.0` | 133.644 / 133.126 / 134.165 | 0.87049 / 0.00996 | 25,976 / 49,565 | DEV only; omitted from candidate lock |
| 2 | `S1_cis_fl_H7h` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0` | 133.425 / 134.049 / 132.803 | 0.86996 / 0.01067 | 20,816 / 39,928 | DEV only; omitted from candidate lock |
| 2 | `S5_S2_plus_emloocv` | `cis_mode='eb'`, `clip_floor=True`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `em_sel='loocv'` | 133.195 / 134.365 / 132.036 | 0.87093 / 0.01067 | 25,976 / 49,596 | DEV only; omitted from candidate lock |
| 2 | `H7k_ps6_pssnr6_snr4_de3` | `w_pair_state=6.0`, `w_ps_snr=6.0`, `w_snr_k=4.0`, `w_de_k=3.0` | 133.030 / 133.720 / 132.343 | 0.86867 / 0.01067 | 20,816 / 39,951 | DEV only; omitted from candidate lock |
| 2 | `H7f_ps4_snr3` | `w_pair_state=4.0`, `w_snr_k=3.0` | 132.995 / 134.063 / 131.935 | 0.86990 / 0.01067 | 20,816 / 39,906 | DEV only; omitted from candidate lock |
| 2 | `H7h_ps4_pssnr4_snr3` | `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0` | 132.959 / 133.935 / 131.991 | 0.86937 / 0.01067 | 20,816 / 39,896 | DEV only; omitted from candidate lock |
| 2 | `H7g_ps4_snr3_norm` | `w_pair_state=4.0`, `w_snr_k=3.0`, `norm_k=True` | 132.905 / 134.162 / 131.660 | 0.87020 / 0.01067 | 20,816 / 39,917 | DEV only; omitted from candidate lock |
| 2 | `H7i_ps4_pssnr4_snr3_nrm` | `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `norm_k=True` | 132.897 / 134.102 / 131.704 | 0.86983 / 0.01067 | 20,816 / 39,894 | DEV only; omitted from candidate lock |
| 2 | `H7l_ps6_pssnr6_snr4_nrm` | `w_pair_state=6.0`, `w_ps_snr=6.0`, `w_snr_k=4.0`, `norm_k=True` | 132.787 / 133.955 / 131.630 | 0.86958 / 0.01067 | 20,816 / 39,908 | DEV only; omitted from candidate lock |
| 2 | `H7j_ps3_snr3_de3` | `w_pair_state=3.0`, `w_snr_k=3.0`, `w_de_k=3.0` | 132.783 / 133.779 / 131.795 | 0.86945 / 0.01067 | 20,816 / 39,916 | DEV only; omitted from candidate lock |
| 2 | `H8f_orth_sqrelu_r60` | `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0` | 131.958 / 134.068 / 129.881 | 0.87168 / 0.01067 | 25,976 / 49,610 | DEV only; omitted from candidate lock |
| 2 | `H8h_orth_sqrelu_r60_c16` | `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `nl_coef_rank=16` | 131.865 / 134.009 / 129.755 | 0.87143 / 0.01067 | 23,152 / 44,422 | DEV only; omitted from candidate lock |
| 2 | `H8d_orth_relu_r50` | `orth_ctx_mode='relu'`, `orth_ctx_rank=50`, `alpha_nl_mult=8.0` | 131.861 / 133.918 / 129.836 | 0.87168 / 0.01067 | 25,116 / 47,996 | DEV only; omitted from candidate lock |
| 2 | `H8g_orth_sqrelusnr_r60` | `orth_ctx_mode='sq_relu_snr'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0` | 131.828 / 134.026 / 129.665 | 0.87162 / 0.01067 | 25,976 / 49,620 | DEV only; omitted from candidate lock |
| 2 | `H2f_sp8_wsp6` | `spike_z=8.0`, `wiener_spike_z=6.0` | 131.827 / 132.753 / 130.907 | 0.87120 / 0.00996 | 20,816 / 39,899 | DEV only; omitted from candidate lock |
| 2 | `H8e_orth_snr_r50` | `orth_ctx_mode='snr'`, `orth_ctx_rank=50`, `alpha_nl_mult=8.0` | 131.788 / 133.758 / 129.846 | 0.87123 / 0.01067 | 25,116 / 48,046 | DEV only; omitted from candidate lock |
| 2 | `H2e_sp6_wsp5` | `spike_z=6.0`, `wiener_spike_z=5.0` | 131.672 / 132.307 / 131.041 | 0.87105 / 0.01067 | 20,816 / 39,964 | DEV only; omitted from candidate lock |
| 2 | `H13a_em_pred` | `em_sel='pred'` | 131.590 / 133.677 / 129.535 | 0.87119 / 0.01067 | 20,816 / 39,911 | DEV only; omitted from candidate lock |
| 2 | `BASE_V2P_SMALL` | Incumbent settings | 131.569 / 133.625 / 129.545 | 0.87103 / 0.01067 | 20,816 / 39,925 | DEV incumbent reference |
| 2 | `R2_S4_rankcal_w015` | `cis_mode='eb'`, `clip_floor=True`, `eb_c=1.0`, `wiener=0.15`, `w_mu=0.05`, `spike_z=4.0`, `wiener_spike_z=3.0`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `norm_k=True`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `nl_coef_rank=16`, `em_sel='pred'` | 131.141 / 128.083 / 134.272 | 0.86676 / 0.00996 | 23,152 / 44,405 | DEV only; omitted from candidate lock |
| 2 | `H13c_em_snr` | `em_sel='snr'` | 131.057 / 133.325 / 128.828 | 0.87088 / 0.01067 | 20,816 / 40,075 | DEV only; omitted from candidate lock |
| 2 | `H13b_em_loocv` | `em_sel='loocv'` | 131.011 / 133.557 / 128.513 | 0.87126 / 0.01138 | 20,816 / 39,973 | DEV only; omitted from candidate lock |
| 2 | `R1_S4_rankcal_w0` | `cis_mode='eb'`, `clip_floor=True`, `eb_c=0.5`, `wiener=0.0`, `w_mu=0.05`, `w_pair_state=4.0`, `w_ps_snr=4.0`, `w_snr_k=3.0`, `norm_k=True`, `orth_ctx_mode='sq_relu'`, `orth_ctx_rank=60`, `alpha_nl_mult=6.0`, `nl_coef_rank=16`, `em_sel='pred'` | 129.964 / 126.014 / 134.039 | 0.86506 / 0.00925 | 23,152 / 44,417 | DEV only; omitted from candidate lock |
| 3 | `V3_sp10_wsp7` | Anchor with `spike_z=10.0`, `wiener_spike_z=7.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.953 / 133.808 / 134.097 | 0.87018 / 0.01067 | 23,152 / 44,417 | DEV only; omitted from candidate lock |
| 3 | `V3_lam_epi_15` | Anchor with `lam_epi=15.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.940 / 134.384 / 133.498 | 0.87024 / 0.01067 | 23,152 / 44,443 | DEV only; omitted from candidate lock |
| 3 | `V3_sp8_wsp6` | Anchor with `spike_z=8.0`, `wiener_spike_z=6.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.886 / 133.549 / 134.223 | 0.87015 / 0.01067 | 23,152 / 44,407 | DEV only; omitted from candidate lock |
| 3 | `V3_sqrelu_r80_c16_a3` | Anchor with `orth_ctx_mode='sq_relu_snr'`, `orth_ctx_rank=80`, `nl_coef_rank=16`, `alpha_nl_mult=3.0` | 133.870 / 134.522 / 133.222 | 0.87048 / 0.01067 | 23,472 / 45,026 | DEV only; omitted from candidate lock |
| 3 | `V3_anchor_fullnl` | Anchor with `nl_coef_rank=0` | 133.866 / 134.589 / 133.147 | 0.87076 / 0.01067 | 25,976 / 49,623 | DEV only; omitted from candidate lock |
| 3 | `V3_sqrelu_r60_a15` | Anchor with `orth_ctx_rank=60`, `nl_coef_rank=16`, `alpha_nl_mult=1.5` | 133.841 / 134.511 / 133.174 | 0.87044 / 0.01067 | 23,152 / 44,421 | DEV only; omitted from candidate lock |
| 3 | `V3_bal_ps3_snr3_a03` | Anchor with `w_pair_state=3.0`, `w_ps_snr=3.0`, `w_snr_k=3.0`, `w_de_k=1.5`, `alpha_base=0.03`, `alpha_k=0.4` | 133.837 / 134.590 / 133.088 | 0.87070 / 0.01067 | 23,152 / 44,418 | DEV only; omitted from candidate lock |
| 3 | `V3_sqrelu_r60_a25` | Anchor with `orth_ctx_rank=60`, `nl_coef_rank=16`, `alpha_nl_mult=2.5` | 133.833 / 134.514 / 133.155 | 0.87046 / 0.01067 | 23,152 / 44,422 | DEV only; omitted from candidate lock |
| 3 | `V3_aniso25_a03` | Anchor with `aniso_beta=2.5`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.831 / 134.437 / 133.227 | 0.87031 / 0.01067 | 23,152 / 44,452 | DEV only; omitted from candidate lock |
| 3 | `V3_bal_ps6_snr5_a03` | Anchor with `w_pair_state=6.0`, `w_ps_snr=6.0`, `w_snr_k=5.0`, `w_de_k=2.0`, `alpha_base=0.03`, `alpha_k=0.35` | 133.824 / 134.420 / 133.231 | 0.87028 / 0.01067 | 23,152 / 44,455 | DEV only; omitted from candidate lock |
| 3 | `V3_aniso17_a03` | Anchor with `aniso_beta=1.7`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.824 / 134.432 / 133.219 | 0.87028 / 0.01067 | 23,152 / 44,434 | DEV only; omitted from candidate lock |
| 3 | `V3_anchor_c16` | Anchor | 133.819 / 134.521 / 133.122 | 0.87048 / 0.01067 | 23,152 / 44,426 | DEV only; omitted from candidate lock |
| 3 | `V3_m400_r16` | Anchor with `emergent_m=400`, `emergent_rank=16`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.800 / 134.439 / 133.165 | 0.87049 / 0.01067 | 19,752 / 38,110 | DEV only; omitted from candidate lock |
| 3 | `V3_m800_r16` | Anchor with `emergent_m=800`, `emergent_rank=16`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.795 / 134.411 / 133.181 | 0.87018 / 0.01067 | 26,552 / 50,767 | DEV only; omitted from candidate lock |
| 3 | `V3_a025_ak030` | Anchor with `alpha_base=0.025`, `alpha_k=0.3`, `alpha_nl_mult=3.0`, `alpha_orth_mult=25.0` | 133.794 / 134.281 / 133.309 | 0.86996 / 0.01067 | 23,152 / 44,406 | DEV only; omitted from candidate lock |
| 3 | `V3_bal_ps25_snr25` | Anchor with `w_pair_state=2.5`, `w_ps_snr=2.0`, `w_snr_k=2.5`, `w_de_k=1.0`, `alpha_base=0.04`, `alpha_k=0.5` | 133.774 / 134.686 / 132.869 | 0.87106 / 0.01067 | 23,152 / 44,454 | DEV only; omitted from candidate lock |
| 3 | `V3_oddeven_r80_c20` | Anchor with `orth_ctx_mode='odd_even_snr'`, `orth_ctx_rank=80`, `nl_coef_rank=20`, `alpha_nl_mult=3.0` | 133.773 / 134.847 / 132.708 | 0.87104 / 0.01067 | 24,136 / 46,277 | DEV only; omitted from candidate lock |
| 3 | `V3_oddeven_r80_c16` | Anchor with `orth_ctx_mode='odd_even_snr'`, `orth_ctx_rank=80`, `nl_coef_rank=16`, `alpha_nl_mult=4.0` | 133.748 / 134.792 / 132.711 | 0.87090 / 0.01067 | 23,472 / 45,021 | DEV only; omitted from candidate lock |
| 3 | `V3_a020_ak025_ao20` | Anchor with `alpha_base=0.02`, `alpha_k=0.25`, `alpha_nl_mult=2.5`, `alpha_orth_mult=20.0` | 133.736 / 134.152 / 133.321 | 0.86978 / 0.01067 | 23,152 / 44,402 | DEV only; omitted from candidate lock |
| 3 | `V3_bal_ps8_snr6_a025` | Anchor with `w_pair_state=8.0`, `w_ps_snr=8.0`, `w_snr_k=6.0`, `w_de_k=2.0`, `alpha_base=0.025`, `alpha_k=0.3` | 133.722 / 134.265 / 133.181 | 0.87008 / 0.01067 | 23,152 / 44,441 | DEV only; omitted from candidate lock |
| 3 | `V3_oddeven_r60_c16` | Anchor with `orth_ctx_mode='odd_even_snr'`, `orth_ctx_rank=60`, `nl_coef_rank=16` | 133.704 / 134.800 / 132.617 | 0.87102 / 0.01067 | 23,152 / 44,439 | DEV only; omitted from candidate lock |
| 3 | `V3_RC_sys015` | Anchor with `beta_sys=0.15`, `w_mu=0.05`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.684 / 134.821 / 132.556 | 0.87028 / 0.01067 | 23,257 / 44,952 | DEV only; omitted from candidate lock |
| 3 | `V3_lam_epi_6` | Anchor with `lam_epi=6.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.412 / 134.398 / 132.433 | 0.87033 / 0.01067 | 23,152 / 44,434 | DEV only; omitted from candidate lock |
| 3 | `V3_RC_sys030` | Anchor with `beta_sys=0.3`, `w_mu=0.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.266 / 134.939 / 131.613 | 0.86976 / 0.00996 | 23,257 / 44,933 | DEV only; omitted from candidate lock |
| 3 | `V3_RC_eb1_w015_sp5` | Anchor with `eb_c=1.0`, `wiener=0.15`, `spike_z=5.0`, `wiener_spike_z=4.0`, `w_mu=0.05`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 131.608 / 128.392 / 134.903 | 0.86640 / 0.00925 | 23,152 / 44,422 | DEV only; omitted from candidate lock |
| 3 | `BASE_V2P_SMALL` | `cis_mode='none'`, `clip_floor=False`, `orth_ctx_mode='none'`, `em_sel='raw'`, `norm_k=False` | 131.569 / 133.625 / 129.545 | 0.87103 / 0.01067 | 20,816 / 39,925 | DEV incumbent reference |
| 3 | `V3_RC_eb07_w0_sp4` | Anchor with `eb_c=0.7`, `wiener=0.0`, `spike_z=4.0`, `w_mu=0.0`, `beta_sys=0.15`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 130.279 / 126.300 / 134.384 | 0.86445 / 0.00782 | 23,257 / 44,879 | DEV only; omitted from candidate lock |
| 3 | `V3_RC_eb05_w0_wmu0` | Anchor with `eb_c=0.5`, `wiener=0.0`, `w_mu=0.0`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 130.199 / 125.917 / 134.627 | 0.86451 / 0.00853 | 23,152 / 44,402 | DEV only; omitted from candidate lock |
| 4 | `C1_lam15_sp10_m600` | Anchor with `lam_epi=15.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 134.051 / 133.746 / 134.358 | 0.87012 / 0.01067 | 23,152 / 44,399 | DEV only; omitted from candidate lock |
| 4 | `C2_lam20_sp10_m600` | Anchor with `lam_epi=20.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 134.041 / 133.677 / 134.407 | 0.87008 / 0.01067 | 23,152 / 44,439 | DEV only; omitted from candidate lock |
| 4 | `C4_lam20_sp10_m400` | Anchor with `lam_epi=20.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `emergent_m=400`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 134.032 / 133.682 / 134.384 | 0.87027 / 0.01067 | 19,752 / 38,144 | Locked Small; missed symmetry and Panel-B significance |
| 4 | `C3_lam25_sp10_m600` | Anchor with `lam_epi=25.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 134.000 / 133.615 / 134.387 | 0.87005 / 0.01067 | 23,152 / 44,410 | DEV only; omitted from candidate lock |
| 4 | `C8_lam20_bal3_sp10_m4` | Anchor with `lam_epi=20.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `emergent_m=400`, `w_pair_state=3.0`, `w_ps_snr=3.0`, `w_snr_k=3.0`, `w_de_k=1.5`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 133.997 / 133.764 / 134.229 | 0.87063 / 0.01067 | 19,752 / 38,164 | DEV only; omitted from candidate lock |
| 4 | `C6_lam20_bal25_sp10` | Anchor with `lam_epi=20.0`, `spike_z=10.0`, `wiener_spike_z=7.0`, `w_pair_state=2.5`, `w_ps_snr=2.0`, `w_snr_k=2.5`, `w_de_k=1.0`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 133.955 / 133.793 / 134.117 | 0.87067 / 0.01067 | 23,152 / 44,448 | DEV only; omitted from candidate lock |
| 4 | `C5_lam20_m400_nosp` | Anchor with `lam_epi=20.0`, `emergent_m=400`, `alpha_base=0.03`, `alpha_k=0.35`, `alpha_nl_mult=3.0` | 133.913 / 134.328 / 133.500 | 0.87039 / 0.01067 | 19,752 / 38,121 | DEV only; omitted from candidate lock |
| 4 | `C7_lam20_bal3_m400` | Anchor with `lam_epi=20.0`, `emergent_m=400`, `w_pair_state=3.0`, `w_ps_snr=3.0`, `w_snr_k=3.0`, `w_de_k=1.5`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 133.880 / 134.423 / 133.340 | 0.87078 / 0.01067 | 19,752 / 38,106 | DEV only; omitted from candidate lock |
| 4 | `C9_lam20_oddeven_m400` | Anchor with `lam_epi=20.0`, `emergent_m=400`, `orth_ctx_mode='odd_even_snr'`, `orth_ctx_rank=80`, `nl_coef_rank=16`, `w_pair_state=3.0`, `w_ps_snr=3.0`, `w_snr_k=3.0`, `w_de_k=1.5`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 133.847 / 134.717 / 132.983 | 0.87108 / 0.01067 | 20,072 / 38,708 | Locked Balanced; two promotions and a PerturBench rejection |
| 4 | `BASE_V2P_SMALL` | `cis_mode='none'`, `clip_floor=False`, `orth_ctx_mode='none'`, `em_sel='raw'`, `norm_k=False` | 131.569 / 133.625 / 129.545 | 0.87103 / 0.01067 | 20,816 / 39,925 | DEV incumbent reference |
| 4 | `RC1_lam20_eb07_w0_s15` | Anchor with `lam_epi=20.0`, `emergent_m=400`, `eb_c=0.7`, `wiener=0.0`, `spike_z=4.0`, `w_mu=0.0`, `beta_sys=0.15`, `w_pair_state=3.0`, `w_ps_snr=2.0`, `w_snr_k=2.5`, `w_de_k=1.0`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 130.020 / 125.998 / 134.170 | 0.86476 / 0.00782 | 19,857 / 38,565 | DEV only; omitted from candidate lock |
| 4 | `RC2_lam20_eb05_w0_s20` | Anchor with `lam_epi=20.0`, `emergent_m=400`, `eb_c=0.5`, `wiener=0.0`, `w_mu=0.0`, `beta_sys=0.2`, `w_pair_state=2.5`, `w_ps_snr=2.0`, `w_snr_k=2.5`, `w_de_k=1.0`, `alpha_base=0.03`, `alpha_k=0.4`, `alpha_nl_mult=3.0` | 129.824 / 126.097 / 133.662 | 0.86463 / 0.00711 | 19,857 / 38,596 | Locked RankCal; failed CosRank gate |

Original archive locators and SHA-256 digests (dossier Part 1 §7). These research archive filenames identify historical evidence outside the release checkout.

- Round 1: `runs/round1_results.json`, archive SHA-256 `c4b5955e8634f8c93dcbf29ee36c600e5a918453fd955e6237a88fd455b0aad5`.
- Round 2: `runs/round2_results.json`, archive SHA-256 `f35dcf2133039d992bbdc15e4779922b02d21ee581220fc0f830e0e18b423659`.
- Round 3: `runs/round3_results.json`, archive SHA-256 `e5cc2145e56d0e7839b4993b56e281c41f82750c1af01814839daaedf261daa6`.
- Round 4: `runs/round4_results.json`, archive SHA-256 `f7402a30a44a85352f3a5ddd845d8282bc1914e4da6beff688f6c0ec1c54885f`.

#### Earlier Norman GPU search and frontier transfer

The earlier GPU experiment reported that 73.7% of all-gene error and 64.0% of DE20 error sat outside the original 105-mode singles basis. It also isolated two small-support weaknesses. Entry-wise variance estimates attenuated cis and low-count signals, and a common isotropic ridge underfit high-signal modes or overfit noisy tail modes. Gene-level shrinkage, singular-value shrinkage, multiple expression views, and mode-specific regularization followed from those observations. The raw GPU baseline and official CPU DEV evaluation used separate numerical paths.

<a id="table-a3"></a>

**Table A3. Earlier Norman sweep stages and transfer decisions.** Dossier Part 5 §§1–3 and the sealed small-model receipt preserved there establish the historical results, while Part 4 §2 and `norman/results_norman_external.json` cover frontier transfer. [Norman research record](../docs/norman/RESEARCH_RECORD.md)

| Stage or entrant | Change and metric | Outcome |
| --- | --- | --- |
| Original v2 expression baseline | GPU DEV 127.374 and official CPU DEV 127.582; sealed 138.564. The GPU sweep’s k=0 row scored 108.101. | Reference. |
| N1 | 378 configurations of gene-level empirical Bayes and SVD-Wiener denoising; best DEV 130.239, k=0 110.99. | Denoising retained. Cosine-gated saturation, discordant potency, Bliss terms and per-fold learned saturation failed to improve the fixed 0.30 coefficient. |
| N3 | 400 configurations of anisotropic ridge and Laplacian/identity-by-RBF kernel views; best DEV 131.538. | Kernel and mode-dependent regularization advanced. |
| Boundary search and compact head | The report identifies `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35`, `aniso_beta=2.0`, `alpha_base=0.05`, `alpha_k=0.60`, and `alpha_orth_mult=35.0` among the compact branch settings. The final 600-gene, rank-16 official CPU fit scored DEV 131.569. | Sealed 147.649, including all-gene 136.688 and DE20 159.490. Confirmed as the historical compact champion. |
| Full emergent head | 10,623 genes, rank 86: DEV 132.833 versus 131.569 for the compact head; about 922,818 parameters and 1.8 MB FP16. | Dropped. The development gain did not warrant the roughly 44-fold parameter increase. |
| N4 symmetric neural residual | Three-seed GPU LayerNorm/SiLU MLP with 64 hidden units, AdamW and dropout; k=50 DEV 153.995 against kernel-only 154.002. | Dropped. The extra residual did not improve the DEV comparator. |
| Frontier compact entrant | Matched Panel-B L2 2.2635 versus original v2 2.2978 and additive 2.8759. Paired comparison with v2: 70.2% wins and p=1.494e−12. PerturBench cosine 0.8611 and CosRank 0.0114 in this run. | Compact model advanced for expression error; the nearest-neighbour rank issue remained. |
| Frontier rank-calibrated probe | Remove Wiener shrinkage, lower empirical Bayes scale to 0.5. Panel-B L2 2.2767. PerturBench RMSERank 0.0139 and centroid accuracy 0.9861, compared with ADD’s 0.0143 and 0.9857. | Partial rank improvement. CosRank reached 0.0088, above additive’s 0.0058. The later Norman rank-calibrated model is a distinct record. |

The report’s boundary-stage total of 234 and the standalone Round 2 result metadata of 197 are different archive scopes. Their one-to-one correspondence is unavailable. The overall report describes more than 1,050 configurations; the retained V2+ result files are top lists and Pareto lists. No row-level metric is assigned to runs missing from those lists. A recipe may recur across lists under a different comparison; separate rows do not imply distinct configurations.

<a id="table-a4"></a>

**Table A4. Every individual earlier Norman configuration retained in the V2+ summary archives.** Parameter overrides are shown as recorded. The same numerical values can occur with different recipes. The Pareto estimate columns are DEV research estimates, and the historical sealed footprint above uses the frozen CPU receipt. These rows are DEV-only unless the report explicitly ties one to the locked confirmation.

| Archived list row | Recorded recipe | DEV / all / DE20 | Decision scope |
| --- | --- | --- | --- |
| Round 1 baseline | GPU reference | 127.374 / 124.136 / 130.696 | DEV reference |
| R1/top20 1 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5` | 131.5382 / 130.923 / 132.157 | Retained on DEV, no separately linked sealed row |
| R1/top20 2 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=2.0`, `w_cos=0.5`, `w_prd=3.0`, `w_ic=2.5`, `w_rbf=0.5`, `w_rbf05=0.5`, `w_lap=1.0`, `w_irbf=0.0` | 131.2517 / 130.969 / 131.535 | Retained on DEV, no separately linked sealed row |
| R1/top20 3 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0` | 131.0798 / 130.802 / 131.358 | Retained on DEV, no separately linked sealed row |
| R1/top20 4 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=2.0`, `w_cos=1.0`, `w_prd=2.0`, `w_ic=1.5`, `w_rbf=0.5`, `w_rbf05=0.5`, `w_lap=0.0`, `w_irbf=0.0` | 131.0798 / 130.802 / 131.358 | Retained on DEV, no separately linked sealed row |
| R1/top20 5 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=1.5`, `w_cos=0.5`, `w_prd=3.0`, `w_ic=3.0`, `w_rbf=0.5`, `w_rbf05=1.0`, `w_lap=0.5`, `w_irbf=1.0` | 131.0436 / 131.297 / 130.79 | Retained on DEV, no separately linked sealed row |
| R1/top20 6 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0` | 131.0376 / 130.614 / 131.462 | Retained on DEV, no separately linked sealed row |
| R1/top20 7 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=2.5`, `w_cos=0.5`, `w_prd=2.0`, `w_ic=2.0`, `w_rbf=0.0`, `w_rbf05=0.5`, `w_lap=1.5`, `w_irbf=1.0` | 131.0059 / 131.393 / 130.62 | Retained on DEV, no separately linked sealed row |
| R1/top20 8 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=1.0` | 130.9663 / 130.532 / 131.402 | Retained on DEV, no separately linked sealed row |
| R1/top20 9 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=3000`, `emergent_rank=40`, `orth_id_boost=0.0` | 130.9516 / 131.308 / 130.596 | Retained on DEV, no separately linked sealed row |
| R1/top20 10 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=1.0` | 130.9192 / 130.345 / 131.496 | Retained on DEV, no separately linked sealed row |
| R1/top20 11 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=3000`, `emergent_rank=40`, `orth_id_boost=0.0` | 130.9055 / 131.117 / 130.694 | Retained on DEV, no separately linked sealed row |
| R1/top20 12 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=3000`, `emergent_rank=40`, `orth_id_boost=1.0` | 130.9015 / 131.17 / 130.634 | Retained on DEV, no separately linked sealed row |
| R1/top20 13 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=3000`, `emergent_rank=40`, `orth_id_boost=1.0` | 130.8525 / 130.979 / 130.726 | Retained on DEV, no separately linked sealed row |
| R1/top20 14 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=25.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0` | 130.8419 / 130.346 / 131.339 | Retained on DEV, no separately linked sealed row |
| R1/top20 15 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=1500`, `emergent_rank=30`, `orth_id_boost=0.0` | 130.8323 / 131.557 / 130.112 | Retained on DEV, no separately linked sealed row |
| R1/top20 16 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=1500`, `emergent_rank=30`, `orth_id_boost=1.0` | 130.7986 / 131.48 / 130.121 | Retained on DEV, no separately linked sealed row |
| R1/top20 17 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=1500`, `emergent_rank=30`, `orth_id_boost=0.0` | 130.7852 / 131.365 / 130.208 | Retained on DEV, no separately linked sealed row |
| R1/top20 18 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=15.0`, `emergent_m=1500`, `emergent_rank=30`, `orth_id_boost=1.0` | 130.7491 / 131.288 / 130.212 | Retained on DEV, no separately linked sealed row |
| R1/top20 19 · `N3_kern` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=10.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0`, `w_id=2.0`, `w_cos=1.0`, `w_prd=2.0`, `w_ic=3.0`, `w_rbf=0.0`, `w_rbf05=0.0`, `w_lap=2.0`, `w_irbf=2.0` | 130.7437 / 131.27 / 130.22 | Retained on DEV, no separately linked sealed row |
| R1/top20 20 · `N23_orth` | `eb_c=2.5`, `gene_mix=0.5`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0`, `gamma_disc=0.0`, `gamma_bliss=0.0`, `power_cos=1.0`, `aniso_beta=0.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=4.0`, `learn_gammas=False`, `lam_epi=5.0`, `emergent_m=10623`, `emergent_rank=86`, `orth_id_boost=0.0` | 130.7345 / 130.972 / 130.497 | Retained on DEV, no separately linked sealed row |
| Round 2 best full head | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8331 / 134.6 / 131.089 | DEV high-capacity reference |
| R2/pareto 1 · `pareto` | `em_m=600`, `em_r=16`, `est_params=20216` | 131.4242 / 133.521 / 129.36 | Retained on DEV, no separately linked sealed row |
| R2/pareto 2 · `pareto` | `em_m=600`, `em_r=24`, `est_params=25704` | 131.8154 / 133.671 / 129.986 | Retained on DEV, no separately linked sealed row |
| R2/pareto 3 · `pareto` | `em_m=1200`, `em_r=16`, `est_params=29816` | 131.381 / 133.627 / 129.172 | Retained on DEV, no separately linked sealed row |
| R2/pareto 4 · `pareto` | `em_m=1200`, `em_r=24`, `est_params=40104` | 131.83 / 133.818 / 129.872 | Retained on DEV, no separately linked sealed row |
| R2/pareto 5 · `pareto` | `em_m=2000`, `em_r=16`, `est_params=42616` | 131.3395 / 133.677 / 129.043 | Retained on DEV, no separately linked sealed row |
| R2/pareto 6 · `pareto` | `em_m=2000`, `em_r=24`, `est_params=59304` | 131.8271 / 133.902 / 129.784 | Retained on DEV, no separately linked sealed row |
| R2/pareto 7 · `pareto` | `em_m=3000`, `em_r=16`, `est_params=58616` | 131.3174 / 133.7 / 128.977 | Retained on DEV, no separately linked sealed row |
| R2/pareto 8 · `pareto` | `em_m=3000`, `em_r=24`, `est_params=83304` | 131.8249 / 133.953 / 129.73 | Retained on DEV, no separately linked sealed row |
| R2/pareto 9 · `pareto` | `em_m=5000`, `em_r=16`, `est_params=90616` | 131.2822 / 133.706 / 128.902 | Retained on DEV, no separately linked sealed row |
| R2/pareto 10 · `pareto` | `em_m=10623`, `em_r=8`, `est_params=94912` | 130.5916 / 133.37 / 127.871 | Retained on DEV, no separately linked sealed row |
| R2/pareto 11 · `pareto` | `em_m=10623`, `em_r=12`, `est_params=137748` | 130.9651 / 133.54 / 128.44 | Retained on DEV, no separately linked sealed row |
| R2/pareto 12 · `pareto` | `em_m=10623`, `em_r=16`, `est_params=180584` | 131.2061 / 133.632 / 128.824 | Retained on DEV, no separately linked sealed row |
| R2/pareto 13 · `pareto` | `em_m=10623`, `em_r=86`, `est_params=922818` | 132.8331 / 134.6 / 131.089 | Retained on DEV, no separately linked sealed row |
| R2/top10 1 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8331 / 134.6 / 131.089 | Retained on DEV, no separately linked sealed row |
| R2/top10 2 · `R2_kern` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35`, `gamma=0.3`, `gamma_cos=0.0` | 132.8331 / 134.6 / 131.089 | Retained on DEV, no separately linked sealed row |
| R2/top10 3 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.5`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8296 / 134.599 / 131.083 | Retained on DEV, no separately linked sealed row |
| R2/top10 4 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.2`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8248 / 134.598 / 131.075 | Retained on DEV, no separately linked sealed row |
| R2/top10 5 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=15.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8207 / 134.492 / 131.17 | Retained on DEV, no separately linked sealed row |
| R2/top10 6 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.05`, `alpha_k=1.0`, `alpha_orth_mult=15.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8184 / 134.453 / 131.204 | Retained on DEV, no separately linked sealed row |
| R2/top10 7 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=0.9`, `alpha_base=0.05`, `alpha_k=0.6`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8175 / 134.596 / 131.063 | Retained on DEV, no separately linked sealed row |
| R2/top10 8 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.5`, `alpha_base=0.1`, `alpha_k=0.8`, `alpha_orth_mult=15.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8164 / 134.491 / 131.163 | Retained on DEV, no separately linked sealed row |
| R2/top10 9 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.5`, `alpha_base=0.05`, `alpha_k=1.0`, `alpha_orth_mult=15.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8141 / 134.452 / 131.196 | Retained on DEV, no separately linked sealed row |
| R2/top10 10 · `R2_aniso` | `w_id=1.0`, `w_cos=0.5`, `w_prd=4.0`, `w_ic=2.0`, `w_rbf=1.0`, `w_rbf05=1.0`, `w_lap=1.0`, `w_irbf=0.5`, `aniso_beta=1.8`, `alpha_base=0.05`, `alpha_k=1.0`, `alpha_orth_mult=25.0`, `lam_epi=10.0`, `eb_c=2.0`, `gene_mix=0.95`, `wiener=0.35` | 132.8107 / 134.985 / 130.671 | Retained on DEV, no separately linked sealed row |
| Round 3 best anisotropy | `beta=2.8`, `aom=35.0` | 132.828 / 134.946 / 130.744 | DEV regularization reference |
| R3/pareto 1 · `pareto` | `em_m=600`, `topk=0`, `params=61440`, `est_kb=90.0` | 132.2522 / 133.934 / 130.592 | Retained on DEV, no separately linked sealed row |
| R3/pareto 2 · `pareto` | `em_m=1000`, `topk=0`, `params=96240`, `est_kb=141.0` | 132.3687 / 134.135 / 130.625 | Retained on DEV, no separately linked sealed row |
| R3/pareto 3 · `pareto` | `em_m=1500`, `topk=0`, `params=139740`, `est_kb=204.7` | 132.4714 / 134.307 / 130.661 | Retained on DEV, no separately linked sealed row |
| R3/pareto 4 · `pareto` | `em_m=2000`, `topk=0`, `params=183240`, `est_kb=268.4` | 132.5452 / 134.432 / 130.685 | Retained on DEV, no separately linked sealed row |
| R3/pareto 5 · `pareto` | `em_m=10623`, `topk=100`, `params=17840`, `est_kb=38.7` | 131.442 / 132.361 / 130.529 | Retained on DEV, no separately linked sealed row |
| R3/pareto 6 · `pareto` | `em_m=10623`, `topk=200`, `params=26440`, `est_kb=63.9` | 131.3332 / 132.067 / 130.604 | Retained on DEV, no separately linked sealed row |
| R3/pareto 7 · `pareto` | `em_m=10623`, `topk=400`, `params=43640`, `est_kb=114.3` | 131.212 / 131.746 / 130.68 | Retained on DEV, no separately linked sealed row |
| R3/pareto 8 · `pareto` | `em_m=10623`, `topk=800`, `params=78040`, `est_kb=215.1` | 131.2647 / 131.636 / 130.895 | Retained on DEV, no separately linked sealed row |
| R3/pareto 9 · `pareto` | `em_m=2000`, `topk=200`, `params=28440`, `est_kb=66.9` | 131.54 / 132.545 / 130.543 | Retained on DEV, no separately linked sealed row |
| R3/pareto 10 · `pareto` | `em_m=2000`, `topk=400`, `params=45640`, `est_kb=117.2` | 131.834 / 132.885 / 130.792 | Retained on DEV, no separately linked sealed row |

Original archived summaries were located through dossier Part 5 §4.

- `norman/sweep_r1_results.json` SHA-256 `283ed4d9cfedcd1b9c961d44af8c26d5969e3fe5f59f71596cd7ee7139188016`.
- `norman/sweep_r2_results.json` SHA-256 `71f0faa0c871898968bb3b10751156342cc6f455c555781f2799c7d7c7a15c58`.
- `norman/sweep_r3_results.json` SHA-256 `fca609cb7f61d0119f6817bf25b1d99a3e88adad81290f6b18c453d0614f8f55`.

The symmetry failure is material to interpretation. In the original implementation the near-zero pair-state Laplacian argument amplified addition-order differences, giving Balanced approximately `5.3e−10` and the Small confirmation approximately `2.95e−10`. The lock required a residual below `1e−12`. The archived Balanced canonicalization sorts the unordered pairs before evaluating kernels and measured exact zero change on already sorted pairs. Small’s reported score of 148.714 clears the score component, while its locked symmetry test and Panel-B significance test do not. The later rank-calibration probe likewise remains rejected at its locked metric threshold even though the inner-CV rank improved. [Locked protocol](../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.md) · [Confirmation](../docs/norman/receipts/confirm_results_seed0.json) · [Audit](../docs/norman/receipts/audit_results.json)

### A.2 Growth in human screens and yeast

The human few-shot experiment ledger and the yeast SGA matrix experiments address different prediction tasks. The human results use error ratios to the MID rule or a specified comparator. The yeast results use assay-scale fitness RMSE, an index relative to multiplicative fitness, and genetic-interaction ranking. Each row below retains its own evaluation regime.

<a id="table-a-2a"></a>

**Table A.2a. Human growth pilot register.** The initial pilot names follow the historical paper, with confirmation subtests from dossier part 6, Opal-Bench `NEGATIVE_RESULTS.md` at `0d9a995`. Hash prefixes identify the registration rows in that negative-results record. The aggregate error and design details for the pre-ensemble experiments are in [the historical negative findings](../docs/research/negative_findings.md#release-research).

| Pilot | Stage and lock prefix | Candidate or change | Outcome and quantitative record |
| --- | --- | --- | --- |
| 1 | Development, `a4891082` | Transfer K562 residuals to Jurkat using singles only | Failed. The rank-based transfer tied the 7-feature rule at 0.000991 in the reported comparison. |
| 1b | Development, `eaf8c414` | Repeat residual transfer with fixed penalty | Failed. The reported rank-8/rank-4 comparison spans a tie at 0.000991 and a loss at 0.001021, against a noise floor near 0.000578. Separate fitted coefficients were not retained in the public report. |
| 2 | Development, `0eb0db35` | Pool a 7-parameter rule and a 369-parameter MLP across held-out labs | Failed. The rule lost to MIN by 73.0% and won 8 of 30 cohorts. The MLP lost by 2.4%. |
| 3c | Development, `944dcc31` | Select a simple rule from the singles distribution | Failed. Loss was 19.4% over MIN, with 3 of 30 wins, despite improving on the constant training rule by 35.7%. |
| 3a | Development, `6276b58f` | Mix rules using 25 or 50 target pair labels | Failed the gate. Reported gains over label-picked baselines were 12.5–13.0%, driven by Ito. |
| 3b | Development, `ebd3ee19` | Fit MLP and residual terms for held-out sibling Ito lines | Failed. The historical paper reports the improvement range jointly with Pilot 4 and supplies no separately recoverable effect for this row. |
| 4 | Development, `358b5b0d` | Apply per-pair empirical Bayes shrinkage to carried-over interactions | Failed. The joint Pilot 3b/4 range was 3.9–16.6% versus interaction carry-over and the intervals crossed zero. |
| 5 | Development, `62e772c6` | Test EB-N and EB-SEL on Shen 2017 | Both failed. The registered question and verdict survived. Candidate-level errors did not. |
| 6 | Confirmation 1, `bf4efa7b` | Freeze ATLAS-MID for Dede and CHyMErA | Passed the recorded transfer subtest, improving on MID by 27.8%; this was a specific nuclease comparison. |
| 6 | Confirmation 2, `bf4efa7b` | Require positive cross-lab rank agreement in every line | Failed that separate criterion. The dossier ledger gives the outcome and no individual line statistics for this subtest. |
| 7 | Confirmation 3, `665367cf` | Transfer the frozen atlas to SPIDR CRISPRi | Failed. MID was 1.91× better in the negative ledger. The historical paper also reports about 3× worse error than MIN. These use different comparators. |
| 8 | Confirmation 4, `c74da6f3` | Check ATLAS-MID transfer in in4mer, AbbVie, and SLC | Failed. The ledger gives the verdict. Restricted laboratory result rows remain undisclosed. |
| 8 | Confirmation 5, `c74da6f3` | Check the MIN rule for CRISPRi | Passed the historical criterion. The result is classified as a rule check. No individual result from a restricted study is reproduced here. |
| 8 | Confirmation 6, `c74da6f3` | Ask whether the atlas improves synthetic-lethal AUROC | Failed the registered criterion. The dossier supplies no transferable single-cohort effect estimate for this subtest. |
| 9 | Confirmation 7, `1cc1c8e8` | Require ATLAS-MID to beat seven alternatives on a reserved screen | Failed. Restricted per-screen outcomes are withheld. |
| 9 | Confirmation 8, `1cc1c8e8` | Compare between-lab agreement with within-lab agreement | Failed the registered subtest. No restricted per-screen outcome is reproduced. |
| 9 | Confirmation 9, `1cc1c8e8` | Compare between-lab agreement with the K562 replicate ceiling | Passed the historical subtest. The study-level aggregate is described in the original negative-results ledger. |
| 9 | Confirmation 10, `1cc1c8e8` | Test whether matching the same cell raises agreement by less than 0.10 | Inconclusive and recorded as a failure. |
| Embedding and flexible models | Exploratory | GBDT, MLP, Geneformer, scGPT and GenePT embedding probes | MIN and MID remained stronger on raw zero-shot MSE. Interaction ranking exceeded chance in 16 of 19 labs, a distinct endpoint. |

<a id="table-a-2b"></a>

**Table A.2b. Baseline and ensemble development decisions.** The detailed study chronology and gate table in Section 4.1 carry the confirmation results. The [default model card](../docs/model_card.md) records the implementation and its errata. Earlier candidate-level fit objects and the complete lifetime registration ledger do not accompany the public files.

| Candidate family | What changed | Recorded outcome |
| --- | --- | --- |
| Low-budget technology prior | Prior indexed by screen technology at small calibration budgets | Failed the registered gate; individual effect estimates are not recovered here. |
| Zero-shot meta-priors | Infer the functional prior before observing target pairs | Failed. The model card records 1.247× MID for the earlier zero-shot candidate. |
| Atlas-removal trials | Drop the lookup term from atlas-based presets | Exceeded the allowed loss. Separate configuration scores are unavailable. |
| Pair-derived singles and lost-lab fixes | Regenerate singles from pair data and repair missing-lab behavior in separate trials | Both classes failed their development gates. Individual scores are not archived here. |
| CRISPRi MIN at five labels | Change the low-budget CRISPRi anchor to MIN | Failed the adoption gate. Its historical zero-label rule check was a different test. |
| ITO21 fixes | Two attempts targeted ITO21 | Both failed. The recoverable summary does not distinguish their individual settings or scores. |
| Globally asymmetric interval | Change the interval shape for strong negatives | Coverage improved by 0.089 against the required 0.10. |
| Early adaptive Tukey | Vary the cutoff with calibration support | Failed its adoption gate. The larger cutoff later harmed corruption robustness in Cycle 2. |
| Historical fixed Tukey release | Extend Huber fitting with fixed Tukey weighting | 0.9993× the no-Tukey variant clean and 0.953× under 10% corruption. Development informed selection, and the pass bar was clarified after the cutoff was seen. |
| Corrected BURGOLD25 retrain | Replace the incorrect pre-fix table used by the historical baseline | Aggregate 1.0023× cleared the 1.005 bound. NAJM18, ITO21 and SPIDR25 exceeded the 1.02 per-lab cap, reaching 1.097×, 1.061× and 1.028×. |
| Five-seed baseline ensemble | Average historical fits over seeds | Formal development rule passed on only 1 of 10 sets; the earlier improvement claim was withdrawn. |
| Cycle 1 | Add orthogonalized warm start, richer priors, mixture-of-labs prior and adaptive Tukey | 0 of 7 candidates passed. Best mixed prior scored 0.5108 against 0.5252. The linear oracle and cross-fitted gene effects at 0.3821 and 0.3145 were ceiling studies. Their errors do not estimate a deployable few-shot predictor. |
| Cycle 2 | Train on orthogonalized, standardized epistasis with open biological priors | Best development result 0.4867, compared with 0.5252. Every candidate missed the gross-corruption rule, scoring 1.017–1.043× the prior comparator. |
| Cycle 3 | Expand biological features, restore fixed Tukey and simplify the prior | All three candidates cleared development. The leading 0.4748 fit then missed the GSE290153 external confirmation. |
| Cycle 4 | Expand the network and expression features and restrict training to clean16 | 0.4529 on development with all internal gates met. External GSE343308 failed both criteria at 1.061× and 1.095× baseline clean and corrupted. |
| Cycle 5 | Diagnose prior covariance collapse and restore a MID-centred epistasis parametrization | 0.4378 development. FORD23 corroborated robustness at 0.9645× baseline under corruption and missed the clean gate at 1.0049×. |
| Cycle 6 | Seven-tree-member warm start and nine Bayesian degrees-of-freedom blocks | GSE272884 clean 0.4974 and corrupted 0.5473 passed. The zero-label ratio was 1.5632 pooled and failed the 1.020 gate. |
| Cycle 7 | Guard the zero-shot MID anchor and widen the tuning grid | Passed the zero-shot and corruption tests on GSE215347. Clean error 0.8485 trailed the 0.8318–0.8374 comparators, and a separate internal sign-flip stress case missed its guard. |
| Cycle 8 | Combine the bounded grid with a conditional zero-shot MID correction | Promoted. Clean16 scored 0.42968; all six internal gates and all three GSE154112 criteria passed. Two of the four confirmation screens still lost on mean clean error. |
| Cycle 5 reference models | Reimplement ParalogMap RF, TL iGeneCombo, GAIN MLP, and Ahlmann-Eltze foundation model ridge on clean16 | All four trailed the nine-feature baseline in this retrospective protocol, by 10.4–17.6% clean and 21.2–27.7% under corruption. Individual FORD23 and GSE154112 records use different evidence scopes. |
| Feature availability | Populate 17, 29 or all 84 features while holding the warm-start fit fixed | Clean K-shot errors were 0.4986, 0.4953 and 0.4297. This research-box ablation measures inference feature availability; it cannot validate retraining with the incomplete public feature recipe. |

<a id="table-a-2c"></a>

**Table A.2c. Six-study development work after the initial growth suite.** These are development comparisons under the protocols in the [negative findings record](../docs/research/negative_findings.md). Fresh draws probe dependence on calibration choices within the same studies. The [residual-correction receipt](../docs/research/residual_correction_replay.json) and [gate record](../docs/research/residual_correction_gates.json) supply the later locked comparisons.

| Candidate or control | What changed | Measured tradeoff and decision |
| --- | --- | --- |
| Compact warm start | Restrict to the 17 available features | Pooled error 0.5912 vs 0.5905 for the frozen model, with 9.9% worse five-label error. Matched ridge still won on HORLBECK18 and SLC25. |
| Transferred covariance | Move nested or cross-fitted calibration covariance between studies | Nested prior improved 0.9%, while its paired interval 0.958–1.020 crossed parity. Later cross-fit scored 0.65104 versus 0.64600 diagonal and 0.58152 half-kernel. |
| Richer symmetric features | Broaden the symmetric kernel basis | 0.57232 vs 0.56836 for the selected kernel. |
| Projected booster and smooth ridge | Add constrained tree and smoothed ridge blocks | Combined gain 0.37% missed 2%; tree alone gained 0.04%, and smooth ridge raised error 4.64%. |
| Episodic adaptation | Fit episodic calibration on source-task draws | 0.58211 vs 0.56836, and 5.14% worse at five labels. |
| Contamination-aware calibration | Fit a contamination component, then test blends and probability gating | Standalone clean loss rose 3.07%. The initial blend helped random and shared-gene stress by 8.85% and 5.30%. With the stronger kernel, clean errors rose 1.28%; probability gating still lost 0.81%. |
| Pair atlas controls | Add cross-lab pair lookups and test raw, shuffled and purged controls | Clean gain fell from 7.18% to 0.76% when the two highest-overlap studies were excluded. Purging target pairs erased the difference between atlas on and off predictions. |
| Two-curve calibration | Use two response curves instead of the atlas calibration | DEDE20 regressed by 2.67%, the recurring-pair interval crossed parity, and Gaussian weighting worsened random stress. |
| Six-curve calibration | Add shape flexibility after pair purging | Pooled gain of 2.21% had an interval crossing parity. DEDE20 was 6.41% worse and noise scaling raised worst-study error 8.4%. |
| Scale-invariant refinement | Make calibration insensitive to a consistent change of assay scale | Roughly 0.8% pooled improvements passed development gates; subsets and some stress regimes regressed. Retained for development comparisons. |
| Adaptive tree amplitude | Fit calibration-dependent tree amplitude | Improvements of 1.15% and 1.19% missed the 5% target; five-label corruption error rose 3.24%. |
| Source-trained joint correction and robust likelihood | Transfer correction jointly or use a more robust observation model | Joint correction raised clean loss 1.72% and 2.60%. A later challenger improved stress 5.35% and 3.33% with clean gains below 1%, an interval crossing parity, and a worse maximum study loss. |
| Variance-based pair selection | Choose measured pairs from estimated variance | Five-example losses fell 5.72% and 5.00%, but pooled gains were only 1.20% and 0.86%, with worse high-budget error and an SLC25 regression. |
| Five selected pairs then random filling | Keep first selected pairs and fill larger budgets randomly | Pooled gains reached 2.21% and 2.25%. Standard 50-label error rose 0.093%, above the no-regression rule. |
| Switch back to scale at 50 labels | Restore the scale predictor at the largest budget | Original draws improved about 2.4%. Fresh intervals crossed parity, the 4.40% purged small-budget gain missed 4.5%, and SLC25 rose 1.20% against a 1% cap. |
| Leverage-discounted selection | Discount selected candidate pairs by leverage | Pooled gains 2.28–2.83%, with HORLBECK18 losses of 1.22–3.24%. The 4.39% locked purged five-label gain missed 4.5%, though later draws passed. |
| Feature-distribution coverage | Choose pairs by kernel herding | Helped HORLBECK18 and raised pooled error by 1.22–2.33%; it also failed shared-gene stress on fresh draws. |
| Source-trained lower-tail residual correction | Predict residual location and adjust the weight of lower-tail predictions | Gains of 2.72% and 2.42% fell short of 5%. Recurring-pair error rose 0.93%, fresh pair-purged error missed its bound, and one study supplied 67–77% of the gains. |
| Residual-scale, tail-only, stacking and likelihood variants | Test separate correction components and alternative stacks or likelihoods | Simple residual scaling raised random-stress error 40.33%; tail-only raised it 4.07% despite cleaner scores. Other variants did not pass both clean and stress requirements. |
| Frozen low-budget interval and ranking check | Transfer uncertainty radius and rank strong negatives | Historical baseline strong-negative coverage was around 0.33 for nominal 90% intervals, and locked-test ranking did not beat MID. |

<a id="table-a-2d"></a>

**Table A.2d. Earlier yeast Frontier stages.** G2-A is held-out pair prediction. G2-B holds out query strains. The archive sources are dossier part 4, Stage 2a `growth/results_growth_external.json` and Stage 2b `growth/results_growth_v2_aniso.json`, and the accompanying research report (section 3A). The Stage 2a JSON excerpt ends within G2-B, so the earlier tree results there are transcribed from the report. — denotes an unavailable field.

| Stage and protocol | Candidate or comparator | What changed | RMSE | GI Pearson r | Gzip bytes | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 2a G2-A | Multiplicative | Physical colony-fitness anchor | 0.06292 ± 0.00058 | 0.0000 | — | Reference |
| 2a G2-A | Additive | Sum-relative-fitness anchor | 0.06351 ± 0.00055 | 0.0294 | — | Reference |
| 2a G2-A | MID | Singles-based anchor | 0.06562 ± 0.00061 | -0.0249 | — | Reference |
| 2a G2-A | Singles-Ridge | Ridge fit using singles | 0.06260 ± 0.00058 | 0.0451 | — | Simple fit |
| 2a G2-A | Initial Frontier growth model | Analytic ALS and spline with regularization parameter 5.0 | 0.06021 ± 0.00062 | 0.3054 | 50,211 | Trailed the tree baselines on G2-A |
| 2a G2-A | RandomForest | 100 trees | 0.05841 ± 0.00055 | 0.4117 | 11,124,041 | Tree baseline |
| 2a G2-A | HistGradientBoosting | 300 iterations | 0.05719 ± 0.00056 | 0.4162 | 546,054 | Leading Stage 2a baseline on G2-A |
| 2a G2-B | Multiplicative | Physical anchor without query information | 0.06284 | 0.0000 | 0 | Reference |
| 2a G2-B | RandomForest | Tree fit evaluated on unseen queries | 0.06246 | 0.0729 | — | Best of the two tree baselines |
| 2a G2-B | HistGradientBoosting | Boosted tree fit on unseen queries | 0.06258 | 0.0407 | — | Trailed RandomForest |
| 2b G2-A | Aniso-r32 | Anisotropic spectral fit, 32 retained components | 0.05376 ± 0.00048 | 0.5145 | 95,926 | Inherited comparator for the next study |
| 2b G2-A | Aniso-r16 | Anisotropic spectral fit, 16 retained components | 0.05544 ± 0.00047 | 0.4697 | 49,852 | Smaller Pareto option from Stage 2b |
| 2b G2-B | Aniso-r32 | Anisotropic spectral fit, 32 retained components | 0.06236 ± 0.00357 | 0.0907 | 91,761 | Inherited comparator for the next study |
| 2b G2-B | Aniso-r16 | Anisotropic spectral fit, 16 retained components | 0.06236 ± 0.00357 | 0.0907 | 47,829 | Smaller Pareto option from Stage 2b |

<a id="table-a-2e"></a>

**Table A.2e. Final yeast model and split audit ledger.** The [sealed receipt](../docs/growth/receipts/results_growth_v3_frontier.json) reports the five G2-A fold results and three strict comparison fits under `G2A_unseen_pair` and `G2A_strict_unordered_orf`. Four G2-B metric rows and the separate head footprint are recorded under `G2B_coldstart_ppi`. Reported benchmark gzip counts describe fitted fold artifacts.

| Protocol | Candidate or subset | What changed | RMSE | GI Pearson r | Gzip bytes | Verdict or evidence class |
| --- | --- | --- | ---: | ---: | ---: | --- |
| G2-A | Aniso-r32 | Earlier anisotropic comparator | 0.05376 ± 0.00048 | 0.5145 | 95,962 | Baseline |
| G2-A | Opal-Growth | Full-spectrum Wiener completion plus dual-sided profile correlation | 0.05005 ± 0.00051 | 0.6019 | 251,299 | H-A1 promoted |
| G2-A | Compact-r64 | Distill the fitted CoComplex matrix into rank-64 int8 factors | 0.05102 ± 0.00045 | 0.5826 | 87,059 | H-A2 promoted |
| G2-A | Tiny-r32 | Distill into rank-32 int8 factors | 0.05250 ± 0.00043 | 0.5501 | 45,014 | H-A3 promoted |
| G2-A | Rank-128 distillation | Larger int8 factor candidate | 0.05027 ± 0.00049 | 0.5973 | 172,966 | Recorded Pareto point, no release artifact |
| G2-A grouped ORFs | Aniso-r32 | Earlier anisotropic comparator | 0.05411 ± 0.00050 | 0.5054 | — | Reciprocal-pair leakage audit |
| G2-A grouped ORFs | Opal-Growth | Full-spectrum Wiener completion plus dual-sided profile correlation | 0.05046 ± 0.00053 | 0.5930 | — | Reciprocal-pair leakage audit |
| G2-A grouped ORFs | Compact-r64 | Distill the fitted CoComplex matrix into rank-64 int8 factors | 0.05144 ± 0.00052 | 0.5732 | — | Reciprocal-pair leakage audit |
| G2-B | No-PPI Aniso-r32 | No external graph for held-out queries | 0.06236 ± 0.00357 | 0.0906 | 2,400 | Baseline |
| G2-B | ColdStart-PPI | Propagate observed residuals over the external query graph | 0.05949 ± 0.00326 | 0.3129 | 219,312 | H-B1 promoted, local fit |
| G2-B | ColdStart-PPI, non-overlapping ORFs | Query ORF absent from the array library | 0.05300 ± 0.00307 | 0.2366 | — | Leakage audit |
| G2-B | ColdStart-PPI, overlapping ORFs | Query ORF also appears in the array library | 0.06807 ± 0.00392 | 0.3734 | — | Overlap audit |

The parametric ColdStart head contains 1,209 parameters and accounts for 2,667 gzip bytes. Its full inference state includes the residual bank and is the row used for full footprint comparison.

<a id="table-a-2f"></a>

**Table A.2f. Human-to-yeast transfer diagnostic and gate record.** The original results are in dossier part 4, Stage 2a `growth/results_growth_external.json` under `protocol_G1_cross_species_transfer`. The exact transfer evaluation is the [final Growth receipt](../docs/growth/receipts/results_growth_v3_frontier.json) under `G1_transfer`. The thresholds are in the [locked protocol](../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.md).

| Comparator or change | k = 0 RMSE | k = 20 RMSE | k = 100 RMSE | k = 500 RMSE | What the result supports |
| --- | ---: | ---: | ---: | ---: | --- |
| Multiplicative | 0.06292385749939415 | — | — | — | Physical yeast anchor and reference for the literal zero-shot bound. |
| Additive | 0.06352 | — | — | — | Separate yeast baseline. |
| MID | 0.06562 | — | — | — | Human-growth anchor degraded when carried over directly. |
| MIN | 0.07671 | — | — | — | Simpler reference with larger yeast error. |
| Human prior, raw | 0.07049 | — | — | — | Human calibration transferred poorly. |
| Shipped earlier human baseline, transferred directly | 0.06562 | 0.06934 ± 0.00931 | 0.06507 ± 0.00159 | 0.06512 ± 0.00043 | Lost to multiplicative at every budget. The earlier human fit tested here is the historical 496-parameter baseline. |
| Remove nearly collinear GBM predictor | — | 0.06718 ± 0.00675 | — | — | Improved the numerical stability of the low-budget fit but did not reach the reference. |
| Hardcoded strain shrinkage | — | — | +0.00063 | +0.00126 | Reported RMSE added by under-shrinking the gene/strain term at these budgets. |
| Global five-parameter oracle | 0.06260 | — | — | — | In-sample signal diagnostic. Its estimated MSE improvement is 0.000040 against estimated small-sample variance 0.000792 for an unshrunk four-parameter fit at k = 20. |
| Multiplicative anchor and tightly shrunk transfer | 0.06292385749939415 | 0.06321 ± 0.00046 | 0.06331 ± 0.00077 | 0.06291 ± 0.00024 | REJECT. Observed zero-shot error exceeds the literal 0.06292 limit. The dossier synopsis rounded the error and labelled it a pass; the exact receipt overrides that label. |

<a id="table-a-2g"></a>

**Table A.2g. Yeast development candidates and archived gaps.** Dossier part 4, section 3B documents the early Frontier development negatives. The [Growth research record](../docs/growth/RESEARCH_RECORD.md) documents the later development trials. The per-wave candidate roster, run ordering, full sweep output and per-candidate metrics for unlisted settings cannot be recovered from the handoff. The dossier names exploration for Waves 1, 2, 3a, 3c and 4, plus dedicated G1 and quick exploration scripts. Only reported experiments are assigned outcomes below.

| Development candidate | Change | Measurement and decision |
| --- | --- | --- |
| Multiplicative power scaling | Raise the physical anchor to a fitted power | RMSE 0.05447 → 0.05580; discarded before confirmation. |
| Per-gene partner-fitness slopes | Permit strain-specific slopes against partner fitness | Hurt G2-A and G2-B. Individual outcome values are absent. |
| Boosted analytic residual | Add 30 depth-4 trees on top of ALS and spline | RMSE 0.05447 → 0.05491, AUROC 0.8328 → 0.8218 and AUPR 0.3114 → 0.3097. It added 35 KB and also hurt cold-start. |
| Heteroscedastic replicate SD / EM | Reweight combinations by the reported replicate standard deviation | RMSE 0.05255 → 0.05339; AUPR 0.3619 → 0.3387. High SD coincided with stronger negative GI, consistent with attenuation of those cases under reweighting. |
| Full row/column normalization | Use `gamma = 1.0` | GI Spearman 0.3992 and AUROC 0.8598 improved, while RMSE 0.05353 and AUPR 0.3358 degraded. Partial normalization used `gamma = 0.40`. |
| Positive-semidefinite PPR kernel ridge | Replace Nadaraya-Watson propagation with kernel ridge | RMSE 0.05806, GI r 0.2958; Nadaraya-Watson 0.05742 and 0.3276 on the same development comparison. |
| Sick-mutant activity scaling | Set positive sick-mutant correction | Rank-32 ALS improved 0.05412 → 0.05401, while combination with Wiener completion hurt. The latter error is unrecorded. |
| Adaptive Marchenko–Pastur edge | Adapt shrinkage strength to spectrum and data density | Proposed after the stress-test failure. No confirmatory or development score establishes a remedy. |

<a id="table-a-2h"></a>

**Table A.2h. Growth stress conditions and structural replay checks.** Values come from the [sealed Growth audit fields](../docs/growth/receipts/results_growth_v3_frontier.json). Stress tests perturb one fold. Fitness and genetic-interaction correlations are evaluated on different quantities.

| Condition | Analytic comparator RMSE | CoComplex RMSE | Analytic comparator GI r | CoComplex GI r | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| Training label noise, SD 0.02 | 0.05405 | 0.05132 | 0.5080 | 0.5750 | CoComplex lower error |
| Training label noise, SD 0.05 | 0.05687 | 0.05906 | 0.4500 | 0.4289 | CoComplex higher error |
| Training label noise, SD 0.10 | 0.06969 | 0.08849 | 0.2844 | 0.1761 | CoComplex higher error |
| Retain 50% of training pairs | 0.05745 | 0.05583 | 0.3994 | 0.4590 | CoComplex lower error |
| Retain 25% of training pairs | 0.06047 | 0.06016 | 0.2658 | 0.3046 | CoComplex lower error |
| Retain 10% of training pairs | 0.06311 | 0.06374 | 0.0832 | 0.0744 | CoComplex higher error |
| Test single-fitness noise, SD 0.02 | 0.06012 | 0.05673 | 0.4031 | 0.4921 | CoComplex lower error |
| Shuffle training-residual identity | — | 0.06666 | — | -0.0019 | Near-null ranking, AUROC 0.5004 and AUPR 0.0233. |

The reciprocal-pair grouping audit is distinct from the permutation check. Grouping keeps the 8,814 reciprocal unordered ORF pairs together across folds; shuffling indicates that residual identity must match the assay to carry signal. The [release checkpoint manifest](../release-assets/growth/manifest.json) records the local fold replay on the 407,046 unique query–array cells. The row-order correction averages repeated residuals in new inputs. The pinned Kuzmin rows contain no duplicates, and all 20 checked G2 folds match the receipt within the recorded numerical tolerance.

### A.3 Chemical combinations

NCI-ALMANAC measures percent growth for each row of a two-drug dose matrix. Synergy correlation evaluates the growth residual relative to the NCI expected-growth anchor. The two Scenario B splits hold out matrices; Scenario C holds out pairs entirely. These are separate generalization tasks.

The chemical sequence introduced a raw drug–cell table, damped its updates, replaced it with a low-rank fit, added per-pair dose splines, accelerated the spline implementation, tested two richer surfaces, and tried a development-only repair. The archived evidence below states when a result is missing. Earlier Frontier results are quoted from the dossier because those receipts are outside this checkout.

<a id="table-a-3a"></a>

**Table A.3a. Chemical evidence inventory.**

| Evidence | Exact locator | Scope |
| --- | --- | --- |
| Bench 3 comparators | Dossier Part 4 §4A, rows marked Bench 3 | Published summary metrics. |
| Stage 3a | Dossier Part 4, Chem External, `chem/results_chem_external.json` | Locked raw drug–cell model, B Primary and C. |
| Stage 3b | Dossier Part 4, Chem Bugfix, `chem/results_chem_v2.json` | Locked damped update, B Primary and C. |
| Stage 3c | Dossier Part 4, Chem LowRank, `chem/results_chem_v3_lr.json` | Locked low-rank replacement, B Primary and C. |
| Stage 3d | Dossier Part 4, Chem Spline, `chem/results_chem_v4_spline.json` | Locked spline comparison on all three splits, including tree baselines rerun on B Balanced. |
| Stage 3e | [Sealed scores](../docs/chem/receipts/results_chem_v5_surface.json), [preregistration](../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md) and [lock](../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json) | Windows seed-0 score and corruption record. |
| Stage 3e Linux audit | [Seed 0](../docs/chem/receipts/bitexact_seed0.json) and [seed 999](../docs/chem/receipts/bitexact_seed999.json) | Full H1 fold RMSE comparison; H2/H3 fold-0 prediction hashes. |
| Development registry | Dossier Part 3 §7 and [research record](../docs/chem/RESEARCH_RECORD.md), runners `diag_residuals.py`, `dev_explore_p1.py` through `dev_explore_p5.py`, `dev_profile_fast.py`, and `dev_stage3f_fix.py` | Runner configurations identify candidates. Missing outputs preclude a candidate-level score or verdict. |
| Release checkpoint | [Manifest](../release-assets/chem/manifest.json) and [archive checksums](../release-assets/chem/SHA256SUMS.txt) | All-data inference refit, separate from sealed evaluation. |

#### Earlier Frontier stages and comparator results

RMSE is mean ± fold standard deviation where reported. The growth Pearson, growth Spearman, and synergy Pearson columns measure different outcomes. Node counts are listed for the two refit tree ensembles on B Balanced. The two raw drug–cell models had lower C RMSE than the later spline, but both had higher Primary RMSE than the physical null. The low-rank term improved Primary over both raw-table variants without beating the tree baselines. The spline subsequently beat both trees on all three reported splits but took longer to predict on B Balanced.

<a id="table-a-3b"></a>

**Table A.3b. Earlier chemical Frontier split results and baselines.**

| Split | Entrant | RMSE | Pearson | Spearman | Synergy r | Parameters or nodes | Gzip bytes or reported size | Fit s | Predict ms | Source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| B Primary | NCI expected growth | 10.584 ± 0.480 | 0.9752 | 0.9470 | 0.0000 | 0 | 0 | — | — | Bench 3 |
| B Primary | Older Opal chemical baseline | 9.753 ± 0.465 | 0.9784 | 0.9493 | 0.3740 | 2,121 | — | 2.22 | — | Bench 3 |
| B Primary | RandomForest | 9.221 ± 0.455 | 0.9807 | 0.9531 | 0.4895 | — | ≈4.2 MB | 8.88 | 200.5 | Bench 3 |
| B Primary | HistGradientBoosting | 8.932 ± 0.481 | 0.9819 | 0.9557 | 0.5263 | — | ≈351 KB | 66.89 | 1,130 | Bench 3 |
| B Primary | Raw drug–cell table | 10.666 ± 0.578 | 0.9743 | 0.9364 | 0.3244 | 14,271 | 28,646 | 4.15 | 413.8 | Stage 3a |
| B Primary | Damped Jacobi drug–cell table | 10.617 ± 0.575 | 0.9745 | 0.9367 | 0.3273 | 14,271 | 28,651 | 4.58 | 398.1 | Stage 3b |
| B Primary | Low-rank drug–drug term | 9.365 ± 0.480 | 0.9802 | 0.9534 | 0.4526 | 9,651 | 20,208 | 4.94 | 476.2 | Stage 3c |
| B Primary | Spline reference | 8.912 ± 0.467 | 0.9821 | 0.9560 | 0.5317 | 12,527 | 25,966 | 5.38 | 625.1 | Stage 3d |
| B Balanced | RandomForest (rerun) | 9.102 ± 0.095 | 0.9814 | 0.9548 | 0.5101 | 165,610 | 4,257,814 | 5.22 | 59.4 | Stage 3d |
| B Balanced | HistGradientBoosting (rerun) | 8.677 ± 0.070 | 0.9831 | 0.9572 | 0.5677 | 9,150 | 359,419 | 3.11 | 122.3 | Stage 3d |
| B Balanced | Spline reference | 8.531 ± 0.087 | 0.9837 | 0.9592 | 0.5804 | 12,527 | 25,956 | 5.72 | 564.9 | Stage 3d |
| C | NCI expected growth | 10.583 ± 0.501 | 0.9756 | 0.9470 | 0.0000 | 0 | 0 | — | — | Bench 3 |
| C | Older Opal chemical baseline | 9.916 ± 0.512 | 0.9779 | — | 0.3214 | 2,121 | — | 1.45 | — | Bench 3 |
| C | RandomForest | 9.839 ± 0.540 | 0.9783 | — | 0.3484 | — | ≈4.2 MB | 6.02 | — | Bench 3 |
| C | HistGradientBoosting | 9.683 ± 0.465 | 0.9790 | — | 0.3827 | — | ≈351 KB | 28.75 | — | Bench 3 |
| C | Raw drug–cell table | 9.570 ± 0.537 | 0.9795 | 0.9533 | 0.4122 | 12,907 | 26,112 | 4.64 | 407.1 | Stage 3a |
| C | Damped Jacobi drug–cell table | 9.572 ± 0.539 | 0.9795 | 0.9533 | 0.4116 | 12,907 | 26,078 | 4.18 | 406.2 | Stage 3b |
| C | Low-rank drug–drug term | 9.639 ± 0.532 | 0.9791 | 0.9530 | 0.3920 | 8,287 | 17,681 | 4.17 | 434.4 | Stage 3c |
| C | Spline reference | 9.612 ± 0.537 | 0.9793 | 0.9532 | 0.3979 | 10,543 | 22,319 | 5.32 | 597.4 | Stage 3d |

Stage 3d reports 10,543 parameters and 22,319 gzip bytes for the C spline, whereas the Stage 3e C fast-path receipt records 10,559 and 22,350. The receipts preserve their own footprint counts. The differences do not change RMSE and neither footprint is the all-data release archive size. Stage 3d's peak RSS was 5,652.7 MB compared with 4,686.2 MB in the later Linux Stage 3e report. The zero RSS field in the Windows score receipt does not establish peak memory.

The Stage 3d pair–cell ALS trial found a flat spectrum after removing a 16-feature pair spline. The reported largest singular values were 155.8, 140.0, 132.8, 124.9, and 122.5. Low regularization gave inner-development RMSE 9.22–9.64. The anisotropic sweep with regularization 150–800 gave 8.618–8.621 and no gain. The team dropped the unconstrained pair–cell table. The individual earlier Frontier development runs are missing from the dossier, so the reported ranges stand without an inferred grid.

#### Stage 3e sealed results, numerical agreement, and verdicts

H1 retained the spline predictors and precomputed lookups for indexed evaluation. H2 used a compact Rational Quadratic dose kernel with potency and cytotoxic features, expanded drug/cell blocks, a four-term drug–cell surface, a per-pair spline, and a symmetric CP factorization. H3 enlarged the kernel and interactions and added expected-growth-modulated cell and tensor terms. The [locked hypotheses](../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.md) give the exact architecture and fit constants.

<a id="table-a-3c"></a>

**Table A.3c. Chemical H1–H3 sealed Windows accuracy and resources.**

| Split | Entrant | RMSE | Pearson | Spearman | Synergy r | Parameters | Gzip bytes | Windows fit s | Windows predict ms | Windows symmetry max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B Primary | H1 Opal-Chem | 8.912 ± 0.467 | 0.9821 | 0.9560 | 0.5317 | 12,527 | 25,961 | 5.20 | 53.2 | 2.84e-14 |
| B Primary | H2 Opal-Chem-Surface-Lite | 8.923 ± 0.485 | 0.9820 | 0.9548 | 0.5373 | 33,834 | 67,854 | 67.47 | 237.0 | 2.84e-14 |
| B Primary | H3 Opal-Chem-Surface | 8.920 ± 0.483 | 0.9820 | 0.9549 | 0.5401 | 80,546 | 147,145 | 94.19 | 476.7 | 4.26e-14 |
| B Balanced | H1 Opal-Chem | 8.531 ± 0.087 | 0.9837 | 0.9592 | 0.5804 | 12,527 | 25,936 | 5.41 | 50.1 | 2.84e-14 |
| B Balanced | H2 Opal-Chem-Surface-Lite | 8.214 ± 0.081 | 0.9849 | 0.9608 | 0.6208 | 33,834 | 68,368 | 67.26 | 226.5 | 4.26e-14 |
| B Balanced | H3 Opal-Chem-Surface | 8.132 ± 0.086 | 0.9852 | 0.9615 | 0.6306 | 80,546 | 149,079 | 93.53 | 474.0 | 4.26e-14 |
| C | H1 Opal-Chem | 9.612 ± 0.537 | 0.9793 | 0.9532 | 0.3979 | 10,559 | 22,350 | 5.32 | 39.2 | 2.84e-14 |
| C | H2 Opal-Chem-Surface-Lite | 9.296 ± 0.548 | 0.9806 | 0.9551 | 0.4614 | 31,866 | 65,004 | 67.18 | 200.6 | 4.26e-14 |
| C | H3 Opal-Chem-Surface | 9.235 ± 0.548 | 0.9809 | 0.9554 | 0.4725 | 76,610 | 141,375 | 93.69 | 439.8 | 2.84e-14 |

<a id="table-a-3d"></a>

**Table A.3d. Chemical fast-path timing and numerical agreement by platform.**

| Split | Windows reference → fast (ms) | Linux reference → fast (ms) | Windows max abs. prediction diff. | Linux max abs. prediction diff. | Linux symmetry max |
| --- | ---: | ---: | ---: | ---: | ---: |
| B Primary | 543.4 → 53.2 | 639.3 → 39.5 | 1.71e-13 | 1.71e-13 | 5.68e-14 |
| B Balanced | 570.9 → 50.1 | 591.6 → 39.9 | 1.71e-13 | 1.85e-13 | 2.84e-14 |
| C | 536.0 → 39.2 | 620.5 → 30.5 | 1.71e-13 | 1.71e-13 | 5.68e-14 |

H1 passed the locked ceilings for reference deviation (`<1e-11`), pair symmetry (`<1e-12`), and mean prediction latency (`<100 ms`). Compared with the spline reference on the same platform, speedups ranged from 10.2× to 20.3×. The 59.4 ms RandomForest and 122.3 ms HistGradientBoosting times are B Balanced reruns. The nonzero fast–reference deviations describe agreement to numerical tolerance.

<a id="table-a-3e"></a>

**Table A.3e. Chemical surface promotion gates and outcomes.**

| Entrant | B Primary gate | B Balanced gate | C gate | Other recorded criteria and verdict |
| --- | --- | --- | --- | --- |
| H2 Surface-Lite | 8.923 vs `<8.812`, fail | 8.214 vs `<8.381`, pass | 9.296 vs `<9.462`, pass | Windows mean prediction on Balanced was 226.5 ms against `<150 ms`. It beat both tree means on all three splits and its footprint passed. Cross-seed raw-hash evidence is partial. **Reject.** |
| H3 Surface | 8.920 vs `<8.712`, fail | 8.132 vs `<8.281`, pass | 9.235 vs `<9.362`, pass | It beat Lite on all three mean RMSEs, met the required margin against the prior C best of 9.570, and its footprint passed. Cross-seed raw-hash evidence is partial. **Reject.** |

Both surfaces improved on the spline in every B Balanced and C fold. On Primary the full surface improved folds 1 and 4, regressed folds 0 and 2, and changed little on fold 3. The mean Primary loss is decisive under the locked all-three-split criterion.

<a id="table-a-3f"></a>

**Table A.3f. Chemical fold-level RMSE on all Stage 3e splits.**

| Split | Entrant | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B Primary | H1 Opal-Chem | 8.992297 | 9.123429 | 8.850042 | 9.505950 | 8.085905 |
| B Primary | H2 Opal-Chem-Surface-Lite | 9.118459 | 9.029233 | 8.921769 | 9.507535 | 8.037530 |
| B Primary | H3 Opal-Chem-Surface | 9.095770 | 9.021014 | 8.939736 | 9.506869 | 8.037355 |
| B Balanced | H1 Opal-Chem | 8.547571 | 8.603038 | 8.499109 | 8.624554 | 8.381342 |
| B Balanced | H2 Opal-Chem-Surface-Lite | 8.225282 | 8.294144 | 8.184618 | 8.291576 | 8.074317 |
| B Balanced | H3 Opal-Chem-Surface | 8.144199 | 8.212311 | 8.091805 | 8.222055 | 7.989127 |
| C | H1 Opal-Chem | 10.425437 | 10.007422 | 9.003165 | 9.502568 | 9.123479 |
| C | H2 Opal-Chem-Surface-Lite | 10.210295 | 9.568561 | 8.706237 | 9.174140 | 8.820718 |
| C | H3 Opal-Chem-Surface | 10.136988 | 9.525554 | 8.630498 | 9.120315 | 8.762121 |

The frozen Linux audit records zero H1 fold-RMSE difference across all three five-fold splits and six matching raw prediction hashes for the two surfaces on fold 0. RMSE equality and raw-vector equality are different checks. These receipts establish their recorded scope and do not establish prediction equality across machines or BLAS thread counts. The leakage audit reported zero held-out matrix-group overlap in both B splits and zero held-out pair-group overlap in C. Embeddings, dose normalization, and kernel statistics were estimated within the training indices.


#### Chemical development registry and dead ends

The candidate names in this registry are the locators in the development runners listed by the research record. Where the report gives only an aggregate, the table does not assign a per-candidate measurement. Candidate-level output logs for most runner rows are unavailable, so those rows record tests and recipe changes without verdicts.

<a id="table-a-3g"></a>

**Table A.3g. Chemical development configurations and negative findings.**

| Stage or runner | Archive configuration | Change | Recovered outcome |
| --- | --- | --- | --- |
| Residual diagnostics | Spline residual decomposition | Partition residual variability within and between matrices | 74.5% within-matrix and 25.5% between-matrix. This motivated modeling dose response. |
| Residual diagnostics | Multi-study replicate assay | Measure replicate variation | Median standard deviation 6.028 on the replicate subset. |
| Residual diagnostics | Expected-growth strata | Compare cytotoxic, intermediate, and high expected-growth regimes | Cytotoxic RMSE 12.055 versus 7.811 for expected growth ≥50. The report quotes negative biases of −0.892 and −1.839. Intermediate-stratum result unavailable. |
| Residual diagnostics | Expected-growth formula discrepancy | Compare NCI expected growth with a piecewise singles formula | RMSE 5.344 between expected-growth values, motivating use of the formula discrepancy as a feature. |
| Residual diagnostics | Simple drug–cell residual mean | Add shrunken residual means by drug and cell | Per-setting scores unavailable. |
| Residual diagnostics | HistGradientBoosting residual probe | Probe the nonlinear growth residual | Individual scores unavailable. The later feature-set probe supplied the qualitative gaps below. |
| Development pass 1 | `0_v4_baseline_fast` | Fast spline control | The reported multiview comparison used reference RMSE 8.5829 for B and 9.1095 for C. Separate runner output unavailable. |
| Development pass 1 | `1_phys_only` | Potency and growth-regime features | Separate score unavailable. |
| Development pass 1 | `2_multiview_svd` | Column-centered monotherapy views with scaling and slopes | B 8.5921 and C 9.1318, worse than the reported reference on both. Dropped. |
| Development pass 1 | `3_dc_k1_lam50` | Scalar drug–cell residual term | Separate score unavailable. |
| Development pass 1 | `4_dc_k4_lam80` | Expand drug–cell terms to a small dose surface | Separate score unavailable. |
| Development pass 1 | `5_dc_k8_lam120` | Widen drug–cell basis and strengthen shrinkage | Separate score unavailable. |
| Development pass 1 | `6_dc_k8_bcd3` | Refit the wider drug–cell term in three blockwise passes | Separate score unavailable. |
| Development pass 1 | `7_dd_k6_bcd3` | Add a richer drug–drug bilinear basis | Separate score unavailable. |
| Development pass 1 | `8_pair_rich_bcd3` | Expand the per-pair spline and change its shrinkage | Separate score unavailable. |
| Development pass 1 | `9_add_pc_r4` | Add a compact cell-PC term to per-pair interactions | Carried to pass 2 as its reference. Separate score unavailable. |
| Development pass 1 | `10_add_pc_r8` | Widen cell-PC term with stronger shrinkage | Separate score unavailable. |
| Development pass 2 | `A_base_p1_best` | Reuse the preceding reference configuration | Separate score unavailable. |
| Development pass 2 | `B_dc14_lam180` | Expand drug–cell basis with stronger regularization | Separate score unavailable. |
| Development pass 2 | `C_dc14_lam250_dd10` | Change drug–cell shrinkage and grow the drug–drug surface | Separate score unavailable. |
| Development pass 2 | `D_surf_v2` | Refine dose surface and adjust drug–cell penalty | Separate score unavailable. |
| Development pass 2 | `E_pair_aniso_pceg` | Anisotropic per-pair shrinkage and expected-growth modulation of cell PCs | Carried to the residual probe. Separate score unavailable. |
| Development pass 2 | `F_add_cp3_r12` | Add a symmetric drug–drug–cell CP term | Separate score unavailable. |
| Development pass 2 | `G_clip_floor` | Test a physical lower floor | Separate score unavailable. |
| Development pass 3 | `1_dose_only` | Fit residual trees on the symmetric dose/fitness block | Report attributes about 62% of the nonlinear gap to the pure dose block. Separate B and C probe scores unavailable. |
| Development pass 3 | `2_dose+drug` | Add symmetric drug embeddings to dose features | Separate scores unavailable. |
| Development pass 3 | `3_dose+cell` | Add cell embeddings to dose features | Separate scores unavailable. The report attributes about 36% to drug–dose and cell–dose blocks together. |
| Development pass 3 | `4_drug+cell_only` | Keep drug/cell embeddings and interactions, removing dose | Separate scores unavailable. The reported residual entity interaction accounted for less than 11% of the nonlinear gap. |
| Development pass 3 | `5_all` | Fit the combined-feature residual probe | Separate scores unavailable. The contributions came from feature-set probes and should not be summed as an additive decomposition. |
| Development pass 4 | `1_p2_best_ref` | Keep preceding reference without kernel or expanded blocks | Separate score unavailable. |
| Development pass 4 | `2_rbf256_only` | Add a dose kernel alone | Separate score unavailable. |
| Development pass 4 | `3_rich_DC_only` | Expand drug and cell feature blocks alone | Separate score unavailable. |
| Development pass 4 | `4_rbf256+richDC` | Combine the dose kernel with the expanded blocks | Separate score unavailable. |
| Development pass 4 | `5_rbf384+richDC+cpEg` | Widen kernel and add expected-growth-modulated CP terms | Separate score unavailable. |
| Development pass 4 | `6_compact_dc6_rbf256` | Try a smaller drug–cell surface and narrower kernel | Separate score unavailable. |
| Development pass 5 | `1_gauss_384_chunked` | Chunked Gaussian dose kernel | Separate score unavailable. |
| Development pass 5 | `2_rq2_384_chunked` | Chunked multiscale Rational Quadratic dose kernel | Rational Quadratic kernel family carried into both sealed surfaces. Separate score unavailable. |
| Development pass 5 | `3_rq1_384_chunked` | Swap Rational Quadratic parameterization | Separate score unavailable. |
| Development pass 5 | `4_rq2_256_bcd4` | Trial of four block-coordinate passes | Locked record reports B 8.2504 vs 8.2515, C 8.8689 vs 8.8445 for four vs three passes. Extra pass dropped after the C loss. |
| Development pass 5 | `5_lite_dc4_rq128` | Narrow kernel, compact drug–cell surface, and simplified tensor terms | Compact architecture entered sealed Lite comparison. Separate development score unavailable. |
| Fast-path profile | `1_rq2_384_f64` | Reference-precision evaluation of the chunked surface | Candidate score unavailable. |
| Fast-path profile | `2_rq2_384_f32pred` | Narrow prediction kernel precision | Separate numerical comparison unavailable. This profile is separate from the sealed H1 spline comparison. |
| Fast-path profile | `3_rq2_256_bcd4_f32` | Profile extra-pass narrower surface at reduced prediction precision | Candidate score unavailable. |
| Fast-path profile | `4_lite_dc4_rq128_f32` | Profile compact surface at reduced prediction precision | Candidate score unavailable. Report gives 1,832.7 MB peak RSS for the standalone chunked-fit profile without assigning it to this row. |

The Primary failure analysis found 12 cell lines per fold with fewer than 2,000 training rows. They accounted for 82.4%–82.9% of test rows; 7.4%–19.4% of test rows had an unseen drug–cell pairing. Median drug–cell coverage was 15 against about 200 on Balanced. The development diagnosis implicated the expanded cell block and joint fitting of the drug–cell term. A correction able to absorb drug and cell main effects in well-covered lines can leave weak main effects in starved lines, where the fitted correction itself has little information.

<a id="table-a-3h"></a>

**Table A.3h. Stage 3f development configurations and summary scope.**

| Stage 3f development trial | Change | Recovered outcome |
| --- | --- | --- |
| `3f_full_dc14_post_ctr` | Lean seven-feature cell block with cell penalty 250, two passes over the common, drug–drug, and pair terms, followed by a centered drug–cell correction | Separate score attribution unavailable. No sealed run. |
| `3f_lite_dc4_post_ctr` | Same separation of main effects and centered drug–cell correction with the smaller surface | Separate score attribution unavailable. No sealed run. |
| Reported Stage 3f remedy | Add a post-residual drug–cell term with zero-mean cell centering | Inner-development Primary mimic 8.4720 → 8.3613, B Balanced 8.3322, and C 8.9014. The report does not assign this summary to a runner row. No preregistered or sealed confirmation. |

#### Fold-0 corruption and the release refit

The corruption audit altered B Balanced fold-0 test inputs while keeping fits fixed. These perturbations compare local sensitivity rather than independent validation. Larger single-agent noise favored the tree baseline; severe dose jitter favored the compact surface.

<a id="table-a-3i"></a>

**Table A.3i. Chemical fold-zero corruption outcomes.**

| Fold-0 perturbation | HistGradientBoosting | Spline | Surface-Lite | Surface |
| --- | ---: | ---: | ---: | ---: |
| Clean | 8.671 | 8.548 | 8.225 | 8.144 |
| Single-agent growth noise, σ = 2 | 8.703 | 8.633 | 8.282 | 8.205 |
| Single-agent growth noise, σ = 5 | 8.869 | 9.064 | 8.574 | 8.515 |
| Single-agent growth noise, σ = 10 | 9.530 | 10.465 | 9.577 | 9.552 |
| Concentration jitter, σ = 0.5 log10 | 8.786 | 8.793 | 8.765 | 8.874 |

The distributed inference checkpoint refits all 362,754 rows. Its manifest records in-sample RMSE 8.251389 and a maximum fast–reference deviation of `1.9895196601282805e-13`. The release archive is 111,956 bytes on disk. The benchmark footprints of 25.3–25.4 KB use a reduced-precision representation; the manifest separately records 12,527 parameters, a 10,000-byte index, and a full-data deployment estimate of 25,989 gzip bytes that varies with compressor build. These artifact measurements and the in-sample RMSE do not replace the held-out results.

The remaining gaps are the missing per-run traces from earlier development sweeps, most of the Stage 3e runner outcomes, attribution of the Stage 3f summary to one development configuration, and frozen raw prediction hashes for the remaining rejected-surface folds. The evidence supports the reported split comparisons and the locked rejections.

### A.4 EmeraldBay chemical expression

#### Original development path and corrected confirmation

Development used 36 cell contexts under six-fold cross-validation and 1,024 genes. The original experiment starts with measured single-drug response, then adds denoising, shared structure, and a gated synergy residual before the few-shot adaptation experiments. Rank and footprint improvements are evaluated alongside held-out dose, combination, and drug generalization. The corrected seed changes the few-shot draws for the handful of nonzero support budgets without changing the locked contexts, weights, or gates. The [spent ledger](../docs/emeraldbay/SPENT_HOLDOUT_LEDGER.json) records the superseded confirmation and replay.

<a id="table-a5"></a>

**Table A5. Original EmeraldBay named development cycles.** A is unseen-context MSE ratio versus ADD; B, C and D are unseen-combination, unseen-drug and unseen-dose ratios. The final row uses the corrected development receipt. Missing cells indicate absent measurements; the stopped tree experiment has no completed score. Historical footprint is the archive representation counted at the time. [Source cycle ledger](../docs/emeraldbay/RESEARCH_RECORD.md#summary-of-named-research-cycles-dev-6-fold-cv-1024-genes)

| Cycle / Candidate | Headline Score | A(k=0) | A(k=10) | B (combo) | C (drug) | D (dose) | Top-50 DE MSE | Pearson r | Params | Gzipped | Diagnosis / Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Baseline: `ADD`* | 100.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.4184 | 0.2552 | 0 | 0.0 KB | Weak additive anchor with higher all-gene MSE than ZERO. |
| *Baseline: `ZERO`* | 220.35 | 0.4519 | 0.4589 | 0.4519 | 0.4519 | 0.4595 | 0.3089 | 0.0000 | 0 | 0.0 KB | Beats raw `ADD` and `MID` on all-gene MSE. |
| *Baseline: `LOEWE_EXPR`* | 241.53 | 0.4131 | 0.4157 | 0.4155 | 0.4167 | 0.4102 | 0.2728 | 0.2522 | 2 | 0.0 KB | Strongest simple baseline on B/C/D. |
| *Baseline: `OPAL_V1_EMERALDBAY`* | 207.03 | 0.4846 | 0.4796 | 0.7351 | 0.7991 | 0.7445 | 0.1277 | 0.4970 | 1,560,576 | 5653.7 KB | Overfits with `alpha=0.01`; leaks 992 noisy raw `yA+yB` dims. |
| *Frontier: `CPA_STYLE`* | 346.58 | 0.3019 | 0.2777 | 0.5518 | 0.6100 | 0.4700 | 0.1450 | 0.5628 | 51,744 | 188.1 KB | Best frontier overall; fails on B/C and blurs top-50 DE peaks. |
| *Frontier: `DEEPCE_MULTIDCP_STYLE`* | 220.86 | 0.4725 | 0.4327 | 0.8436 | 0.9185 | 0.7047 | 0.0925 | 0.5547 | 61,528 | 221.8 KB | Best frontier top-50 DE, but leaks raw `yA+yB` noise & blows up on B/C. |
| **C1A** `ShrunkSymmSingle` | 271.68 | 0.3686 | 0.3693 | 0.4114 | 0.4222 | 0.3952 | 0.2157 | 0.4055 | 5,120 | 18.3 KB | Universal gene-wise physics beats `LOEWE` on B & D. |
| **C1B** `SVDDenoised_r32` | 348.86 | 0.2882 | 0.2850 | 0.5101 | 0.5384 | 0.4723 | 0.1280 | 0.6067 | 38,016 | 138.1 KB | Beats `CPA` on Track A, but unrestricted latent `W` hurts B/C. |
| **C2A** `CrossCtxGain_wPair` | 394.28 | 0.2552 | 0.2519 | 0.5717 | 0.6222 | 0.5036 | 0.1031 | 0.6645 | 51,936 | 189.1 KB | Huge Track A jump (+48 Score) via 1,024-gene projection gain denoising; still hurts B/C/D. |
| **C3B** `CrossCtx_Phys` | — | 0.3667 | — | 0.4139 | 0.4255 | 0.3948 | 0.2162 | 0.4078 | 31,272 | 113.4 KB | Clean universal Stage 1 backbone. |
| **C3C** `Phys_GatedSynergy` (`bw=0.65`) | — | 0.2374 | — | 0.5325 | 0.5762 | 0.4656 | 0.0874 | 0.6954 | 68,660 | 248.5 KB | **Negative on B/C/D:** `gate_bw=0.65` too wide; residual still fires on unseen drugs. |
| **C3C** `Phys_TightGate` (`bw=0.25`) | — | 0.2374 | — | 0.4254 | 0.4369 | 0.4598 | 0.0874 | 0.6954 | 68,660 | 248.5 KB | Tighter chem gate rescues B/C with zero Track A loss; Track D still needs dose gate. |
| **C3D** `Phys_GatedKernel` | — | 0.2482 | — | 0.4293 | 0.4409 | 0.4375 | 0.1090 | 0.6747 | 107,684 | 366.0 KB | Principled v2 kernel fixes Opal v1, but larger & slightly behind FiLM ridge. |
| **C3E** `Phys_LGBM` | — | — | — | — | — | — | — | — | — | — | **Negative (stopped):** 16 LightGBM trees x 114 folds too slow for single-thread CPU budget. |
| **C4** `SharedBasis_r28` | 390.45 | 0.2564 | 0.2545 | 0.4116 | 0.4231 | 0.4080 | 0.1021 | 0.6531 | 50,636 | 183.2 KB | **Negative:** Sharing `Us` and `Ur` loses 31.5 Score points — synergy subspace != single subspace. |
| **C4** `HybridKernel03` | 425.43 | 0.2354 | 0.2330 | 0.4125 | 0.4240 | 0.4128 | 0.0880 | 0.6983 | 134,656 | 445.7 KB | +3.5 Score over FiLM ridge, but doubles params/size. |
| **C5** `FS_DualU_Affine` (`tau=3`) | 428.44 | 0.2374 | 0.2247 | 0.4123 | 0.4239 | 0.4186 | 0.0875 | 0.6957 | 70,140 | 254.2 KB | Strong `k=10` gain, but `tau=3` caused tiny `+0.0002` bump at `k=2`. |
| **C6D** `Full_24x24_Tight` | 433.54 | 0.2374 | 0.2238 | 0.4079 | 0.4192 | 0.3900 | 0.0881 | 0.6955 | 70,140 | 254.1 KB | Tight dose gate (`0.25`) + `fs_tau=8, fs_gain_tau=16` gives monotonic few-shot & beats all on B & D. |
| **C7C** `24x24_lam200_FP16` (**Champion**) | **430.63** | **0.2375** | **0.2258** | **0.4052** | **0.4145** | **0.3896** | **0.0888** | **0.6947** | **70,140** | **125.3 KB** | Selected on DEV. Metrics in this row use the corrected DEV receipt. |

The original release champion’s corrected DEV score is 430.63 and its sealed score is 458.64. Its 2,048-gene follow-up scored 411.38. The smaller 1,024-gene setting thus remains the primary release evaluation. ZERO’s 208.31 and CPA-style’s 361.88 on the primary panel show why ADD’s 100-point reference needs explicit context. The archive originally counted 70,140 exported parameters. The replay found 82,105 fitted values when all fitted arrays are counted. These counts are separate from the narrower comparator undercount correction recorded in the benchmark repository. [Primary sealed receipt](../docs/emeraldbay/receipts/OPAL_V2_EMERALDBAY__sealed.json) · [Secondary 2,048-gene receipt](../docs/emeraldbay/secondary_2048_check.json)

#### Later GPU and CPU sweep on the spent lineage

The later experiment diagnosed 79.0% of zero-shot error outside the rank-24 residual subspace. Its baseline development score moved from 420.98 at k=0 to 422.06 at k=2, motivating a context-neighbour residual and pair-GP adaptation. The later analytic winner used residual rank 64, ridge 500, denoising weight 0.75, context-neighbour rank 16, neighbour weight 0.5, pair-GP weight 0.3 and support-gain regularization 24.0. Its development score of 440.273 came with B/C/D ratios of 0.4061, 0.4157 and 0.3891.

That recipe’s separate historical confirmation on the 1,024-gene panel scored 474.578 (Track A k=0/2/5/10: 447.283 / 462.306 / 481.772 / 509.188; B/C/D: 0.4218 / 0.4321 / 0.4057). B and C rose relative to the historical baseline (0.4202 and 0.4300), and D improved relative to 0.4096. The later dossier reports PROMOTE under its own dated gates. This is a research receipt on a spent lineage; the distributed archive remains the original champion with score 458.64. The later fitted export counted 133,972 parameters, 247,177 gzip bytes, and 431.6 MB peak RSS, with reported prediction time of 0.131 ms per pair. The confirmation receipt and original weight export therefore describe different estimators. Source: dossier Part 5 §§1–2 and the Part 5 EmeraldBay sealed confirmation table.

<a id="table-a6"></a>

**Table A6. Later EmeraldBay development candidates with surviving individual measurements.** The GPU file gives k-dependent development scores per row, whereas the research narrative also preserves selected matched ablations. Small numeric differences between these records are left as recorded and are attributed to their own measurements. The total programme exceeded 50 GPU and CPU configurations. The surviving per-run GPU summary contains nine individual rows; no per-configuration record is inferred for the remainder.

| Candidate | Change | DEV headline | DEV k=0 / 2 / 5 / 10 | Disposition or comparison |
| --- | --- | --- | --- | --- |
| `E3_BASE_R24_S24_NO_NN` | `r_rank=24`, `s_rank=24`, `use_nn=False`, `fs_nb_w=0.0`, `fs_gp_w=0.0`, `fs_gain_tau=16.0` | 431.218 | 421.48 / 422.44 / 438.25 / 443.12 | DEV analytic reference |
| `E3_R48_S24_NBGP_NO_NN` | `r_rank=48`, `s_rank=24`, `use_nn=False`, `fs_nb_w=0.5`, `fs_gp_w=0.3` | 437.681 | 425.84 / 428.30 / 445.56 / 451.57 | DEV analytic reference |
| `E3_R64_S24_NBGP_NO_NN` | `r_rank=64`, `s_rank=24`, `use_nn=False`, `fs_nb_w=0.5`, `fs_gp_w=0.3` | 438.516 | 426.72 / 428.84 / 446.38 / 452.69 | DEV analytic reference |
| `E3_R48_S24_NN64_B05` | `r_rank=48`, `s_rank=24`, `use_nn=True`, `nn_hidden=64`, `nn_epochs=250`, `nn_wd=0.05`, `nn_blend=0.5` | 438.769 | 426.66 / 430.41 / 446.43 / 452.08 | DEV neural probe, family rejected |
| `E3_R48_S24_NN128_B05` | `r_rank=48`, `s_rank=24`, `use_nn=True`, `nn_hidden=128`, `nn_epochs=250`, `nn_wd=0.08`, `nn_blend=0.5` | 438.929 | 427.11 / 430.47 / 446.40 / 452.25 | DEV neural probe, family rejected |
| `E3_R48_S24_NN128_B08` | `r_rank=48`, `s_rank=24`, `use_nn=True`, `nn_hidden=128`, `nn_epochs=250`, `nn_wd=0.08`, `nn_blend=0.8` | 435.976 | 423.57 / 428.13 / 443.42 / 449.30 | DEV neural probe, family rejected |
| `E3_R64_S24_NN128_B06` | `r_rank=64`, `s_rank=24`, `use_nn=True`, `nn_hidden=128`, `nn_epochs=250`, `nn_wd=0.08`, `nn_blend=0.6` | 437.173 | 424.82 / 428.87 / 444.83 / 450.70 | DEV neural probe, family rejected |
| `E3_R64_S32_NN128_B06` | `r_rank=64`, `s_rank=32`, `use_nn=True`, `nn_hidden=128`, `nn_epochs=250`, `nn_wd=0.08`, `nn_blend=0.6` | 437.451 | 425.58 / 429.00 / 444.85 / 450.89 | DEV neural probe, family rejected |
| `E3_R64_S24_DW75_NN128` | `r_rank=64`, `s_rank=24`, `denoise_w=0.75`, `use_nn=True`, `nn_hidden=128`, `nn_epochs=250`, `nn_wd=0.08`, `nn_blend=0.6` | 439.859 | 427.76 / 431.70 / 447.18 / 453.30 | DEV neural probe, family rejected |
| Analytic rank-64 gated synergy | Add context-neighbour and pair-GP adaptation, with denoising weight 0.75 | 440.273 | 429.85 / 430.26 / 447.17 / 454.32 | Later historical confirmation promoted under its dated gates; separate from the released weights |
| FiLM-ResNet rank 48, matched report | Three seeds; neural term inside the gate | 438.263 vs 437.680 | Unavailable | Small benefit on aggregate DEV in the matched comparison; family dropped. |
| FiLM-ResNet rank 64, matched report | Same neural augmentation at higher residual rank | 437.521 vs 438.517 | Unavailable | Failed at the rank retained for the analytic model. |
| FiLM-ResNet stronger blend B08, matched report | Raise neural blending | 434.790 | Unavailable | Reported DEV loss of 2.89 points; dropped. |
| Per-gene empirical Bayes shift | Estimate between-context prior variation on individual genes across 30 training contexts | 428.912 vs 431.148 | Unavailable | Noisy variance estimates; dropped in favour of latent projection. |
| Low gene-ridge and ungated kernel | Gene ridge 5.0, denoising 0.85, kernel weight 0.4 | 442.886 | Unavailable | B/C worsened to 0.4279 / 0.4489 from 0.4052 / 0.4145; inference slowed from 0.115 to 7.67 ms per pair. Rejected. |
| Extra gene-wise physics terms | Add concentration, discordant dominance and absolute single-response difference | 437.024 vs 437.658 | Unavailable | Negative aggregate DEV movement; dropped. |

Original source: `emeraldbay/sweep_eb_gpu_results.json`, SHA-256 `5f7f3450b96e5a9bc25b6e287f8bb1df2b48dc3a286746ab57c9f6986a949cb0`, located through dossier Part 5 §4. The seven additional report comparisons in Table A6 derive from dossier Part 5 §§2–3. Neither this archive nor the dossier enumerates all reported follow-up settings or supplies measurements for every trial.

## Appendix B. Claim-to-receipt traceability

<a id="table-17"></a>

**Table 17. Traceability matrix for headline claims.**

| Claim | Record | Registration and boundary |
| --- | --- | --- |
| Human C8 internal, one-shot and spent holdouts | [cycle8_summary.json](../docs/replication/recorded_results/cycle8_summary.json) · [human growth card](../docs/model_card.md) · [H3–H5 and H12](#41-few-shot-human-gene-pair-growth) | Frozen C8 archive checksum below. Separate DEV, sealed, and spent scopes. |
| Human feature coverage | [oob_feature_ablation.json](../docs/replication/recorded_results/oob_feature_ablation.json) · [Table H6](#feature-availability-ablation) | Development-only; zero-fill versus optional feature tiers. |
| Historical Opal v2 growth ranks | [historical replication](../docs/replication/REPLICATION.md) · [Tables H8–H11](#opal-bench-evaluation) | 157.446 and 233.010 are historical scope-specific results. |
| Norman Opal-Bench, Panel B and PerturBench | [confirm_results_seed0.json](../docs/norman/receipts/confirm_results_seed0.json) · [confirm_results_seed999.json](../docs/norman/receipts/confirm_results_seed999.json) | [Norman protocol and frozen model SHA-256](../tools/norman/PREREGISTRATION_NORMAN_V3_DEEP.sha256.json). Tables 2–4 keep the original protocol identifiers. |
| Norman exact pair ordering and exact PerturBench split | [audit_results.json](../docs/norman/receipts/audit_results.json) · [RESEARCH_RECORD.md](../docs/norman/RESEARCH_RECORD.md) | Separate canonicalization and default_rng audits. Small’s locked symmetry gate missed. |
| Kuzmin G2-A, G2-B, strict audit and G1 | [results_growth_v3_frontier.json](../docs/growth/receipts/results_growth_v3_frontier.json) · [results_growth_v3_frontier_rep.json](../docs/growth/receipts/results_growth_v3_frontier_rep.json) | [Growth protocol SHA-256](../tools/growth/PREREGISTRATION_GROWTH_V3_FRONTIER.sha256.json) · [full-data replay delta and archive SHA-256](../release-assets/growth/manifest.json). |
| Chem split RMSE, speed and surface failures | [results_chem_v5_surface.json](../docs/chem/receipts/results_chem_v5_surface.json) · [RESEARCH_RECORD.md](../docs/chem/RESEARCH_RECORD.md) | [Chemical protocol SHA-256](../tools/chem/PREREGISTRATION_CHEM_V5_SURFACE.sha256.json). Stage 3f remains development-only. |
| Chem deterministic checks and release parity | [bitexact_seed0.json](../docs/chem/receipts/bitexact_seed0.json) · [bitexact_seed999.json](../docs/chem/receipts/bitexact_seed999.json) · [manifest.json](../release-assets/chem/manifest.json) | Linux hash scope as documented. Full-data checkpoint uses the frozen binary SHA-256. |
| EmeraldBay corrected sealed and DEV results | [OPAL_V2_EMERALDBAY__sealed.json](../docs/emeraldbay/receipts/OPAL_V2_EMERALDBAY__sealed.json) · [OPAL_V2_EMERALDBAY__dev.json](../docs/emeraldbay/receipts/OPAL_V2_EMERALDBAY__dev.json) · [RESEARCH_RECORD.md](../docs/emeraldbay/RESEARCH_RECORD.md) | [Original EmeraldBay lock](../tools/emeraldbay/PREREGISTRATION_BENCH.sha256). The later 474.578 successor is dossier Part 5. |
| Cross-track composition and ranks | [Combined table at 0d9a995](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/combined_leaderboard.md) | [Retrospective score lock](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/COMBINED_SCORE_SPEC.sha256.json) · Table 1 literal digest. |
| EmeraldBay normalization-array erratum | [Successor correction and original receipt hashes](https://github.com/TheTinyIntelLab/opal-bench/blob/0d9a995/tracks/emeraldbay_footprint_corrections.json) | Score and prediction hashes remain unchanged. Resource scopes are described in Table 14. |
| Release checkpoint bytes and reproducibility | [release checkpoint digests](../tools/check_release.py) · [opal-norman-balanced-full126.json](../release-assets/norman/opal-norman-balanced-full126.json) · [manifest.json](../release-assets/growth/manifest.json) · [manifest.json](../release-assets/chem/manifest.json) | Full-data inference fit, separate from benchmark confirmation. |
| Inputs and licence exclusions | [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) · [DATA_LICENSES.md](../tools/norman/bench/DATA_LICENSES.md) · [PROVENANCE_AND_LICENSES.md](../docs/emeraldbay/PROVENANCE_AND_LICENSES.md) | Additional benchmark source terms and aggregate evidence in dossier Part 6. |

The archived human default weights identify the fixed C8 file by SHA-256 `3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7`; its pure NumPy research reference is `476c71e26be5baad906b7a4a31f3ebb380f46e83ddda6bcfc355994b3c4d8666`. [Frozen C8 checksums](../docs/replication/recorded_results/FROZEN_C8.sha256).

<a id="table-18"></a>

**Table 18. Historical entrant identifiers for matching sealed receipts.**

| Manuscript model | Frozen entrant or research identifier |
| --- | --- |
| Few-shot default | C8_HYB15_CANON10_B5X8_SAFEK0_CLEAN16 |
| Norman Balanced / Small / RankCal | OPAL_V3_NORMAN_BALANCED / OPAL_V3_NORMAN_SMALL / OPAL_V3_NORMAN_RANKCAL |
| Growth Full / Compact-r64 / Tiny-r32 / ColdStart-PPI / Transfer | OpalV3-Growth-CoComplex-Full / OpalV3-Growth-Compact-r64 / OpalV3-Growth-Tiny-r32 / OpalV3-Growth-ColdStart-PPI / OpalV3-Transfer |
| Chem fast / Surface-Lite / Surface | OpalV2PlusChem-Spline-Fast / OpalV2PlusChem-Surface-Lite / OpalV2PlusChem-Surface |
| EmeraldBay | OPAL_V2_EMERALDBAY |
