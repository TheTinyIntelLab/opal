# Opal v2 research preprint

**Arjun Vijay Prakash and The Tiny Intelligence Lab**

27 December 2026

The [Opal v2.0.0 release](https://github.com/TheTinyIntelLab/opal/releases/tag/v2.0.0) provides the Python wheel with frozen weights, the source archive, the DepMap cache and file hashes. It is the single release and carries all five models described here; an earlier v2.0.0 tag shipped only the few-shot growth model of sections 2 through 8. The [tagged checkout](https://github.com/TheTinyIntelLab/opal/tree/v2.0.0) contains the CPU example. The [replication report](replication/REPLICATION.md) records which results were reproduced locally.

## Abstract

Opal v2 is a set of five small, CPU-only models for combinatorial perturbation in biology, each pre-registered before sealed scoring and each published with its failures. Sections 2 through 8 describe the few-shot growth model. [Section 9](#9-the-research-tracks) describes the other four: `Opal-Norman` for the expression response of a CRISPRa gene pair, `Opal-EmeraldBay` for a compound pair, `Opal-Growth` for digenic yeast SGA fitness, and `Opal-Chem` for a two-drug dose-matrix row. The largest carries about 82,000 parameters and the smallest about 12,500; `Opal-Chem` predicts 72,500 rows in 39 ms from a 25.4 KB checkpoint, beating RandomForest and HistGradientBoosting at roughly 1/140th and 1/14th of their size. Four of the five ship fitted weights whose digests are verified on every release check.

Three of the four tracks carry a rejected gate, and the rejections are reported beside the promotions: `Opal-Norman` is rejected on PerturBench at a cosine logFC of 0.8608 against a locked 0.8611; `Opal-Growth`'s human-to-yeast transfer is rejected at `0.06292385749939415` against a `0.06292` limit, which the rounded value would have passed; and two larger `Opal-Chem` variants win two of three pre-registered splits and are rejected because the gate required all three. No threshold was changed after scoring. [Section 10](#10-reproducibility-engineering) records three reproducibility defects found in this repository and what was measured before and after each fix, including a training-row-order dependence in the growth fit that moved predictions by about 6% and is now 5.6e-16.

Opal v2 predicts combinatorial gene-pair growth from single-gene scores and a small number of target-screen measurements. The default weights were fitted on 16 licence-clean labs. The model uses a 7-member tree ensemble and calibrates its predictions against the measured pairs. A zero-shot MID rule applies a bounded epistasis correction only on left-skewed depletion screens.

The research box recorded these evaluations, and they were not re-run in this repository. The registered default-model evaluations used all 84 features. The [feature-availability ablation](#feature-availability-ablation) measures the effect of zero-filling missing external features.

In leave-one-lab-out evaluation on 16 licence-clean labs, pooled k = 5–50 MSE relative to MID was 0.42968 versus 0.5252 for the 9-feature baseline (0.8181×). Error was 0.9205× the baseline on held-out assay families and 0.7276× with 10% corrupted calibration pairs. Each held-out lab was scored by refitting the recipe with that lab excluded. The recipe was selected on development data.

On the one-shot human holdout GSE154112, Opal v2 passed all 3 pre-registered criteria. Clean error was 0.9968× the 9-feature baseline and error under 10% corruption was 0.9570×. GSE154112 is now spent. Across it and 5 already-spent holdouts scored retrospectively, Opal v2 had lower error on 5 of 6 clean and 6 of 6 with 10% corruption. It lost on clean GSE343308 (1.0397×) and reached 0.9805× the baseline on the retrospective GSE290153 comparison.

Opal v2 ranked first in both Opal-Bench scopes, with Overall scores of 157.446 in the standard scope and 233.010 in the public-only scope.

## Study protocol

The research box evaluated across held-out labs, compared against simple rules with equal calibration budgets, and recorded runtime and artifact size alongside accuracy. The promotion record specifies internal gates and a one-shot external test. The ledger marks each external evaluation as spent after exposure. Later scores on spent holdouts are retrospective results.

## 2. Origins: The Pre-Registered Negative Benchmark (November 2026, Pilots 1–9)

Our work began with a blunt empirical question following Opal v1 (whose frozen K562 transfer was 1.08–2.15% worse than frozen main effects on 4 external cohorts): *Can a small model predict gene-pair growth scores in a new laboratory better than simple singles-only rules using only single-gene measurements, or a few pair labels?*

Between 2026-11-24 and early December 2026, we harmonized 10 public studies across 22 cell lines from SLKB (Gökbağ et al., *NAR* 2024; 280,483 pair measurements) alongside Horlbeck 2018 (`GSE116198`), and ran **nine pre-registered pilots** with SHA-256 locks:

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

## 3. The 9-feature baseline

The 9-feature baseline is a 496-parameter single-tree model with robust per-line calibration. It uses Huber reweighting, Tukey biweight and gene-level residual shrinkage. The historical release added the Tukey step after the Huber steps. Clean development error was 0.9993× the no-Tukey fit and the 10% corruption comparison was 0.953×. The comparison was selected on development data, and the Tukey pass bar was amended to match the frozen development rule after the cutoff had been seen.

The earlier confirmations numbered 19–31 belong to the FULL preset. Confirmations 32–39 belong to a 22-lab build. The release baseline trains on 17 redistributable labs. The shipped Opal v2 ensemble trains on 16 licence-clean labs and leaves BURGOLD25 out. Source-specific terms are recorded in the [third-party notices](../THIRD_PARTY_NOTICES.md).

Before the ensemble cycles, the baseline research evaluated several alternatives that missed their registered gates. The low-budget technology prior and zero-shot meta-priors failed, as did attempts to remove the atlas from the earlier atlas-based presets under the declared tolerance. Pair-derived singles adjustments, lost-lab fixes, the CRISPRi k = 5 MIN anchor, and two ITO21 fixes failed their development rules. A globally asymmetric interval improved strong-negative coverage by 0.089 on development against a 0.10 requirement. Neither the corresponding interval change nor the early adaptive Tukey step met its adoption rule.

## 4. Complete Chronological Record: Cycles 1 through 8

The research box recorded pre-registered gates and used cumulative Holm-Bonferroni correction across 15 candidates for the final internal test. Historical candidate outcomes below come from the lifetime research record.

### Cycle 1 (2026-12-26) — Linear oracle analysis (`0/7 PASS`)
- **Hypothesis:** Estimate the accuracy of a fitted linear oracle on 17 dev labs (LOLO) and test whether enriched biological priors + orthogonalized warm-start + Bayesian mixture-of-labs prior + adaptive Tukey could beat the 9-feature baseline (`0.5252`).
- **Ceiling Reality Check:** An in-sample 5-parameter linear oracle on $Z_g = [1, \text{lo}, \text{hi}, \text{lo}\cdot\text{hi}, \text{gbm}]$ achieved **0.3821** for that model class; adding 5-fold CV gene fixed effects ($u_a + u_b$) reached **0.3145**; the replicate-noise floor is **~0.062**.
- **Result & Verdict:** Best candidate the mixed-prior model reached **0.5108** (**0.9725$\times$**, **−2.75%** vs 9-feature baseline, improving every budget $k = 5, 10, 20, 50$), but missed the strict pre-registered promotion gate (**0/5 PASS** Wave 1, **0/2 PASS** Wave 2). **Verdict: DO NOT PROMOTE.**

### Cycle 2 (2026-12-26) — Orthogonalized epistasis target (`0/6 PASS`)
- **Hypothesis:** Instead of training the warm-start on raw $y - \text{MID}$ (which mixes lab-specific baseline curvature with biology), train on **per-lab $Z_4$-orthogonalized, variance-standardized epistasis**:
  $$e^{\text{std}}_{i,l} = \text{clip}\!\left(\frac{y_{i,l} - Z_{4,i,l} \hat{\beta}_l}{\sigma_l},\; -5,\; 5\right)$$
  using expanded open-licence biological priors (Ensembl Compara, CORUM, Reactome, STRING v12, GOA Human, DepMap 24Q4 GLS/SVD).
- **Development result:** Out-of-lab residual correlation **doubled** ($+0.104 \to +0.202$, peaking at $r = +0.636$), improving on the prior $Z_g$ fit from **0.3821 $\to$ 0.3521 (−7.2%)** and driving dev17 $k5\text{--}50$ down to **0.4867** ( **0.9267$\times$ / −7.33%** vs 9-feature baseline, 13/17 wins, $p_{\text{Holm}} = 0.0466$).
- **Why It Failed Promotion:** All 6 candidates were caught by the **10% gross-corruption gate** (`cor/prior = 1.017–1.043x`) because Cycle 1's adaptive Tukey ($c = 4.685(1 + 0.015k)$, reaching $8.20$ at $k = 50$) weakened outlier rejection. **Verdict: DO NOT PROMOTE.**

### Cycle 3 (26 December 2026) — Earlier ensemble and the GSE290153 miss
- **Hypothesis:** Expand to the earlier biological feature set (adding BioGRID v5.0.264 human physical-only interactions, BioGRID Yeast SGA + Alliance orthology `yeast_neg_gi`, gnomAD v4.1 constraint `LOEUF/pLI/mis`, UniProtKB InterPro/Pfam/subcellular compartments, and DepMap conditional tails), restore fixed Tukey $c = 4.685$, and ablate back from Cycle 2's 38-component mixture to a clean single-center BMA + a CRISPRi prior centre.
- **Registered development result:** All 3 candidates passed all 6 gates. The earlier ensemble reached **0.4748** (**−9.60%** vs 9-feature baseline, 15/17 wins, $p_{\text{cum14}} = 0.0056$, worst lab `SLC25 = 1.034`, 10% corruption **0.9199$\times$**).
- **One-shot external holdout (`GSE290153`, now spent):** The earlier candidate missed the registered confirmation rule. Later diagnostics recorded zero-shot errors of $5.53\times$ MID on `FORD23` and $1.25\times$ MID on the `GSE343308` RPE1 screen.

### Cycle 4 (2026-12-26) — 78–84 Features & The `GSE343308` External Failure (`DO NOT PROMOTE`)
- **Hypothesis:** Add 29 rich network/co-essentiality/expression priors (shared-PPI essentiality, graph diffusion `p2/ppr/spectral`, DepMap partial correlations & CLR, gene-expression co-expression & dependency buffering, cosine features named for GenePT, Geneformer and scGPT, WikiPathways/TFT/Hallmark IC, chromosomal band/arm) and switch strictly to the licence-clean `clean16` training cohort.
- **Dev Result:** The two-regime Bayesian ensemble passed 6/6 internal gates on `clean16` (**0.4529**, **0.862$\times$** 9-feature baseline, **0.955$\times$** Cycle 3).
- **One-Shot External Holdout (`GSE343308` / `DDR26`, MCF10A + RPE1 — SPENT #6):** **FAILED both pre-registered criteria**—scoring **1.061$\times$** 9-feature baseline on clean $k5\text{--}50$ (**0.5566** vs **0.5246**) and **1.095$\times$** under 10% corruption (**0.7171** vs **0.6549**).
- **Verdict: DO NOT PROMOTE.** Rather than discarding the 84-feature biological warm start, we launched a Phase 1 factorial autopsy in Cycle 5.

### Cycle 5 (2026-12-26) — Covariance-Collapse Autopsy, 2025–2026 Frontier Benchmark & `FORD23` (`DO NOT PROMOTE`)
- **Retrospective factorial diagnostic on `GSE343308`:**
  - The biological warm start transferred residual signal: on external `GSE343308`, it had **7–20$\times$ stronger orthogonal biological signal** ($r_{\text{orth}} = +0.158$ on MCF10A, $+0.222$ on RPE1) than the 9-feature baseline ($+0.021, -0.010$), and `gene_prop` helped (**−1.8%**).
  - Cycles 3 and 4 were sensitive to a drop in prior covariance. Switching column 5 from a raw fitness prediction to a centered epistasis residual $e$ collapsed $S_{\text{emp}}[1,1]$ (the prior variance of $b_{\text{lo}}$) to **$0.0129$**, pinning $k = 5$ calibration near $b_{\text{lo}} \approx 0.95$ on external screens whose true slope was $\approx 0.63$.
  - Simply reparameterizing column 5 to $\text{MID} + \alpha e$ flipped pooled `GSE343308` from a $1.102\times$ loss straight to a **0.9576$\times$ (−4.2%) win** over the 9-feature baseline.
- **2025–2026 Frontier Benchmark (`clean16` LOLO):** We reimplemented four contemporary 2025–2026 frontier baselines cleanly on `clean16`: `ParalogMap_RF` (2025/2026, 136.0 KB), `TL_iGeneCombo` (Oct 2026, 210.9 KB), `GAIN_MLP` (Nov 2026, 72.0 KB), and `AhlmannEltze_FM_Ridge` (2025, 6,447.0 KB). Even the 18.6 KB 9-feature baseline beat all four by **10.4–17.6% clean** and **21.2–27.7% corrupted**; Cycle 5 (**0.4378**, **−16.6%**, 15/16 wins, LOFO-OOD **0.5607 / 0.9295$\times$**) widened that lead to **24.5–29.1% clean** and **27.6–31.3% corrupted**.
- **One-Shot External Holdout (`FORD23`, Ford et al. 2023 *Scientific Reports*, CC BY 4.0, 3 TNBC lines $\times$ 325 CDK/AR pairs — SPENT #7):**
  - Passed Criterion 2 (10% corruption): **1.0488** vs 9-feature baseline **1.0875** (**0.9645$\times$**, **−3.6%**; frontier baselines collapsed to **1.79–1.88**).
  - Missed Criterion 1 (clean $k5\text{--}50$) by **0.49%**: **0.8168** vs 9-feature baseline **0.8129** (**1.0049$\times$**, effectively tied; beat all 4 frontier baselines `0.8529–0.8647`, but strongly additive `FORD23` [$r_{\text{add}} = 0.94\text{--}0.97$] favored 2-parameter `ADD+k` at `0.7617`).
- **Verdict: DO NOT PROMOTE.** The diagnostic motivated low-DOF 2- and 3-parameter canonical sub-models (`ADD`, `MID`, `MIN`, with and without $e$) alongside the hybrid $\text{MID} + \alpha e$ block inside a single exact-marginal-likelihood BMA.

### Cycle 6 (2026-12-26) — 9-Block Heterogeneous-DOF BMA, #1/13 on Primary Human CAR-T `GSE272884`, & Catching the 1-Line `k = 0` Bug (`DO NOT PROMOTE`)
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

### Cycle 7 (2026-12-26/27) — Zero-shot gate and grid sensitivity on `GSE215347` (`DO NOT PROMOTE`)
- **Hypothesis:** Fix $k = 0$ with a $\text{MID}$-anchored depletion gate (only applying bounded epistasis correction on negative depletion screens) and restore the 9-feature baseline's wide $8 \times 11$ marginal-likelihood grid ($\tau \le 1000, s^2 \ge 2^{-8}$).
- **One-Shot External Holdout (`GSE215347`, Najm et al. 2023 *Nature Communications*, CC BY 4.0, 36,046 chromatin-regulator pairs $\times$ `THP-1` & `Reh`, 94.5% unseen pairs — SPENT #9):**
  - **Criterion 3 ($k = 0$ Safety — PASS):** **0.9995** pooled (`THP-1 0.9999`, `Reh 0.9991`), recording near-MID error across **11/11** external human screens (all in $[0.9953, 1.0041]$).
  - **Criterion 2 (10% Corruption — PASS):** **1.0061** (**0.8938$\times$ / −10.6%** vs 9-feature baseline `1.1257`; frontier exploded to **2.02–2.13**).
  - **Criterion 1 (Clean $k5\text{--}50$ — FAIL):** the wider-grid candidate scored **0.8485** (beating 9-feature baseline `0.9005`, **0.9423$\times$**, but losing to frontier baselines `0.8318–0.8374`).
- **Grid diagnostic:** In the same evaluation, the earlier compact-grid ensemble ranked first of 14 on clean error (0.8243, 0.9313 under corruption). The candidate with the wider grid adopted a less constrained fit on noisy small-$k$ draws. The wider-grid candidate also missed internal zero-shot gate G4 in the sign-flip stress test (1.00155 vs the 1.000 threshold).
- **Verdict: DO NOT PROMOTE.** The diagnostic motivated combining the bounded grid with the MID gate.

### Cycle 8 (2026-12-27) — Bounded grid and zero-shot gate: `PROMOTE`
Cycle 8 combined the bounded grid with the zero-shot gate:
1. **Bounded $5 \times 8$ marginal-likelihood grid:** `ROBUST_TAU = (0.05, 0.2, 0.6, 2.0, 5.0)` prevents near-OLS collapse on noisy small-$k$ draws while `ROBUST_S2 = (2^-5 .. 2^2)` preserves full dynamic range for ultra-clean screens like `NAJM18`.
2. **Zero-shot gate for left-skewed depletion screens.** Anchors $k = 0$ on `MID`, applying bounded epistasis correction (`K0_GAIN_MULT = 0.25`, `K0_SD_CAP = 0.03`) *only* when $\text{mean}(\text{MID}) < -0.40 \cdot \text{sd}(\text{MID})$ and $q_{05}(\text{MID}) + q_{95}(\text{MID}) < 0$; otherwise pure `MID` ($1.0000$).

---

## 5. Registered results for the default weights

### 5.1 Internal gates

The research-box report records 6 of 6 gates passed. Lower values denote lower MSE unless indicated.

| Gate | Registered requirement | Recorded result |
|---|---|---|
| Clean, held-out labs, k = 5–50 | At most 0.445 and 0.85× the baseline, and better than the earlier ensemble | 0.42968, or 0.8181× the 9-feature baseline |
| Held-out assay families | Pooled at most 0.96× and worst family at most 1.03× | 0.55523 pooled (0.9205×), worst family 1.0036× |
| Wilcoxon | Two-sided Holm-adjusted p < 0.01 across 15 candidates | Raw p = 0.000580, adjusted p = 0.00870 |
| Breadth and zero-shot stress | At least 13 of 16 wins, worst lab at most 1.05×, geometric mean at most 1.000× MID and worst lab at most 1.020× MID across 4 regimes | 13 of 16 wins, SLC25 at 1.0121×. Worst k = 0 result across the 4 regimes was 1.00000× MID |
| 10% corruption | Pooled at most 0.85× the 9-feature baseline | 0.47117, or 0.7276× the baseline |
| CPU, artifact and parity | At most 1.50× baseline CPU and 750 KB raw, warm-start and calibration parity differences below 1e-8 and 1e-12 | 1.049× CPU, 568.4 KiB raw, parity 4.30e-9 and 0.0 |

The held-out assay family ratios were 0.7448× for Cas12a, 0.9657× for non-paralogue screens, 0.9946× for CRISPRi and 1.0036× for paralogue-only screens. A separate adversarial sign reversal of the epistasis term reached 1.01599× MID pooled and 1.10279× MID on the worst lab. Those runs characterize the gate on their test conditions.

### 5.2 One-Shot Sealed External Confirmation: `GSE154112` (SPENT #10) — **3 / 3 PASS**
Zhou et al. (2020) *Cell Reports* (NCBI GEO public data): 4 human Cas9 screens spanning two disease models and both LFC signs—`OVCAR8_D21` ovarian cancer (1,326 pairs, positive LFC $+0.393$) and 3 `SH-SY5Y` Parkinson's neuroblastoma screens (378 pairs each, negative LFC); 91–97% unseen pairs, the report records zero overlap with prior spent holdouts. All 10 SHA-256 locks verified prior to scoring:

| Pre-Registered Criterion | Opal v2 (Cycle 8) | The 9-feature baseline | Frontier Baselines | Verdict |
|---|---:|---:|---:|:---:|
| **C1: Clean $k5\text{--}50$** | **0.5858** (**0.9968$\times$**, 169/320 draw wins, majority of draws in each screen) | 0.5877 | 0.623–0.637 *(relative gain of 6.0–8.1%)* | **PASS** |
| **C2: 10% Corruption** | **0.6650** (**0.9570$\times$ / −4.30%**, 4/4 screens won) | 0.6949 | 0.799–0.814 *(relative gain of 16.8–18.3%)* | **PASS** |
| **C3: Zero-Shot $k = 0$** | **0.9986** pooled, **1.0000** max unit (`OVCAR8_D21 = 1.0000`; the earlier compact-grid ensemble scored `1.3928`) | 1.0000 | — | **PASS** |


The 15-model pooled comparison placed Opal v2 fourth on clean error. Its pooled win over the 9-feature baseline was 0.32% (0.9968×). Two screens had higher mean clean error than the 9-feature baseline (1.0042× and 1.0059×), even though Opal v2 won clean pooled.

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

### 5.3 One-shot confirmation and spent-holdout diagnostic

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

### Feature availability ablation

The research box recorded this leave-one-lab-out ablation on clean16. It was not re-run in this repository. Each fold trained on all 84 features from the other 15 clean16 labs, then varied feature availability at inference. The research box used 20 draws per k at k = 5, 10, 20 and 50, with the same 10% calibration-pair corruption protocol as the registered evaluation. Errors are MSE relative to MID. Baseline ratios, lab wins and worst-lab ratios use the 9-feature baseline. GM denotes geometric mean. The full-feature row uses the research box's inputs. The checkout's builder leaves five optional columns at zero, so it cannot reproduce that tier on its own. The baseline pooled MSE ratios were 0.5252 clean and 0.6476 with 10% corruption.

| Setting | Populated / zero-filled | Clean k = 5–50 | Clean vs baseline | 10% corruption | Corrupted vs baseline | Lab wins | Worst lab vs baseline | k = 0 original GM / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Built-in only | 17 / 67 | 0.4986 | 0.9493× | 0.5432 | 0.8388× | 10/16 | HARLE25 1.1507× | 0.9973 / 1.0050 |
| With open priors | 29 / 55 | 0.4953 | 0.9430× | 0.5392 | 0.8327× | 11/16 | HARLE25 1.1238× | 0.9955 / 1.0022 |
| Full features | 84 / 0 | 0.4297 | 0.8181× | 0.4712 | 0.7276× | 13/16 | SLC25 1.0121× | 0.9855 / 1.0000 |

| k = 0 regime | Built-in only GM / max | With open priors GM / max | Full features GM / max |
| --- | ---: | ---: | ---: |
| Original | 0.9973 / 1.0050 | 0.9955 / 1.0022 | 0.9855 / 1.0000 |
| Sign flip | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| +1.5 shift | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 3× scale | 0.9991 / 1.0016 | 0.9985 / 1.0006 | 0.9877 / 1.0000 |

The built-in-only tier had a smaller clean gain and lost to the 9-feature baseline on some labs, with HARLE25 reaching 1.1507×. Reproducing the full tier requires separately prepared yeast and UniProt features alongside the 62 inputs implemented in the [builder](../tools/build_c8_features.py). See the [usage guide](usage.md#optional-external-features) for the builder commands.

## Opal-Bench evaluation

The research box scored the frozen artifact through the registered worker. The replay of the registered Overall scores had a maximum absolute difference of 2.84e-14. Overall is higher-is-better. Scores are comparable within each scope.

The individual ranking adds Opal v2 to the 26 registered methods. The joint ranking also adds the 9-feature baseline, for 28 methods. The standard scope includes the full registered cohorts. The public-only scope includes licence-clean labs.

### Standard scope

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

### Public-only scope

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

## 7. Spent holdouts

The research-box ledger lists 10 spent holdouts. The table shows the public records. The historical look counts, before the December descriptive re-looks, were 4 pre-lock and 24 post-lock locked-test sessions, about 17 SHEN26 looks, and 5 and 4 looks on two other spent holdouts, with additional exploratory training use on the former. Those counts precede the 5 Dec descriptive re-look and the additional 26 Dec public locked-test and SHEN26 look. More than 50 historical hypothesis families reused the same development labs.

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

## 8. Honest Limitations & Open Problems

1. **`GSE343308` clean gap (`1.0397x`):** The 9-feature baseline had lower clean error on this retrospective holdout. Opal v2 had lower error under 10% corruption (`0.9731x`).
2. **Public-only test loss on `BURGOLD25`.** The 9-feature baseline had lower pooled error. Opal v2 ranked first against the registered methods at k = 10, 20 and 50, a ranking that excludes the separately added 9-feature baseline.
3. **`SLC25` worst dev lab (`1.0121x`):** Solute-carrier transporter screens remain modestly harder than paralog/cancer-essentiality screens for general biological priors.
4. **Feature provenance and runtime.** The [feature inventory](../src/data/ATTRIBUTION.md) records the research box's provenance audit for all 84 features. The research-box footprint of the frozen artifact and the benchmark-worker footprint measure different workloads.

---

### Retrospective follow-up on low-data calibration

The research log records the unsuccessful and mixed experiments from the release study and later development replays. [Negative findings](research/negative_findings.md)

We tested a residual correction on six pinned public cancer-cell-line growth studies using the scale-invariant research model at `74dabc3` as the comparator. Each fold held out one whole study. A second panel also removed every target pair from the source studies before fitting. Both models received the same 5, 10, 20 or 50 calibration labels in each draw. The correction used a small forest fitted to source-study residuals and used target calibration labels to adjust the weight of its lower-tail prediction. The six studies informed candidate selection, so these results describe development performance.

| Clean panel | Scale-invariant comparator | Residual correction | Error reduction | Paired whole-study 95% error-ratio interval |
| --- | ---: | ---: | ---: | ---: |
| Standard | 0.459977 | 0.447484 | 2.72% | 0.94001–0.99648 |
| Pair-purged | 0.530231 | 0.517374 | 2.42% | 0.94109–0.99679 |

An independent reimplementation reproduced the aggregate scores within `2.8e-16`. The correction won five of six studies on both panels and passed the pooled and five-label noise checks. DEDE20 contributed 67.2% of the standard and 76.9% of the pair-purged improvement on the log-error scale. Excluding DEDE20 reduced the gains to 1.08% and 0.68%. The paired intervals and new draws measure variability within these six reused studies.

**Decision.** Keep the scale-invariant research comparator. The correction missed the 5% clean improvement required on each panel. Error on previously seen pairs rose 0.93%, and the pair-purged error ratio on fresh draws was 0.980012 against a ceiling of 0.98. The forest added 0.79–1.28 MiB, and median time per draw rose from 0.417 to 0.484 ms. [Aggregate replay](research/residual_correction_replay.json) · [Frozen gate decisions](research/residual_correction_gates.json)

## 9. The research tracks

Opal v2 covers five models. Sections 2 through 8 describe the few-shot growth model, which was the only model in the first v2.0.0 tag. This section records the other four. Each was pre-registered before any sealed scoring, each lock is a SHA-256 digest stored beside the preregistration and re-checked by `tools/check_release.py`, and each track publishes its rejected variants beside its promoted one. None of these four is averaged with another, and chemical combinations is an external benchmark that is never averaged into an Opal-Bench score at all.

The research box recorded every sealed figure below. They were not re-run in this repository; what was re-run here is stated in the [replication report](replication/REPLICATION.md) and in section 10.

### 9.1 `Opal-Norman` — expression response of a CRISPRa gene pair

The track predicts population-mean log2 expression change for a gene pair in K562 CRISPRa, from measured singles and optionally a few measured pairs. `Opal-Norman` is promoted on two benchmarks and **rejected on a third**.

On the sealed Opal-Bench `norman-expression` confirmation it scored **149.392** against the incumbent's 147.649, with DE20 **163.331** against 159.490, and it beat that incumbent at every few-shot budget (`k = 0, 5, 10, 20, 50`) using **20,072 parameters / 37.8 KB gzip** against 20,816 / 39.0 KB. On Ahlmann-Eltze (*Nature Methods*, 2025) mean L2 was **2.2399** against 2.2635 for the incumbent and 2.8759 for additive, a **0.7789×** ratio to additive, with rDelta 0.9026, GI residual r 0.6264 and top-1% GI AUC 0.8801. The paired Wilcoxon test gave **p = 2.46e-4** over 302 pairs at a 57.9% win rate. That fit used 17,332 parameters / 32.8 KB gzip and took 0.291 s. For scale, the seven foundation-model results in the same comparison had L2 between 3.48 and 12.20 and required 32–70 GB of GPU memory.

**PerturBench rejected it.** Cosine logFC was `0.8608` against a locked `> 0.8611` gate, with a CosRank regression (`0.0136` against `0.0117`, additive `0.0058`). It improved RMSE, RMSERank, PearsonDelta over all genes and over 20 DE genes, and CentAcc, and it is still recorded as a rejection, because the gate was written down first.

Two further variants are rejects. `Opal-Norman-Small` **failed Bench A** on a `2.95e-10` pair-symmetry residual against a `< 1e-12` gate, and missed Bench B significance at `p = 0.191`. `Opal-Norman-RankCal` is a **reject rank-fix** on the locked `cosine_logfc_rank < 0.0058` gate, scoring `0.0110` on the RandomState confirmation and `0.0112` in the `default_rng` audit. Seven further hypotheses (H4, H5, H6, H9, H11, H12 and the H7d graph-diffusion variant) are recorded as negatives, and a dev-regime erratum is published in the [research record](norman/RESEARCH_RECORD.md).

### 9.2 `Opal-EmeraldBay` — expression response of a compound pair

The track predicts population-mean expression change for a two-compound combination over 1,024 Ensembl genes, relative to a matched vehicle control. `Opal-EmeraldBay` passed **all four** pre-registered gates on the 12 sealed cell lines and is the only one of these four tracks with no rejected gate.

Its sealed Opal-Bench `emeraldbay-chem` score is **458.64** (#1 of 13), against **208.31** for ZERO and **361.88** for a CPA-style baseline, both measured against the weak ADD anchor. Development cross-validation scored 430.63, and a secondary 2,048-gene sealed check scored 411.38. The shipped export carries 70,140 parameters; the complete fitted footprint counts 82,105. The [model card](emeraldbay/MODEL_CARD.md) records the gates and the [research record](emeraldbay/RESEARCH_RECORD.md) the run.

### 9.3 `Opal-Growth` — fitness of a digenic yeast SGA pair

The track predicts pair fitness on the original assay scale for a digenic yeast SGA pair, from the two single-mutant fitness values. On sealed five-fold Kuzmin SGA (Kuzmin et al., *Science*, 2018), protocol G2-A with zero external data, `Opal-Growth` reached **0.05005 ± 0.00051** RMSE with GI r = **0.6019**. On protocol G2-B, cold-start on unseen queries with MIT STRING v9.1 priors, `Opal-Growth-ColdStart-PPI` reached **0.05949**. A strict ORF-overlap audit re-scored G2-B on the 219 query ORFs with zero presence in the array library, where it reached RMSE **0.05300**, GI r 0.2366, AUROC 0.7814 and AUPR 0.1331, against an earlier ceiling of 0.0906 / 0.6931 / 0.0531.

**The G1 human-to-yeast transfer is rejected.** Its unrounded `k = 0` figure was `0.06292385749939415` against a `0.06292` limit. The rounded value would have passed; the locked rule is applied as written, and the rejection stands.

The promoted model also **loses under stress**. At synthetic label noise σ = 0.05 and σ = 0.10, and with only 10% of the training data, its RMSE against `Opal-Growth-Aniso-r32` was **0.05906 vs 0.05687**, **0.08849 vs 0.06969** and **0.06374 vs 0.06311**. Adaptive Marchenko–Pastur λ scaling remains future work. Four further development negatives are recorded: heteroscedastic `sd`-EM weighting, full row and column variance normalization, G2-B PSD PPR-KRR, and sick-mutant activity scaling.

This is the one track that ships without a fitted checkpoint, because the Kuzmin screen is not redistributed here. The implementation fits in seconds on a CPU from a local copy of the screen.

### 9.4 `Opal-Chem` — percent growth of a two-drug dose-matrix row

The track predicts percent growth for a `(drug A, drug B, cell line, log10 conc A, log10 conc B)` row as a correction to the assay's own `EXPECTEDGROWTH` reference, on the external NCI-ALMANAC / comboFM benchmark of 362,754 rows over 50 FDA drugs, 617 pairs and 60 cell lines. `Opal-Chem` met every pre-registered gate on all three splits.

| Split | `Opal-Chem` | `Opal-Chem-Surface-Lite` | `Opal-Chem-Surface` | HistGBDT | RandomForest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scenario B Primary | **8.912 ± 0.467** | 8.923 ± 0.485, **fail** | 8.920 ± 0.483, **fail** | 8.932 | 9.221 |
| Scenario B Balanced | 8.531 ± 0.087 | **8.214 ± 0.081**, pass | **8.132 ± 0.086**, pass | 8.677 | 9.102 |
| Scenario C, unseen pair | 9.612 ± 0.537 | **9.296 ± 0.548**, pass | **9.235 ± 0.548**, pass | 9.683 | 9.839 |
| Gzip, Balanced | 25.3 KB | 66.8 KB | 145.6 KB | 351.0 KB | 4.16 MB |

The promoted model carries 12,527 parameters at 25.3–25.4 KB gzipped, and 10,559 at 21.8 KB on Scenario C, where fewer training pairs mean fewer per-pair splines. A zero-allocation fast path reproduces the reference path to `1.71e-13`–`1.85e-13` over all 362,754 rows, so every RMSE above is the reference model's as well, and pair symmetry is `2.8e-14`. The fast path predicts 72,500 rows in 50.1 / 53.2 / 39.2 ms on Windows against the reference path's 570.9 / 543.4 / 536.0 ms, and in 39.9 / 39.5 / 30.5 ms on Linux against 591.6 / 639.3 / 620.5 ms: **10.2×–20.3×**. That is faster than RandomForest (59.4 ms, 4.16 MB) and HistGradientBoosting (122.3 ms, 351 KB) at roughly 1/140th and 1/14th of their size.

**Two larger variants are rejects.** `Opal-Chem-Surface-Lite` and `Opal-Chem-Surface` each won Scenario B Balanced and Scenario C by a clear margin on 5 of 5 folds, and each failed Scenario B Primary. The gate required all three splits, so both are rejected. **No threshold was moved after seeing these numbers.**

The cause is diagnosable rather than mysterious. The split key is `mat_id = pair_id * 60 + cell`, so grouped five-fold cross-validation on it starves 12 cell lines per fold: 82.4%–82.9% of test rows land in cells with fewer than 2,000 training rows, 7.4%–19.4% of test rows carry a drug-cell pairing unseen in training, and the median drug-cell training count is 15 against about 200 on Balanced. The extra surface capacity overfits there, and fitting the drug-cell surface inside block-coordinate descent lets it absorb main effects the starved cells then lack. A lean-cell-block remedy moved an inner-development Primary mimic from `8.4720` to `8.3613` while Balanced and Scenario C held; it is **development-only and was deliberately not sealed**, and is labelled as such everywhere it appears.

The release ships this track's weights. The checkpoint in [`release-assets/chem/`](../release-assets/chem/) is fitted on all 362,754 rows, so it is the released predictor rather than an evaluation artefact: the RMSE figures above come from the cross-validated splits, which hold out rows this fit has seen. It reproduces the published footprint exactly, at 12,527 parameters and 25,989 gzipped bytes, with the fast path 1.99e-13 from the reference path and an in-sample RMSE of 8.251.

## 10. Reproducibility engineering

A model is only reproducible if the same inputs give the same answer on another machine, and three defects in this repository failed that standard. Each was measured before and after the change.

**Training row order changed the growth fit.** `OpalGrowthCoComplex.fit` stored stage-1 residuals with `R_raw[query, array] = res`. NumPy fancy-index assignment keeps the last write, so when two training rows described the same `(query, array)` cell, the surviving residual was whichever row came last. Permuting the training rows then moved predictions by `6.9e-2` to `7.4e-2` against a fitness scale of about 1.15, roughly **6%**. Repeated cells are now averaged, which is what the surrounding arithmetic already assumed, since the row and column scaling divides by a count of distinct observed cells. Accumulation runs in a canonical order so the sums do not vary in their last bits either. The row-order shift is now `5.6e-16`, the same floating-point noise as duplicate-free input. A screen with one measurement per cell, the documented input contract, is unaffected.

**The pre-registered seed audit does not test what it appears to test.** The chemical preregistration asks for a cross-process check under `PYTHONHASHSEED=0` against `999`. That check passes, but none of these models iterate an unordered container, so the seed has nothing to perturb; it passes for that reason rather than by chance. The variable that does move the bytes is the BLAS thread count. The same fit under `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=4` produces different stage-1 weights and a different prediction SHA-256, because a threaded matrix product sums its partial results in whatever order the threads finish. **Bit-exactness in this repository is conditional on a fixed thread count, not absolute.** The locked preregistration stands as sealed; this is recorded as what its wording covers, and the reproduction instructions now pin the thread count.

**LAPACK sign and tie conventions leaked into stored weights.** An eigenvector may come back as `v` or `-v`, and a singular pair as `(u, v)` or `(-u, -v)`; both are correct and which one appears depends on the build. Predictions are unaffected, because the coefficients fitted on top absorb the flip, but the stored embeddings are not, so two machines could export weights that differ only in sign and fail a byte comparison. Equal-magnitude eigenvalues and tied selection scores had the same problem through unstable sorting. Sorting is now stable at five sites, and the chemical model pins the sign of each column's largest-magnitude entry. Pinning was verified to be free: predictions and the reference path come out bit-identical, the parameter count is unchanged, and the gzipped archive moves by at most 3 bytes across 9 KB to 173 KB of weights. The Norman and growth checkpoints are deliberately **not** re-signed, because their recorded SHA-256 digests are published and their loader already aligns signs to the frozen coefficients.

One honest caveat on the chemical track's own audit. The Windows machine went offline mid-run, so the cross-process check finished on the Linux box. The promoted model received the full audit the preregistration asks for, with a **0.0** maximum fold RMSE difference across all three splits and all 15 folds. The two rejected models were checked on fold 0 only, where they gave 6 of 6 identical raw `float64` prediction-vector hashes, so for them that mandatory audit is recorded as **partial rather than a full pass**. Their rejection rests on the sealed RMSE gates, not on this audit. Windows and Linux RMSE figures that were collected agreed to three or more decimal places on every checked fold.

## 11. Reproduction and licence

Code and weights are marked [GPL-3.0-only](../LICENSE). The [third-party notices](../THIRD_PARTY_NOTICES.md) record the data terms. The [default trainer](../tools/train_c8.py) and [feature builder](../tools/build_c8_features.py) are in the checkout. The training cache and research feature tables are outside this checkout. The [replication record](replication/REPLICATION.md) describes the checks available here.

- **Records:** [Research-box summary](replication/recorded_results/cycle8_summary.json) and [frozen artifact hash](replication/recorded_results/FROZEN_C8.sha256).
- **Frozen Weights SHA-256:** `3d6655eabdd0eafcc13e81d57987ec9926770a7fd225faf9859086d5850082c7` (`src/weights/default.json`)
- **Pure-NumPy Reference SHA-256:** `476c71e26be5baad906b7a4a31f3ebb380f46e83ddda6bcfc355994b3c4d8666` (research-box reference)
- **Numerical Parity:** Warm-start max abs diff `4.304e-9`; calibration max abs diff `0.0` across $k \in \{0, 5, 10, 20, 50\}$.

The research-box sources for this document are `OPAL_V2_LIFETIME_PREPRINT.md` for the pilots and historical candidate experiments, `REPORT.md` for the final gates and external evaluations, `SPENT_HOLDOUT_LEDGER.md` for holdout status, and `OPAL_BENCH_C8_SUMMARY.md` and `opal_bench_c8_results.json` for the leaderboard and worker measurements. `OOB_FEATURE_ABLATION.json` supplies the feature-availability ablation values. The preceding summary of baseline experiments also uses the historical build notes. The [model card](model_card.md) records the errata, historical baseline losses and measured release limitations.
