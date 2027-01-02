# Model Card — Norman Expression (`Opal-Norman`)

- **Model name:** `Opal-Norman`, with the rejected `Small` and `RankCal` variants (`opal.norman`).
- **Benchmark track:** `norman-expression` (scored independently of `fewshot` and `emeraldbay-chem`).
- **Code licence:** `GPL-3.0-only`.

### Recorded identifiers

The names in the left column are used in this repository. Their identifiers in the right column come from hash-locked preregistrations and receipts. Match those identifiers by exact string when looking up recorded results.

| model | identifier in the sealed records |
| --- | --- |
| `Opal-Norman` | `OPAL_V3_NORMAN_BALANCED` |
| `Opal-Norman-Small` | `OPAL_V3_NORMAN_SMALL` |
| `Opal-Norman-RankCal` | `OPAL_V3_NORMAN_RANKCAL` |

The earlier releases `OPAL_V2_NORMAN` and `OPAL_V2_PLUS_NORMAN_SMALL` keep their recorded identifiers because `tools/norman/` uses them to look up receipt filenames.

## The promoted model — `Opal-Norman`

**PerturBench rejected `Opal-Norman`.** It missed the cosine gate (`0.8608` vs the incumbent's `0.8611`) and regressed on CosRank (`0.0136` vs `0.0117`, additive `0.0058`). It improved RMSE, RMSERank, Systema PearsonDelta over all genes and over 20 DE genes, and CentAcc. `Opal-Norman-RankCal` was also rejected, on the locked `cosine_logfc_rank < 0.0058` gate: it scored `0.0110` on the RandomState confirmation and `0.0112` in the default_rng audit, against `0.0058` for raw additive.

On the sealed `norman-expression` confirmation, `Opal-Norman` scored **149.392** vs `OPAL_V2_PLUS_NORMAN_SMALL` at **147.649**, with DE20 **163.331** vs **159.490**. It beat that incumbent at every few-shot budget (`k = 0, 5, 10, 20, 50`) and used **20,072 parameters / 37.8 KB gzip** vs **20,816 / 39.0 KB**. This confirmation is recorded separately from the historical v2 score and promotion verdict below.

On Ahlmann-Eltze (*Nature Methods*, 2025), mean L2 was **2.2399** vs **2.2635** for the incumbent and **2.8759** for additive (**0.7789×** additive). rDelta was **0.9026**, GI residual r **0.6264**, and top-1% GI AUC **0.8801**. The paired Wilcoxon test gave **p = 2.46e-4** and a **57.9%** win rate over **302** pairs. The fitted model used **17,332 parameters / 32.8 KB gzip** and took **0.291 s** to fit. The seven external learned comparators in this comparison had L2 **3.48–12.20** and required **32–70 GB GPU memory**. That study categorises scGPT and scFoundation as foundation models and GEARS as a graph-based deep learning framework, and it fine-tuned those three on this assay rather than applying them without adaptation. Its publicly readable preprint revisions do not report Geneformer, scBERT or UCE and mention CPA only as prior work, but the source data published with the study include all seven comparators, and averaging their per-pair L2 values reproduces all seven quoted figures to four decimals. See the [research record](RESEARCH_RECORD.md) for their verification status.

The DEV audit lead over the incumbent grew from **+3.84** clean to **+22.89** under heavy single-cell noise, and to **+9.02** and **+11.28** with **10%** and **25%** gene dropout. Permuting labels dropped the score to **63.85**, consistent with the audit finding no label leakage. Canonical pair sorting in fit and predict reduced the maximum symmetry residual from **5.3e-10** in the locked implementation to **0.0e+00** in the canonical audit.

Use `from opal.norman import make_opal_norman_balanced`. Pass a context with `singles` (targets × genes), `control_sd` (genes), and `single_n_cells` (targets). Optional `targets` and `gene_symbols` enable cis preservation, and `control` enables the expression floor. Call `fit(pairs, outcomes)` with zero-based target indices and a pair × gene outcome matrix, then `predict(pairs)`. The model can also predict from context alone. See the [v3 research record](RESEARCH_RECORD.md#v3-confirmation-record) for provenance and receipts.

Keep gene columns in the same order across context, outcomes and independent fits. Reordering them consistently preserves the fitted rank in synthetic probes, but small floating-point differences can round to different FP16 coefficients. The exact symmetry claim above applies to swapping the two target indices within a pair.

## Historical v2 model card

- **Model Name:** Opal v2 (Norman Expression Head)
- **Organization:** The Tiny Intelligence Lab (`https://thetinyintelligencelab.vercel.app/`)
- **Track:** `norman-expression` (standalone track scored independently of `fewshot` and `emeraldbay-chem`)
- **Context & Endpoint:** `K562/CRISPRa/Norman2019` population-mean expression-effect vector over 10,623 eligible Ensembl genes (`log2(mean_norm + 1) - log2(control_norm + 1)`, median control library size `14048.0`, exact gene-order parity with Opal v1).
- **Licence:** **GPL-3.0-only** for Opal v2 code and fitted weights. Zero upstream single-cell matrices or third-party embeddings are redistributed.
- **Promotion verdict: not met.** Gates 1 to 5 pass. Gate 6 requires a model both smaller and faster than `OPAL_V1_KERNEL`; it passes on size by 157x gzipped and fails on speed at about 1.75x slower, measured in a paired single-threaded run. The preregistered rule requires both, so promotion is not met. This is recorded as a failed clause rather than a pending one, because the measurement has now been made. What the model does buy, on the same evaluation, is `+22.130` points of Norman Score (`138.564` against `116.434`) at 1/39th the parameters, and that trade is stated rather than the cost being omitted.

---

## 1. Architecture Summary

Opal v2 models pair effects with a closed-form CPU fit. The historical calculation’s maximum pair-order difference was at most `8.9e-16`. The public API canonicalizes each pair before fitting and predicting, so swapping the two target indices gives identical results.

1. **Zero-Shot Empirical Bayes Single Denoising:** Shrinks finite-cell sampling noise in measured singles using `control_sd` and `single_n_cells`: `s_eb = s * s^2 / (s^2 + 1.5 * control_sd^2 / n_cells)`. Leaves strongly perturbed DE genes intact while removing low-SNR sampling noise that `ADD` doubles.
2. **Zero-Shot Concordant Transcriptional Saturation:** `s_a + s_b - 0.30 * 1[s_a * s_b > 0] * sign(s_a) * min(|s_a|, |s_b|)`. Captures promoter/transcriptional saturation on concordantly activated genes with zero pair supervision (`k = 0` sealed score: **117.988**).
3. **Perturbation-Level Epistatic Dominance & Partner-Suppression Law (210 scalar params):**
   `y_epi(a, b) = (1 + d_a - s_b) * s_a + (1 + d_b - s_a) * s_b - 0.30 * conc(s_a, s_b)`
   fitted via closed-form ridge (`lam_epi = 15.0`). Directly captures Norman et al. (2019) dominant-regulator suppression and transfers to `1-seen` pairs with unseen partners.
4. **Multi-Scale Denoised Symmetric Kernel in Singles-SVD Subspace + Sparse Emergent-Gene Head:**
   Symmetric kernel combining partner identity (`w_id = 2.0`), denoised cosine (`w_cos = 1.0`), cosine pair-product (`w_prd = 2.0`), shared-partner × similar-partner `I * C` (`w_ic = 1.5`), dual-scale RBF (`w_rbf = 0.5, w_rbf05 = 0.5`), and intercept (`w_mu = 0.15`) with `k`-adaptive regularization `alpha(k) = 0.25 + 1.5 / sqrt(k)`. Solved in:
   - Exact Singles-SVD subspace (rank `105`; basis deterministically derived from `ctx["singles"]`, zero stored gene-basis parameters), plus
   - Training-residual-selected Sparse Emergent-Gene Head (top `600` orthogonal residual genes, rank `20`), capturing emergent double-only DE targets.
   - The frozen scoring build stores both coefficient heads in `float16`. Its quantization cost was recorded as 0.000 score points in the final footprint comparison.

---

## 2. Sealed `norman-expression` Results and Footprint

Anchor: `ADD` (`s_a + s_b`) = `100.000`. Higher is better. `Norman_Score = 100 / sqrt(Ratio_all * Ratio_de20)` over `k in {0, 5, 10, 20, 50}` (20 MD5-seeded draws per `k > 0`, 1 draw at `k = 0`) in isolated single-thread subprocesses (`CAP_CPU = 600s`, `CAP_RAM = 8 GB`).

| Model | Sealed Norman | Score All | Score DE20 | k=0 | k=5 | k=10 | k=20 | k=50 | r_all | r_de20 | 0-seen (all/de20) | 1-seen (all/de20) | 2-seen (all/de20) | Full LOCO (all/de20) | Params | Gzip (KB) | CPU (s) | RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|---:|
| **OPAL_V2_NORMAN** | **138.564** | **123.885** | **154.983** | **117.99** | **130.58** | **136.81** | **146.30** | **165.65** | **0.8310** | **0.9435** | **0.779/0.578** | **0.700/0.470** | **0.686/0.359** | **0.654/0.513** | **23,560** | **44.0** | 20.79 | 292.3 |
| ADD (Anchor) | 100.000 | 100.000 | 100.000 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.8012 | 0.9261 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 1.000/1.000 | 0 | 0.0 | 0.55 | 146.3 |
| CPA_BIOLORD_CPU | 105.415 | 101.224 | 109.779 | 100.00 | 100.39 | 103.16 | 108.35 | 116.21 | 0.8037 | 0.9288 | 1.001/0.892 | 0.961/0.903 | 0.917/0.599 | 0.842/0.746 | 214,080 | 780.9 | 29.85 | 154.0 |
| GEARS_LITE_CPU | 108.338 | 100.289 | 117.032 | 100.00 | 102.77 | 106.50 | 111.71 | 122.26 | 0.8007 | 0.9288 | 1.002/0.747 | 0.873/0.713 | 0.903/0.541 | 0.839/0.706 | 214,432 | 782.5 | 31.49 | 157.5 |
| MAX_ABS | 98.558 | 103.797 | 93.584 | 98.56 | 98.56 | 98.56 | 98.56 | 98.56 | 0.7995 | 0.9171 | 0.829/0.794 | 0.945/1.025 | 1.114/1.408 | 1.039/1.257 | 0 | 0.0 | 0.77 | 152.2 |
| MID | 67.039 | 97.902 | 45.905 | 67.04 | 67.04 | 67.04 | 67.04 | 67.04 | 0.8012 | 0.9261 | 0.855/2.630 | 1.050/2.030 | 1.096/2.481 | 1.010/2.301 | 0 | 0.0 | 0.58 | 146.1 |
| OPAL_V1_KERNEL | 116.434 | 103.501 | 130.984 | 100.00 | 107.88 | 112.92 | 122.41 | 143.92 | 0.8087 | 0.9317 | 0.943/0.676 | 0.784/0.519 | 0.746/0.415 | 0.683/0.491 | 924,287 | 6,920.4 | 14.50 | 189.6 |
| PCA_LINEAR_RIDGE | 98.539 | 88.645 | 109.537 | 100.00 | 91.50 | 94.37 | 99.64 | 108.36 | 0.7850 | 0.9234 | 1.099/0.730 | 1.086/0.923 | 0.894/0.574 | 0.848/0.653 | 350,559 | 1,275.5 | 31.89 | 173.1 |
| SCLAMBDA_LATENT_CPU | 88.112 | 85.986 | 90.291 | 100.00 | 76.72 | 80.58 | 88.50 | 97.69 | 0.7667 | 0.9154 | 0.970/0.824 | 0.964/0.949 | 0.871/0.539 | 0.887/0.806 | 256,704 | 936.0 | 29.05 | 154.4 |
| SINGLES_RIDGE | 112.943 | 103.999 | 122.657 | 100.00 | 110.50 | 113.43 | 118.23 | 123.84 | 0.8077 | 0.9306 | 0.905/0.708 | 0.892/0.705 | 0.878/0.650 | 0.871/0.728 | 21,246 | 76.8 | 3.72 | 157.9 |
| TRAIN_MEAN | 29.199 | 50.349 | 16.933 | 21.61 | 30.89 | 31.34 | 31.54 | 31.87 | 0.4832 | 0.3712 | 1.487/8.231 | 1.810/4.615 | 1.793/6.600 | 1.658/5.243 | 10,623 | 39.1 | 0.75 | 147.1 |
| ZERO | 21.613 | 37.840 | 12.344 | 21.61 | 21.61 | 21.61 | 21.61 | 21.61 | 0.0000 | 0.0000 | 2.209/11.667 | 2.730/6.978 | 2.807/10.304 | 2.452/8.126 | 0 | 0.0 | 0.58 | 146.6 |

*(Note: `OPAL_V2_NORMAN` uses **39.2x fewer parameters** and **157x smaller gzipped artifact** than `OPAL_V1_KERNEL`, while outperforming it by **+22.13 points** on the sealed holdout!)*

The `116.434` baseline is a blind refit of the v1 kernel on this split. The original v1 checkpoint had no honest held-out pair score. Its training pairs overlap 27 of the 40 sealed pairs, and its expression-development report recorded a failed hypothesis. [Research record](RESEARCH_RECORD.md)

---

## 3. Pre-Registered Promotion Gate Checklist

1. **Beat `ADD` overall (`Norman > 103.0`, `All > 102.0`, `DE20 > 102.0`):** PASS — `138.564` (`All = 123.885`, `DE20 = 154.983`).
2. **Beat every registered baseline:** PASS. The model led the 12-model comparison set, scoring +22.130 over `OPAL_V1_KERNEL` (`116.434`) and +25.621 over `SINGLES_RIDGE` (`112.943`).
3. **Generalize across all 3 regimes (`0-seen`, `1-seen`, `2-seen` at `k = 86`):** PASS — `0-seen` ratio `0.779/0.578` (Comp `149.07`), `1-seen` `0.700/0.470` (Comp `174.23`), `2-seen` `0.686/0.359` (Comp `201.48`).
4. **No degradation at `k = 0` (composite ratio `<= 1.00`):** PASS — `k = 0` score `117.988` (ratio `0.848`).
5. **Exact pair-order symmetry (`<= 1e-10`):** PASS — `4.44e-16`.
6. **Small-model footprint and speed.** **FAIL.** The gate asks for a model both smaller and faster than `OPAL_V1_KERNEL`. It is decisively smaller: `23,560` parameters against `924,287` (39x fewer) and `44.0 KB` gzipped against `6,920.4 KB` (157x smaller), and the sealed run met the caps. It is **slower**. A paired, single-threaded A/B/A/B run on one machine on 2 January 2027 measured `17.40 s` and `17.48 s` CPU for v2 against `9.92 s` and `9.97 s` for v1 on the full holdout plus LOCO workload, so v2 is about **1.75x slower** (`17.44 s` against `9.95 s`) and also uses more peak RAM (`291.6 MB` against `190.2 MB`). The earlier receipt figures of `20.79 s` and `14.50 s` were taken about 45 minutes apart and were never a paired measurement; this one is, and it settles the clause against us.

---

## 4. Provenance & Licences

The primary data came from GEO `GSE133344` (Norman et al., *Science* 2019, DOI `10.1126/science.aax4438`). The historical build matched the v1 references derived from scPerturb v1.1, Zenodo `7278143` (CC BY 4.0), within `6.3e-6`. [Frozen source notes](../../tools/norman/bench/DATA_LICENSES.md)

---

## 5. Limitations & Honest Scope

- **Assay-local observed-single model:** Requires measured single-perturbation expression profiles (`singles`, `control_sd`, `single_n_cells`) in the target context (`K562/CRISPRa/Norman2019`). Not a cold-gene or cross-cell-line zero-single predictor.
- **Population-mean effects only:** Predicts mean `log2` fold-change vectors, not single-cell distributions or causal regulatory mechanisms.
- **Finite-cell sampling noise floor:** Split-half analysis shows 32.8% of `ADD`'s all-gene MSE (and 4.9% of top-20 DE MSE) is irreducible sampling noise.
- **Preprocessing contract.** The nine steps that fix the bytes of the preregistered `norman_log2.npz`, including the `control_sd` definition and the split-half traversal order, are recorded in [the preprocessing contract](PREPROCESSING_CONTRACT.md). The sealed replay reproduces both frozen receipts to `2.84e-14` when given an archive at that digest.
- **Negative results retained:** See `RESEARCH_RECORD.md` for full documentation of architectures that failed or underperformed (global linear shrinkage `BioLaw8`, `BioDeepSetsMLP`, quadratic `SCLAMBDA_LATENT_CPU`, `PCA_LINEAR_RIDGE`, `gEB` stacking, and singles-ranked emergent gene selection).
- **DEV regime erratum.** Frozen DEV regime metrics used the original fold labels. The replay now assigns each DEV evaluation row by the targets present in its fitted support. The corrected DEV results are in the [research record](RESEARCH_RECORD.md#dev-regime-erratum).

## Load or replay the release

### Balanced model

The promoted Balanced inference checkpoint is fitted on all 126 measured pairs. It includes pairs used in the sealed evaluation, so use the confirmation record for held-out scores. Supply the original ordered log2 context with `singles`, `control`, `control_sd`, `single_n_cells`, `targets`, and `gene_symbols`. The loader checks those inputs and reconstructs the expression bases.

```python
from opal.norman import OpalNorman

model = OpalNorman.from_checkpoint(
    "release-assets/norman/opal-norman-balanced-full126.npz", context
)
predictions = model.predict(query_pairs)
```

Keep the [Balanced manifest](../../release-assets/norman/opal-norman-balanced-full126.json) next to the checkpoint. Rebuild with `python tools/norman/build_balanced_checkpoint.py --data /path/to/norman_log2.npz --out-dir /path/to/new-output`.

### Historical expression checkpoints

Pass the measured `singles` matrix, per-gene `control_sd`, per-target `single_n_cells`, and the exact ordered `genes` and `targets` from the original assay context. The loader verifies the manifest, checkpoint SHA-256 and order hashes, then reconstructs the singles SVD and aligns its signs to the frozen coefficients. Pair input is an integer array of shape `(n_pairs, 2)` indexing the original target order.

```python
from opal.norman_expression import OpalNormanExpression

model = OpalNormanExpression.from_checkpoint(
    "release-assets/norman/opal_v2_norman_dev86.npz", context
)
predictions = model.predict(query_pairs)
```

The dev86 checkpoint was fitted on development pairs and evaluated on the sealed holdout. The full126 checkpoint includes all 126 measured pairs, including the sealed pairs, and is intended for inference. For a fit from measured support, use `OpalNormanExpression(context).fit_support(support_pairs, support_profiles)`.

```bash
python tools/norman/reproduce.py --data /path/to/norman_log2.npz
python tools/norman/build_release.py --data /path/to/norman_log2.npz --out-dir /path/to/new-output
```

Supply the byte-exact prepared dataset externally. The preregistration SHA-256 covers the original `splits.json`, including its historical absolute `data_path` field. The replay uses the explicit `--data` argument. The source distribution includes text metadata. Supply the separate assets directory with `--release-dir` if you are running from an extracted source distribution. Replay compares to the historical receipts without changing them. A rebuild writes to a new directory, and archive bytes can vary by platform. On the Windows verification run, the DEV score was 127.581667 and the sealed score was 138.564468, both within `2.84e-14` of the recorded scores. The frozen and rebuilt checkpoints agreed with fresh fits within FP16 tolerance.
