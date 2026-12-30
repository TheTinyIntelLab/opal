# Opal negative findings

This log records failed promotion checks, regressions and mixed results, including approaches that helped under narrower conditions. The early release research and the later six-study replay use different comparisons. Read each result against its stated baseline. The six public development studies informed candidate selection. Repeating draws measures sensitivity within those studies. Pair purging removes overlap in pair identity and leaves possible overlap in cell lines and historical normalization.

## Release research

| Experiment | What failed |
| --- | --- |
| Pilots 1–9 | Transferred residuals tied or lost to simple rules. The pooled seven-parameter rule and small MLP lost to `MIN` by 73.0% and 2.4%. Rule selection and pair-label mixing missed their gates, and shrinkage intervals crossed parity. A zero-shot atlas transferred to some nuclease screens but lost on the CRISPRi screen and failed to replicate in three of four later nuclease cohorts. |
| Baseline variants | Technology and zero-shot priors, atlas removal, pair-derived singles, lost-lab fixes, the CRISPRi `MIN` anchor and two ITO21 fixes missed their gates. An asymmetric interval improved coverage by 0.089 against a 0.10 target. Early adaptive Tukey also missed its adoption rule. |
| Cycles 1–2 | The best mixed prior reduced clean loss 2.75% and missed its promotion rules. All six orthogonalized candidates failed the gross-corruption gate, with error 1.017–1.043 times the prior baseline. |
| Cycles 3–5 | The earlier ensemble missed on GSE290153. On GSE343308, the expanded-feature warm start increased clean and corruption error by 6.1% and 9.5%. The subsequent covariance investigation and FORD23 evaluation did not qualify for promotion. |
| Cycles 6–7 | The heterogeneous-DOF blend had strong calibrated accuracy and failed the zero-label guard at 1.5632 times the reference. The wider grid improved on the nine-feature baseline and trailed the leading comparators on its holdout. |

The historical study contains the full pilot and cycle tables and the spent-holdout ledger. [Research preprint](../preprint.md)

## Earlier six-study development experiments

| Experiment | What failed |
| --- | --- |
| Compact 17-feature warm start | Pooled loss was 0.5912 against 0.5905 for frozen Opal v2, which had seen those studies. Error at five labels rose 9.9%. The matched ridge still beat the candidate on HORLBECK18 and SLC25. |
| Transferred covariance | The nested calibration prior improved pooled error by 0.9%, with a paired interval of 0.958–1.020. A later cross-fitted covariance test scored 0.65104 against 0.64600 for its diagonal control and 0.58152 for the half-kernel comparator. A richer symmetric feature probe scored 0.57232 against 0.56836 for the selected kernel. |
| Projected booster and smooth ridge | The selected blend reduced pooled error by 0.37%, short of 2%. The projected tree alone gained 0.04% and smooth ridge raised error by 4.64%. |
| Episodic adaptation | The selected blend scored 0.58211 against 0.56836 for the kernel, a 2.42% regression. Five-label error rose 5.14%. |
| Contamination-aware calibration | The standalone contamination fit raised clean error by 3.07%. Blending it with the Bayesian comparator reduced random and shared-gene stress error by 8.85% and 5.30%, with essentially flat clean loss. Applying the correction to the stronger kernel raised clean error 1.28% across all six studies. A probability-triggered variant still raised clean error 0.81% in its exploratory comparison. |

## Tradeoffs in the retained development sequence

| Experiment | What failed or remained uncertain |
| --- | --- |
| Pair atlas | The clean gain fell from 7.18% to 0.76% after excluding the two highest-overlap studies. The sparse three-or-more-support stratum regressed. Purging all target pairs before training made the atlas and atlas-disabled predictions identical. Raw and shuffled lookup controls weakened or erased the gain. |
| Two-curve calibration | DEDE20 regressed 2.67% versus the atlas, and the recurring-pair interval crossed parity. Gaussian weighting substantially worsened random stress, and changing the response floor shifted accuracy. |
| Six-curve calibration | The 2.21% incremental gain after pair purging had an interval crossing parity. DEDE20 was 6.41% worse than the purged kernel. The two-support stratum regressed, and scaling the tree with noise worsened the worst purged study by 8.4%. |
| Scale-invariant refinement | The roughly 0.8% pooled gains passed the development checks. Random stress still worsened on IN4MER24 and WONG16, WONG16 also regressed under shared-gene stress, and the sparse three-or-more-support stratum worsened. |
| Adaptive tree amplitude | Clean error fell 1.15% standard and 1.19% after purge, below the 5% target. The standard interval crossed parity and random corruption increased five-label error 3.24%. Low-overlap gains were small. |
| Source-trained joint correction and robust likelihood | The source-trained joint correction raised clean error by 1.72% standard and 2.60% after purge. A different challenger improved five-label random stress by 5.35% and 3.33%, but clean gains stayed under 1%. The standard interval crossed parity and the maximum study loss increased. |

## Calibration selection and later residual correction

| Experiment | What failed or remained uncertain |
| --- | --- |
| Variance-based selection | With five calibration examples, error fell 5.72% standard and 5.00% after purge. Pooled gains fell to 1.20% and 0.86%, error rose at 20 and 50 labels, and SLC25 regressed about 3.7%. Separate fixed-draw noise and pooling variants missed the model gate. |
| Five selected examples, then random filling | Pooled gains reached 2.21% and 2.25%. Standard 50-label error rose 0.093%, breaching the no-regression rule. Holding the selection fixed showed that the robust predictor caused the loss at 50 labels. Separate joint and network predictors raised pooled clean and stress errors. |
| Switch back to scale at 50 labels | The workflow gained about 2.4% on the original draws. Fresh-draw intervals crossed parity, the purged five-label gain of 4.40% missed 4.5%, and SLC25 rose 1.20% against a 1% cap. The fixed-draw correction missed the 5% target and worsened both stresses. |
| Leverage-discounted selection | Pooled gains were 2.28–2.83%. HORLBECK18 lost 1.22–3.24%, and locked purged five-label gain of 4.39% missed 4.5%. The method passed on later draws, showing sensitivity to the draw schedule. |
| Feature-distribution coverage | Kernel herding helped HORLBECK18 and raised pooled error 1.22–2.33%, five-label error 1.93–5.05%, and WONG16 error 4.42–8.21%. It also failed shared-gene stress checks on the fresh draws. |
| Source-trained lower-tail residual correction | Standard and purged clean error fell 2.72% and 2.42%, below the 5% requirement on both panels. Recurring-pair error rose 0.93%, fresh purged error narrowly exceeded its ceiling, and one study supplied 67–77% of the gain. In the exploratory controls, a naive residual-scale correction raised standard random-stress error by 40.33%. A tail-only correction helped clean accuracy and raised random-stress error 4.07%. Source-trained stacking and several location or likelihood variants failed to improve clean transfer or preserve stress robustness. |

The frozen residual-correction replay records per-study and per-budget aggregates and the exact gate decisions. [Aggregate replay](residual_correction_replay.json) · [Frozen gates](residual_correction_gates.json)
