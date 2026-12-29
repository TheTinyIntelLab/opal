# Opal 17-feature research protocol

This local protocol sets the decision rule before the new candidates are evaluated. The six pinned studies have informed earlier Opal development, so even a nested result on them is development evidence. Independent confirmation requires a separate, previously unused, licence-cleared cancer-cell-line dataset with an outcome custodian. The custodian should retain labels until the candidate, feature recipe, baseline, scoring code and rules have been locked.

## Development decision

- Use the same six pinned public developmental source tables, the same feature assets and the same measurement budgets of 5, 10, 20 and 50 pairs. Keep entire studies together. Inner selection uses only training studies. Fix all candidate and rival draws to identical seeds and cap non-calibration scoring rows at 8,000 per draw. Exclude every calibration row from scoring. Record study overlap and that pair and cell-line identities can recur across studies.
- Compare against MID, the original 17-feature warm start, the selected Bayesian blend, and the strongest comparable previous policy. The saved kernel policy has a study-balanced pooled MSE/MID of 0.56835771 on these draws. Reproduce that reference or disclose any comparator whose score is available only from the pinned saved record.
- Use paired log MSE/MID averaged equally by study, draw and budget. A candidate qualifies for independent confirmation at 5% lower pooled MSE than the kernel reference, or MSE/MID at most 0.53993982, with the upper bound of a paired whole-study 95% bootstrap ratio below 1. Require four of six study wins, no study more than 5% worse pooled and no budget more than 1% worse. Each threshold applies to the selected policy across outer folds.
- To recommend a candidate for independent testing, also require a matched corruption comparison. Inject signed errors of three screen-scale units into 10% of calibration labels rounded up, using fixed independent seeds and the same corrupted calibration labels for all methods. Report paired clean and corrupted scores, model bytes, wall time and peak process memory when measured. The primary corruption guard is an aggregate MSE ratio no higher than 1.01 against the Bayesian comparator replayed on the same corruptions.
- Report every completed candidate and its controls, including failures and subgroup regressions. Report any protocol deviation and its impact. Passing development checks permits freezing a candidate for independent evaluation. All estimates remain limited by repeated use of six development studies, and comparisons to the frozen release are descriptive because it trained on those studies.

Keep only trained parameters and aggregate losses in the experiment directory. Read the allowlisted per-source inputs and verify their existing hashes before evaluation. Run locally against already available data and keep independent, restricted and previously spent outcomes outside the runner.

## Independent scoring lock

Before scoring, record hashes of the candidate parameters, runner, environment lock, feature assets, cohort roster, target labels and deterministic draw list. Give the prediction process the held-out screen's singles, pair identities and only the registered calibration labels. Audit licences, earlier exposure, cohort aliases, pair overlap and independently measured singles using metadata before accepting the screen. Have the custodian record each attempt and run scoring against the sealed outcome hash. Publish study-level clean and corrupted comparisons, losses and amendments together. An independent custodian and an eligible unopened screen have not been established for this round.

## Literature informing the design

The Ahlmann-Eltze et al. transcriptomic evaluation motivates strong simple controls and clear split definitions. It measures an endpoint different from these growth summaries. [Nature Methods](https://doi.org/10.1038/s41592-025-02772-6)

Qin et al. use single-perturbation effects and adaptive embeddings for low-data combinatorial growth prediction. Their active-learning evaluation motivates a capacity check at each calibration budget. The Opal comparison uses fixed paired calibration draws. [ICML 2025](https://proceedings.mlr.press/v267/qin25g.html)

Bertinetto et al. train few-shot representations by differentiating through a closed-form ridge solve. This supplies the optimization precedent for training the episode model through its calibration step. Their benchmark concerns image classification. [ICLR 2019](https://arxiv.org/abs/1805.08136)
