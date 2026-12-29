# Opal round two

The frozen two-curve response model scored **0.499639 MSE/MID**, versus **0.527549** for Atlas and **0.568358** for the selected kernel. It won five of six studies against each and passed all seven original protocol checks and all nine additional round-two checks. This is a retrospective replay of six development screens that informed the candidate and the added gates. [Replay lock](LOCK.md) · [Aggregate results](results.json) · [Original protocol](../opal17_research/PROTOCOL.md)

| Evaluation | Two-curve | Atlas or matched purged blend | Matched kernel | Ratio to Atlas or blend, paired 95% interval |
| --- | ---: | ---: | ---: | --- |
| Clean | 0.499639 | 0.527549 | 0.568358 | 0.94709 [0.90204, 0.98985] |
| Novel pairs | 0.607523 | 0.663058 | 0.670626 | 0.91624 [0.86458, 0.96231] |
| Recurring pairs | 0.451693 | 0.545237 | 0.537907 | 0.82843 [0.58376, 1.00338] |
| Pair-purged refit | 0.546373 | 0.589649 | 0.590010 | 0.92661 [0.87177, 0.98024] |
| Random shift | 0.516755 | 0.609859 | 0.638448 | 0.84733 [0.76840, 0.93375] |
| Shared-gene shift | 0.530446 | 0.588543 | 0.621995 | 0.90129 [0.83672, 0.96642] |

The exact probe values for random and shared-gene shifts are 0.5167547533 and 0.5304462514. The handoff gave them to five decimal places as 0.51675 and 0.53045. Both stresses also beat matched BMA, which scored 0.669318 and 0.643127. The paired clean ratio to the kernel was 0.87909 [0.78416, 0.95392], and the pair-purged ratio to the refitted kernel was 0.92604 [0.86331, 0.99088]. The purged candidate scored 0.563661 under the random shift and 0.578713 under the shared-gene shift.

| Clean ratio | DEDE20 | HARLE25 | HORLBECK18 | IN4MER24 | SLC25 | WONG16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| To Atlas | 1.02670 | 0.90593 | 0.95078 | 0.96227 | 0.85875 | 0.98760 |
| To kernel | 0.90702 | 0.67618 | 0.93132 | 0.93815 | 0.86078 | 1.00061 |

Ratios to Atlas at 5, 10, 20 and 50 observations were 0.90270, 0.93604, 0.96063 and 0.99124, within the 1.01 budget limit. DEDE20 was 2.67% worse than Atlas, within the 5% study limit, and its pair-purged score was 4.67% worse than the purged kernel. Dropping DEDE20 and HARLE25 from the outer aggregate gives a 0.93855 ratio to Atlas [0.88353, 0.97827], with four wins in four studies. The training tables for those four folds still include DEDE20 and HARLE25.

The novel stratum improved in every study against Atlas. The recurring interval includes parity, and HORLBECK18 was 57.7% worse than the kernel on its 18 recurring pairs. Across the six target rosters, the 1-, 2- and 3+-study support strata contained 980, 222 and 12 pairs and scored 0.492098, 0.572489 and 0.388018. These counts concern canonical pairs. The study-level growth labels average cell lines, and cell-line identities can recur across sources.

## Controls and portability

Combining the templates mattered on these draws. The fixed MID template scored 0.567570, replacing the product with additivity scored 0.564185, and forcing the product or attenuated template scored 0.541031 and 0.555689. Hard selection and prior-only weights scored 0.508642 and 0.512038. Omitting the tree, the atlas or both scored 0.506759, 0.529179 and 0.579071. Omitting gene propagation changed clean loss to 0.501501 and slightly improved the shared-gene score to 0.529932. Gaussian weighting was close on clean labels at 0.503696 but reached 0.843983 under matched random shifts. The full condition breakdown is in the aggregate results.

Effective floors ranged from 1.319757 to 2.597481 and depend on the most negative single in the target roster. Halving the floor raised clean loss to 0.568633 and doubling it raised loss to 0.512735. The exploratory quantile-floor and positive-tail-prior controls scored 0.498949 and 0.497981 on these same development data. With 50 clean labels, mean product mass was 0.9998 on HARLE25 and 0.9810 on SLC25, and 0.0214 on IN4MER24 and 0.0130 on WONG16. The floor sets the product response's scale and is estimated from the roster, so normalization, outliers and roster changes can alter predictions. Preserve the full frozen unlabeled roster at inference, the original singles units and normalization, canonical gene and pair mapping, the trained projection and atlas recipe, and all three feature assets. Check units, coverage and range before applying the lock on a new screen.

The loader rejects missing or nonfinite required singles, identifiers and outcomes in the pinned tables. Built-in optional features retain their existing defaults. An absent training pair has zero direct atlas offset, and a gene absent from calibration has zero propagated effect. The zero-label branch returns MID and sits outside the scored protocol. On 72 original and 72 purged orientation and score-label permutation checks, swapping every pair and rebuilding its features or permuting score-side labels left the predictions identical. Every corruption used the same calibration indices and shifted labels across methods. All matched draw losses reproduced the Atlas logs exactly in this environment, and every purged match had zero support and identical enabled and disabled blend predictions.

## Replay and footprint

Run from the Opal source checkout with the pinned six `by_source` tables and the local feature cache. The runner defaults to the sibling benchmark path or takes `--bench` pointing at a directory containing `by_source`. It also requires the prior experiment sources and reference records, which live outside the release package.

```powershell
& .venv/Scripts/python.exe experiments/opal17_twocurve/run.py
& .venv/Scripts/python.exe -m pytest -q
& .venv/Scripts/python.exe -m pytest -q experiments/opal17_twocurve/test_twocurve.py experiments/opal17_atlas/test_atlas.py experiments/opal17_research/test_robustness.py experiments/opal17_kernel/test_kernel.py
& .venv/Scripts/python.exe tools/check_release.py
```

The one-thread replay used 100.43 s wall time, 100.03 s CPU time and peaked at 1.73 GB RSS, including comparator fitting, controls, two sets of folds and audits. Across original folds, median candidate draw latency was 0.18–0.72 ms once the roster was prepared. Atlas took 0.73–1.94 ms for the adjusted inference call, plus a separate kernel-matrix preparation median of 0.007–3.80 ms once per draw. Candidate roster and lookup preparation took 0.064–0.252 s, including assembly of the atlas table from fitted training screens. Compact JSON estimates were 36.0–36.2 KB for the tree and response parameters and 1.51–5.13 MB with the atlas. The shared feature cache is 78.1 MB. The primary needs the tree, atlas and features at prediction time. PyTorch and the kernel machinery are used by the matched replay. Exact versions and hashes are in the results. The release suite and targeted suites passed 16 tests each. The release checker passed on the checkout and on the wheel and sdist built from a temporary archive of HEAD.

## Round-three handoff

Freeze the two-curve primary alongside the original Atlas, selected kernel, atlas-free blend and no-atlas two-curve control for independent confirmation. Historical singles normalization may use information from double-perturbation counts. Use a previously unopened, licence-cleared screen with independently measured and normalized singles, and have an outcome custodian seal the roster, draws and labels before scoring. Prespecify minimum support for recurring strata, the pair-purged refit, and cell-line or assay separation if claiming transfer at that level. The development evidence covers study-level cancer-cell-line growth at 5–50 labels. A separate screen is needed to establish new-assay or cell-line transfer.

Preserve source attribution and audit downstream redistribution rights before moving a fitted atlas to another environment. Round one records the source provenance and feature licences, including the GPL terms for the SLKB-derived tables. This replay exports aggregate results and no keyed atlas artifact. [Atlas provenance](../opal17_atlas/README.md#data-terms-and-independent-experiment) · [Third-party notices](../../THIRD_PARTY_NOTICES.md)
