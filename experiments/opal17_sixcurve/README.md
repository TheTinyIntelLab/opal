# Opal six-curve replay

The frozen six-curve model passed all 25 gates and scored **0.463571 MSE/MID** against **0.499639** for matched two-curve, a 7.2% reduction across six retrospective development studies. The clean paired ratio was **0.92781 [0.89191, 0.96720]**, with six study wins. The pair-purged gain was smaller and its interval includes parity. These six public studies informed candidate selection. The [replay lock](LOCK.md) fixes the model, gates and matching rules. The [independent recipe](INDEPENDENT.md) defines a separate confirmation run. [Aggregate results](results.json)

## Matched scores

| Evaluation | Six-curve MSE/MID | Two-curve MSE/MID | Ratio to two-curve [paired 95% interval] |
| --- | ---: | ---: | ---: |
| Clean | 0.463571 | 0.499639 | 0.92781 [0.89191, 0.96720] |
| Novel pairs | 0.564945 | 0.607523 | 0.92992 [0.87137, 0.97947] |
| Recurring pairs | 0.426991 | 0.451693 | 0.94531 [0.89334, 0.99714] |
| Four low-overlap studies | 0.458657 | 0.480736 | 0.95407 [0.90944, 0.98756] |
| Pair-purged refit | 0.534317 | 0.546373 | 0.97793 [0.93593, 1.01010] |
| Random shift | 0.482513 | 0.516755 | 0.93374 [0.89194, 0.97023] |
| Shared-gene shift | 0.489376 | 0.530446 | 0.92257 [0.88802, 0.95869] |

Clean performance against the matched kernel was **0.81563 [0.70719, 0.91576]**, with six study wins. On the pair-purged refits the ratio was **0.90561 [0.83747, 0.98871]** against the kernel, with DEDE20 worst at **1.06409**. Against matched two-curve, the worst purged study was HARLE25 at **1.02131**, with three of six study wins. The purged kernel gate is pooled. The 1.05 worst-purged-study gate applies against two-curve. Purged scores under the random and shared-gene shifts were 0.549162 and 0.560947 against matched two-curve scores of 0.563661 and 0.578713.

| Six-curve ratio | DEDE20 | HARLE25 | HORLBECK18 | IN4MER24 | SLC25 | WONG16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean vs two-curve | 0.88595 | 0.86902 | 0.88565 | 0.99039 | 0.95926 | 0.98473 |
| Clean vs kernel | 0.80358 | 0.58761 | 0.82482 | 0.92914 | 0.82571 | 0.98534 |
| Purged vs two-curve | 1.01658 | 1.02131 | 0.88627 | 1.00551 | 0.96025 | 0.98451 |
| Purged vs kernel | 1.06409 | 0.82828 | 0.80204 | 0.96238 | 0.82469 | 0.98320 |

| Six-curve ratio | 5 labels | 10 labels | 20 labels | 50 labels |
| --- | ---: | ---: | ---: | ---: |
| Clean vs two-curve | 0.91102 | 0.91893 | 0.93244 | 0.94931 |
| Clean vs kernel | 0.77350 | 0.80069 | 0.82686 | 0.86421 |
| Purged vs two-curve | 0.95378 | 0.97297 | 0.98601 | 0.99956 |
| Purged vs kernel | 0.84432 | 0.88615 | 0.92821 | 0.96851 |

The original rosters contained 142,522 novel target rows and 1,214 recurring rows, made up of 980 with one supporting training study, 222 with two and 12 with at least three. Clean six-curve losses in those three recurring strata were 0.462308, 0.582317 and 0.352129 versus 0.492098, 0.572489 and 0.388018 for two-curve. The two-support stratum regressed, with SLC25 at 1.29147× its matched two-curve error. The 3+ stratum also had individual study regressions, including IN4MER24 at 1.26614×. HORLBECK18's recurring subset was 1.35493× the selected kernel. These are sparse subsets, so the report gives eligible draw-cell counts by study and losses by study and budget. The low-overlap estimate drops DEDE20 and HARLE25 only from the outer summary.

## Counterexamples and sensitivity

Scaling the tree by `g/.3` improved the clean score to 0.462654 and novel score to 0.5562, but its purged HARLE25 ratio to two-curve was 1.08406, above the 1.05 limit. The higher square-root-tree alternative improved pooled purged loss to 0.532401, with weaker clean stress performance and a clean IN4MER24 ratio of 1.00176. The sparse-grid alternative scored 0.534288 under purge versus 0.534317 for the primary, and lagged on clean and both original stress panels. Dropping the gene term improved the shared-gene score slightly from 0.489376 to 0.488832 while raising clean error to 0.465085. These same-data comparisons describe tradeoffs in the exploratory shortlist.

| Clean sensitivity | Matched two-curve | Six-curve |
| --- | ---: | ---: |
| Locked floor and roster | 0.499639 | 0.463571 |
| 0.001 quantile floor for six-curve | 0.499639 | 0.464131 |
| Half floor for six-curve | 0.499639 | 0.550539 |
| Double floor for six-curve | 0.499639 | 0.495838 |
| Half growth units | 0.507184 | 0.479637 |
| Double growth units | 0.497655 | 0.464666 |
| Remove minimum-low rows from roster estimates | 0.501943 | 0.466095 |
| Estimate roster moments on a deterministic half sample | 0.506098 | 0.464148 |

Effective floors were 1.319757–2.597481. Halving the floor raised HARLE25 to 1.83210× matched two-curve, and doubling it raised HORLBECK18 to 1.08598×. The unit controls rescale singles and labels together and recompute the projected tree and target moments with the same training parameters. The roster controls alter the moment estimates, floor and projection while preserving draws and scored rows. These results make the full unlabeled roster and growth units part of the locked inference recipe.

## Audits and footprint

Both panels reproduced the pinned draw digest `f40ef8a1a05f03b08f040820948adfeff665a90e32169f4c6acd54a912d6b0f3`. Each has 768 draw-budget cells per condition. The Atlas core losses matched in every recorded cell, selected kernel clean losses matched within 4.45 × 10⁻¹⁶, and the two-curve matched aggregates and eligibility counts matched exactly. Every eligible shortlisted draw loss across all methods, conditions, panels and archived masks matched the independently generated reference within 1.62 × 10⁻¹³. Both panels reproduced the saved support-row counts, including zero support and bitwise equality between the two purged blends.

All 144 orientation checks and 144 score-label permutation checks were bitwise invariant. The audits checked disjoint calibration and score sets, correct missing gene and pair lookups, finite predictions and MID at zero calibration. All 3,072 corrupted cells changed the specified number of calibration labels at the original magnitudes and left the scoring data and draw structure intact.

The one-thread replay took 174.0 s wall time and 173.5 s CPU time with peak RSS of 1.73 GB, including fit, matched baselines, both panels, diagnostics and audits. Original-fold median draw latency was 0.65–1.52 ms for six-curve and 0.45–1.38 ms for two-curve. Six-curve p95 latency was 0.91–1.89 ms across original folds. Atlas's adjusted inference took 1.84–2.56 ms at the median, plus 0.02–5.72 ms for shared per-draw kernel matrix setup. Original-fold roster and atlas lookup preparation took 0.10–0.47 s. Compact inference estimates across both panels were 36.1–36.6 KB for the tree and six-curve parameters and 1.51–5.13 MB with the atlas. The shared feature cache occupies 78.1 MB.

## Reproduction

Use the environment versions recorded in the result and the pinned six study tables in `by_source` plus the local DepMap release cache. Run from the repo root. The optional shortlist audit takes the local reference `short.npy`, checks its SHA-256 before loading and compares all eligible values. The experiment can regenerate its figures without the array. The audit remains marked unverified on such a run, and the other reference and draw checks still run.

```powershell
& .venv/Scripts/python.exe -m experiments.opal17_sixcurve.run
& .venv/Scripts/python.exe -m experiments.opal17_sixcurve.run --exploratory-shortlist $shortlistPath
& .venv/Scripts/python.exe -m pytest -q tests
& .venv/Scripts/python.exe -m pytest -q experiments
& .venv/Scripts/python.exe tools/check_release.py
```

Run the two pytest commands in separate Python processes. Research test collection imports scikit-learn, which the release suite explicitly verifies is absent from its inference process. Use `--bench` if the six pinned `by_source` files are outside the default sibling checkout. The development runner does not read other benchmark files. It writes one aggregate JSON report with no pair identities, row indices, labels, predictions, fitted parameters or per-draw losses.

## Minimal untracked dependencies for committing the successful rounds

Paths below are relative to `experiments/`. Preserve the pinned files byte-for-byte. The tracked release code, priors, synonym table and frozen default weights are already in the checkout. Provision the six public input tables and the separately distributed feature cache locally.

| Use | Untracked paths |
| --- | --- |
| Six-curve deliverables | `opal17_sixcurve/{model.py,run.py,LOCK.md,README.md,INDEPENDENT.md,test_sixcurve.py,results.json}` |
| Direct round-two model and pinned matched baseline | `opal17_twocurve/{run.py,LOCK.md,results.json}` |
| Direct Atlas and kernel baseline records and original rules | `opal17_atlas/results.json`, `opal17_kernel/results.json`, `opal17_research/PROTOCOL.md` |
| Transitive replay sources | `opal17_atlas/run.py`, `opal17_kernel/run.py`, `opal17_mixture/run.py`, `opal17_nested/run.py`, `opal17/run.py`, `opal17_research/{robust_reference.py,contamination.py}` |
| Shared input and weight pins | `opal17_nested/results.json` |
| Additional inputs to replay Atlas from scratch | `opal17_atlas/LOCK.md`, `opal17_mixture/results.json` for clean per-draw comparator verification, and `opal17_research/robust_reference.json` for aggregate robust BMA verification |
| Documentation and existing tests for the successful rounds | `opal17_atlas/{README.md,test_atlas.py}`, `opal17_twocurve/{README.md,test_twocurve.py}`. Add `opal17_kernel/test_kernel.py` and `opal17_research/test_robustness.py` to retain the underlying regression tests. |

The saved kernel baseline is sufficient for these replays. Regenerating that earlier baseline also uses the already listed mixture and nested records. Regenerating the upstream nested record itself is outside this replay and additionally uses `opal17/results.json`. The exploratory arrays and probes, older weights, other research results and unrelated experiments can stay local. The Atlas and kernel records carry historical per-draw **losses** required for verification. The new six-curve artifact publishes aggregate diagnostics only.
