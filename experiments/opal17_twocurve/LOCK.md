# Opal round-two replay lock

This replay was fixed after the exploratory probe and before running the implementation. All six studies informed development. The primary and gates stay fixed regardless of replay results.

## Inputs and draws

Use only DEDE20, HARLE25, HORLBECK18, IN4MER24, SLC25 and WONG16, in that order. Enforce the six source hashes and three feature hashes in the kernel record. The pinned reference SHA-256 values are:

- Kernel results `44d23e622ec725e0be15ed08fcfa16d5db486853c55e2c702c04fd44326f8da8`
- Atlas results `41fe17a9a91039c37eac94862dbbe65fd713aef0cb703612cd104f6ce029b706`
- Original protocol `62a05503a9329d41145db1d9d69e1f624cb148a330498730869d8bf284a7c5ae`

Hold out entire studies. For draw j of study i permute the target roster with NumPy default_rng and SeedSequence([20261229, i, j]). Use 32 draws, the first k = 5, 10, 20, 50 rows for calibration and the next up to 8,000 for scoring. Replay MID, Residual17, BMA, selected kernel, atlas-free equal blend and Atlas on clean observations and both existing matched shifts. Check every comparator log loss against the Atlas record to absolute tolerance 1e-10 and match the draw hash. Refit the existing nuisance estimates, projected warm tree, atlas, comparator neural prior and bandwidth using only the five training studies. Keep the 4,000-row trained-feature cap and the full nuisance and atlas rosters. In the pair purge delete every target key before any refit, retain the exact target features, draw orders and saved comparator choices, and verify zero query offsets and bitwise equality of the disabled and enabled baseline blend.

## Primary and diagnostic controls

With sorted singles l and u, set F = max(1, -min(l)) over the unlabeled target roster. Use the two symmetric templates l + u + l*u/F and 0.75*MID, with equal prior mass. Keep target nuisance design Z and scale s from the existing feature-only screen design. The normalized fixed offset O is projected tree column 4 plus half the original standardized pair channel. The primary needs neither the neural network nor the kernel.

For each template T and scale g in (0.15, 0.3, 0.6, 1.2) with relative mass (0.5, 1, 0.5, 0.1), set X = Z_cal and t = residual_cal - O_cal - (T_cal - MID_cal)/s. Starting from unit weights, do six weighted solves with P = diag(2,12,20,28), H = X' diag(w) X + P, c = solve(H, X' diag(w) t), e = t - Xc, and updated w = 5/(4+(e/g)^2). Use H from solve six. Softmax the log mass minus k log(g), 2.5 sum(log1p((e/g)^2/4)), c'Pc/(2g^2), and half logdet(H). Predict the weighted mean template plus s times the sum of O, Z times weighted mean c and the existing gene effect of weighted mean e*min(w,1) using the final updated w. At k=0 return MID outside the scored protocol. Missing atlas and calibration-gene lookups add zero. Keep the existing built-in optional-feature defaults and require finite prepared features and calibration labels.

Score the same unpurged draws and conditions for the following controls. Use additive in place of the product, MID as the sole template, forced product, forced attenuated MID, no tree, no atlas, neither offset, no gene term, hard component selection, prior-only component weights and Gaussian likelihood with unit IRLS weights. Floor diagnostics use half and twice F, max(1, -quantile(l, 0.001)), and F with the exploratory product prior multiplier exp(-max(quantile(all singles, 0.95), 0)^2/(2*(0.15*F)^2)). The latter two are exploratory sensitivities. Record unlabeled singles range, observed and effective floors, 95th percentile and product-template mass. Pair-purged controls include the same matched baselines and the no-offset candidate. No diagnostic can replace the primary.

## Scoring and gates

Average log MSE/MID over eligible draws within budget, budgets within study and studies equally, then exponentiate. For comparisons use paired log differences and 4,000 whole-study bootstrap resamples with NumPy default_rng(314159), percentile 95% intervals and strict study wins. Report all conditions for strata 0, 1, 2, 3+ and pooled 1+ supporting training studies, excluding cells with no rows or zero MID denominator. Exclude DEDE20 and HARLE25 outer losses only for the low-overlap sensitivity. Report full kernel, Atlas and BMA comparisons for clean, both shifts and purged results.

The original protocol is unchanged. Apply the same operationalization as the Atlas replay: clean pooled MSE/MID <= 0.53993982, clean ratio to kernel <= 0.95, paired bootstrap upper ratio < 1, at least four kernel study wins, worst kernel study ratio <= 1.05, worst kernel budget ratio <= 1.01, and matched random shift ratio to BMA <= 1.01.

The following are additional round-two gates informed by the probe. Require clean <= 0.97 relative to Atlas, novel <= 0.95 relative to Atlas, the four low-overlap folds <= 0.97 relative to Atlas, recurring <= 1.01 relative to Atlas, largest clean study ratio <= 1.05 relative to Atlas, largest clean budget ratio <= 1.01 relative to Atlas, purged clean <= 0.97 relative to the purged kernel, and each matched stress pooled <= 1.00 relative to Atlas on the original folds.

## Audits and footprint

Audit disjoint draws, score-label permutation, rebuilt reversed pairs, missing lookups, finite solves, calibration-only contamination and k=0 fallback. Check orientation and permutation on draw zero for each study, budget and condition in both unpurged and purged replay. Record one-thread process elapsed and CPU time, peak RSS, draw-only prediction and roster preparation timing summaries, and estimated compact JSON model bytes including atlas entries. Keep only aggregate losses, counts, hashes and measurements. No lookup tables, keys, row indices, features, labels or predictions are exported.
