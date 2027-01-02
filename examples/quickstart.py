"""Opal v2 quickstart: single-gene scores for every pair + ~20 measured pairs  ->  predictions, 90% intervals, strong-negative score.

Input CSV columns (one row per gene pair in YOUR cell line):
  a, b        gene symbols
  sa, sb      single-gene growth scores (log2 fold change divided by the screen's scale c = -(5th percentile of single-gene LFCs))
  y_measured  measured pair score in the same units for ~20 pairs you screened, empty for the rest
Example data: 765 paralog pairs of HCT116 from Shen et al. 2026, Natl Sci Rev (CC BY 4.0), rescored by opal-bench; 20 marked as measured.
Run from a repository checkout:  python examples/quickstart.py"""
import os, runpy
import numpy as np, pandas as pd
# No weights ship in the package. Opal-FewShot is a release asset, like every other track checkpoint.
FEWSHOT_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "release-assets", "fewshot")
runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "use_checkout.py"))   # not needed once opal is installed
from opal.fewshot import Opal, DepMapFeatures, PairPriors
from opal.depmap import verified_depmap_cache_path

try:
    cache_path = verified_depmap_cache_path()
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc)) from None
model = Opal.from_json(os.path.join(FEWSHOT_WEIGHTS, "opal-fewshot.json"))     # Opal-FewShot: 7-member tree ensemble and 9-block calibrator
depmap = DepMapFeatures.from_cache(cache_path)   # DepMap 24Q4 gene-effect profiles (CC BY 4.0)
priors = PairPriors.load()                                                      # This example computes 17 of 84 features and fills the 67 optional features with 0.0.

screen = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_screen_SHEN26_HCT116.csv"))
screen["key"] = np.where(screen.a < screen.b, screen.a + "|" + screen.b, screen.b + "|" + screen.a)
screen["lab"] = "MY_SCREEN"; screen["y"] = screen.y_measured
X = model.featurize(screen[["lab", "key", "a", "b", "sa", "sb", "y"]], priors.for_pairs(screen.a, screen.b), depmap=depmap)

measured = X[X.y.notna()]                    # the ~20 pairs you measured
rest = X[X.y.isna()].copy()                  # everything else
model.calibrate(measured)                    # Per-screen robust fit averaged over nine design blocks and a prior/noise grid.
rest["pred"] = model.predict(rest)
rest["lo90"], rest["hi90"] = model.interval(rest, alpha=0.1)                 # leave-one-out conformal, ~90% coverage
rest["strong_negative_score"] = model.strong_negative_score(rest)           # rank score in (0, 1]; higher = more likely synthetic-lethal-like

truth = screen.loc[rest.index, "y_truth_for_demo_only"].values
mse = np.mean((rest.pred - truth) ** 2); mse_mid = np.mean((rest.MID - truth) ** 2)
print(f"{len(measured)} measured pairs -> {len(rest)} predicted")
print(f"MSE Opal v2 {mse:.4f} vs MID rule {mse_mid:.4f} (ratio {mse / mse_mid:.3f}); interval coverage {np.mean((truth >= rest.lo90) & (truth <= rest.hi90)):.3f}")
print(rest.sort_values("strong_negative_score", ascending=False)[["a", "b", "sa", "sb", "pred", "lo90", "hi90", "strong_negative_score"]].head(10).round(3).to_string(index=False))
