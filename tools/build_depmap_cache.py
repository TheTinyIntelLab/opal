"""Rebuild depmap_24q4_features.npz from DepMap 24Q4 Public (figshare+ 27993248, CC BY 4.0).
python tools/build_depmap_cache.py DEPMAP_DIR OUT.npz
OUT.npz: src/data/depmap_24q4_features.npz (the default location), or any path you then set as OPAL_DEPMAP_CACHE.
DEPMAP_DIR must hold CRISPRGeneEffect.csv and CRISPRInferredCommonEssentials.csv. The features match the CSV path exactly (checked 2026-11-25)."""
import os, runpy, sys
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "use_checkout.py"))
from opal.depmap import DepMapFeatures
if len(sys.argv) != 3: raise SystemExit(__doc__)
d, out = sys.argv[1], sys.argv[2]
DepMapFeatures.from_csv(os.path.join(d, "CRISPRGeneEffect.csv"), os.path.join(d, "CRISPRInferredCommonEssentials.csv")).save_cache(out)
print("wrote", out)
