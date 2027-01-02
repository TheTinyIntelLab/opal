# SPDX-License-Identifier: GPL-3.0-only
"""Opal v2 (The Tiny Intelligence Lab): few-shot empirical-Bayes prediction of combinatorial CRISPR pair growth from single-gene scores + ~20 measured pairs.
  from opal.fewshot import Opal, DepMapFeatures, PairPriors      (also available lazily as opal.Opal, ...)
Modules: fewshot (model), depmap (DepMap pair features), priors (gene-pair priors), train_fewshot (training), cli (command line),
zeroshot_atlas / bench_adapter (the rejected zero-shot candidate, kept as a published negative, and the cross-lab Atlas of the full/compact presets).
The separate research tracks are in opal.norman (Norman expression; the earlier released expression model is opal.norman_expression),
opal.growth (digenic yeast SGA fitness), opal.emeraldbay (chemical expression) and opal.chem (chemical combination growth).
Only the repository carries a version; no module, class or function does."""
import os as _os

BUILD_ID = "2.0.0"
__version__ = BUILD_ID
# Pair priors sit inside the package, in a checkout (src/) as in an installed wheel (opal/).
# Fitted weights do not: every model is a separate release asset under release-assets/, loaded by path.
_HERE = _os.path.dirname(_os.path.abspath(__file__))
DATA_DIR = _os.path.join(_HERE, "data")

def __getattr__(name):   # lazy: `import opal` loads neither numpy nor pandas
    if name in ("Opal", "OpalEnsemble", "DepMapFeatures", "PairPriors"):
        from . import fewshot
        return getattr(fewshot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
