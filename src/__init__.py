# SPDX-License-Identifier: GPL-3.0-only
"""Opal v2 (The Tiny Intelligence Lab): few-shot empirical-Bayes prediction of combinatorial CRISPR pair growth from single-gene scores + ~20 measured pairs.
  from opal.fewshot import Opal, DepMapFeatures, PairPriors      (also available lazily as opal.Opal, ...)
Modules: fewshot (model), depmap (DepMap pair features), priors (gene-pair priors), train_fewshot (training), cli (command line),
zeroshot_atlas / bench_adapter (the rejected zero-shot candidate, kept as a published negative, and the cross-lab Atlas of the full/compact presets).
The separate Norman and growth v3 research models are in opal.norman_v3 and opal.growth_v3."""
import os as _os

BUILD_ID = "2.0.0"   # package version of Opal v2 (PEP 440 needs digits); the distribution version
__version__ = BUILD_ID
# Model files sit inside the package, in a checkout (src/) as in an installed wheel (opal/).
_HERE = _os.path.dirname(_os.path.abspath(__file__))
WEIGHTS_DIR = _os.path.join(_HERE, "weights"); DATA_DIR = _os.path.join(_HERE, "data")

def __getattr__(name):   # lazy: `import opal` loads neither numpy nor pandas
    if name in ("Opal", "OpalEnsemble", "DepMapFeatures", "PairPriors"):
        from . import fewshot
        return getattr(fewshot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
