"""Gene-pair priors for any human gene pair (no screen data): STRING v12 combined score (only >= 700 kept; the model uses
the indicator string >= 700) and Ensembl Compara paralog identity (min of both directions, %; max over paralogy records).
Files (package data, src/data/): gene_pair_priors.csv.gz (key = 'A|B' with current NCBI symbols, sorted), gene_synonyms.csv.gz
(unique alias -> current symbol, from NCBI gene_info). Built by tools/build_pair_priors.py; identical features to opal-bench's
bench_priors.csv.gz for every benchmark pair (checked in the research code; that check is not in this repository)."""
import os, numpy as np, pandas as pd
from . import DATA_DIR
def _default_data():
    for d in (os.environ.get("OPAL_DATA_DIR"), DATA_DIR):
        if d and os.path.exists(os.path.join(d, "gene_pair_priors.csv.gz")): return d
    raise FileNotFoundError("gene_pair_priors.csv.gz not found: pass the folder that holds it (src/data in a checkout) or set OPAL_DATA_DIR")
class PairPriors:
    def __init__(self, table, synonyms):
        self.t = table.set_index("key"); self.syn = dict(zip(synonyms.alias, synonyms.symbol))
    @classmethod
    def load(cls, folder=None):
        folder = folder or _default_data(); return cls(pd.read_csv(os.path.join(folder, "gene_pair_priors.csv.gz")), pd.read_csv(os.path.join(folder, "gene_synonyms.csv.gz")))
    def norm(self, g): return self.syn.get(g, g)
    def for_pairs(self, a, b):
        """Return a priors map (index = 'a|b' as given, sorted alphabetically; columns string, para_id) for featurize()."""
        a = pd.Series(a).astype(str).values; b = pd.Series(b).astype(str).values
        x = np.array([self.norm(g) for g in a]); z = np.array([self.norm(g) for g in b])
        u = np.where(x < z, np.char.add(np.char.add(x, "|"), z), np.char.add(np.char.add(z, "|"), x))
        key = np.where(a < b, np.char.add(np.char.add(a, "|"), b), np.char.add(np.char.add(b, "|"), a))
        r = self.t.reindex(u); out = pd.DataFrame({"string": r.string.fillna(0).values, "para_id": r.para_id.fillna(0).values}, index=key)
        return out[~out.index.duplicated()]
