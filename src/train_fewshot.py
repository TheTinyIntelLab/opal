"""Train the 9-feature baseline or another baseline preset on Opal-Bench.
  python -m opal.train_fewshot --out artifacts/opal_baseline.pkl --preset default --depmap DIR
  python main.py train --out artifacts/opal_baseline.pkl --preset default --depmap DIR

The 84-feature release weights use the separate tools/train_c8.py recipe.
DIR must hold DepMap 24Q4 CRISPRGeneEffect.csv and CRISPRInferredCommonEssentials.csv (figshare 27993248, CC BY 4.0),
or the converted ge.npy + ge_genes.csv + CRISPRInferredCommonEssentials.csv."""
import argparse, time, os
try: import resource
except ImportError: resource = None   # Unix-only; peak RSS is not reported without it
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
from .fewshot import Opal
from .depmap import DepMapFeatures
def load_depmap(d):
    if d is None: return None
    if str(d).endswith(".npz"): return DepMapFeatures.from_cache(d)
    if os.path.exists(os.path.join(d, "ge.npy")):
        return DepMapFeatures.from_npy(os.path.join(d, "ge.npy"), os.path.join(d, "ge_genes.csv"), os.path.join(d, "CRISPRInferredCommonEssentials.csv"))
    return DepMapFeatures.from_csv(os.path.join(d, "CRISPRGeneEffect.csv"), os.path.join(d, "CRISPRInferredCommonEssentials.csv"))
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--out", required=True); ap.add_argument("--preset", default="default", choices=["default", "full", "compact", "prior_only"])
    ap.add_argument("--exclude", default="SCHEMATIC25,KLINGBEIL24,BURGOLD25,HAN17", help='comma list of labs to leave out; "" = train on all labs')
    ap.add_argument("--depmap", default=None, help="DepMap directory or depmap_24q4_features.npz (required for --preset default)")
    ap.add_argument("--seed", type=int, default=0, help="warm-start random_state (0 = released member; 1..N-1 = ensemble members)")
    ap.add_argument("--json", default=None, help="also write portable JSON weights (atlas-free presets only)")
    a = ap.parse_args(argv)
    try:
        from opal_bench.data import load_pairs, load_priors
    except ModuleNotFoundError as exc:
        if exc.name != "opal_bench":
            raise
        ap.error("training requires a prepared Opal-Bench checkout installed in this Python environment")
    t = time.time(); c = time.process_time()
    P = load_pairs(); ex = [x for x in a.exclude.split(",") if x]; P = P[~P.lab.isin(ex)]; PR = load_priors().set_index("key"); dm = load_depmap(a.depmap)
    M = Opal(a.preset).train(P[["lab", "key", "a", "b", "sa", "sb", "y"]], PR, depmap=dm, seed=a.seed); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); M.save(a.out)
    if a.json: M.to_json(a.json, meta=dict(trained_on=M.labs, excluded=ex, preset=a.preset, seed=a.seed) if a.seed else dict(trained_on=M.labs, excluded=ex, preset=a.preset))
    rss = "n/a" if resource is None else f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB"
    print(f"preset {a.preset}: trained on {len(M.labs)} labs, {len(P)} pairs; wall {time.time()-t:.1f}s CPU {time.process_time()-c:.1f}s peak RSS {rss}; saved {a.out} ({os.path.getsize(a.out)/1e6:.3f} MB)")

if __name__ == "__main__":
    main()
