"""Footprint of the model on one dev screen (PARRISH21 from the redistributable opal-bench table; no score is computed or printed).
  python tools/footprint.py BENCH [default|crispri]        BENCH = Opal-Bench checkout; one mode per process
Mirrors the quickstart: load weights + DepMap + priors, featurize one line, calibrate on 20 pairs, predict the rest, 90% intervals.
Peak memory: resource on Unix, psutil on Windows (null if psutil is missing)."""
import os, runpy, sys, time, json
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
def peak_rss_mib():
    try:
        import resource; return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 1)
    except ImportError: pass
    try:
        import psutil; return round(psutil.Process().memory_info().peak_wset / 2**20, 1)
    except ImportError: return None
MODES = ("default", "crispri")
def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] in ("-h", "--help") or (len(sys.argv) == 3 and sys.argv[2] not in MODES): raise SystemExit(__doc__)
    bench, mode = sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "default"
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "use_checkout.py")); sys.path.insert(0, bench)
    import numpy as np
    c0 = time.process_time(); w0 = time.time()
    from opal.fewshot import Opal, DepMapFeatures, PairPriors
    from opal_bench.data import load_pairs
    P = load_pairs(os.path.join(bench, "data", "redistributable")); D = P[P.lab == "PARRISH21"].reset_index(drop=True)
    W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "release-assets", "fewshot", "opal-fewshot.json"); M = Opal.from_json(W); dm = DepMapFeatures.from_cache(); pr = PairPriors.load()
    X = M.featurize(D[["lab", "key", "a", "b", "sa", "sb", "y"]], pr.for_pairs(D.a, D.b), depmap=dm)
    idx = np.random.default_rng(0).choice(len(X), 20, replace=False); m = np.zeros(len(X), bool); m[idx] = True
    t = time.process_time(); M.calibrate(X[m], technology="CRISPRi" if mode == "crispri" else None); cal_ms = 1000 * (time.process_time() - t)
    M.predict(X[~m]); t = time.process_time(); M.interval(X[~m]); int_ms = 1000 * (time.process_time() - t)
    print(json.dumps(dict(mode=mode, pairs=len(X), k=20, calibrate_ms=round(cal_ms, 1), interval_ms=round(int_ms, 1), total_cpu_s=round(time.process_time() - c0, 2),
                          wall_s=round(time.time() - w0, 2), peak_rss_mib=peak_rss_mib(), threads=1, n_params=M.n_params()["total"], weights_bytes=os.path.getsize(W))))
if __name__ == "__main__": main()
