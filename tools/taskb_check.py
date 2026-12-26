"""opal-bench task b (held-out genes within one lab) on the public dev labs, through the package code path.
  python tools/taskb_check.py BENCH        BENCH = opal-bench checkout (reads data/redistributable only; test labs are excluded)
Checks: every fold runs, uses the 4-parameter fallback (one training lab), and the 12-lab geometric-mean ratio to MID equals the value replicated
on 26 Dec 2026 (0.4033, the table the shipped weights were trained on; the research-box rerun on it gave the same value to ~3e-16). The box record in
docs/replication/recorded_results/taskb_outcome.json (0.4514, 65 folds with the restricted DU17; 0.4552 on these 60 folds) was computed on the box's
research cohort, whose sa, sb and y values differ from the public table's. Training is in-lab only, so the training pool does not matter.
See docs/replication/REPLICATION.md, "Task b data: resolved"."""
import json, os, runpy, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
EXPECTED = dict(labs=12, folds=60, ratio_vs_MID=0.4033156659784694)
def main():
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"): raise SystemExit(__doc__)
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "use_checkout.py")); sys.path.insert(0, sys.argv[1])
    import numpy as np, pandas as pd
    from opal.fewshot import Opal
    from opal_bench import data, fewshot as F
    dev = data.load_pairs(os.path.join(sys.argv[1], "data", "redistributable")); dev = dev[~dev.lab.isin(F.TEST_LABS)].copy(); dev["unit"] = dev.lab
    rows, fails = [], []
    for (lab, fold), held in data.gene_split_rows(dev).groupby(["lab", "fold"]):
        train = dev[data.gene_split_train_mask(dev, lab, fold)][F.PREDICTOR_COLUMNS + ["y"]]; ev = held[F.PREDICTOR_COLUMNS]
        try:
            m = Opal("default").train(train, None); p = np.asarray(m.predict(m.featurize(ev, None))); y = held.y.to_numpy()
            rows.append(dict(lab=lab, fold=int(fold), mode=m.mode, n_params=int(m.n_params()["total"]), sse=float(np.sum((p - y) ** 2)), mid_sse=float(np.sum((ev.MID.to_numpy() - y) ** 2))))
        except Exception as e: fails.append(dict(lab=lab, fold=int(fold), err=repr(e)[:300]))
    if not rows: raise SystemExit(f"TASKB FAIL: no fold ran {fails[:3]}")
    R = pd.DataFrame(rows); s = R.groupby("lab")[["sse", "mid_sse"]].sum(); ratio = float(np.exp(np.log(s.sse / s.mid_sse).mean()))
    checks = dict(all_folds_ran=not fails and len(R) == EXPECTED["folds"], labs=len(s) == EXPECTED["labs"], all_fallback=set(R["mode"]) == {"fallback"},
                  four_params=set(R.n_params) == {4}, ratio=bool(np.isclose(ratio, EXPECTED["ratio_vs_MID"], rtol=1e-6)))
    print(json.dumps(dict(labs=sorted(s.index), folds_run=len(R), failures=fails, ratio_vs_MID=ratio, checks=checks), indent=1))
    print("TASKB", "PASS" if all(checks.values()) else "FAIL"); sys.exit(0 if all(checks.values()) else 1)
if __name__ == "__main__": main()
