"""Opal v2 command line: `python main.py COMMAND` in a checkout, `opal COMMAND` from an installed package.
  quickstart    run examples/quickstart.py on the bundled example screen (checkout only)
  check         dev-only end-to-end check, tools/fewshot_e2e_check.py (checkout only; never scores a holdout; needs opal-bench and scikit-learn)
  train         train a model with opal.train_fewshot (needs opal-bench and scikit-learn); see: train --help"""
import argparse, importlib.util, os, runpy, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _run_script(folder, name, argv=()):
    path = os.path.join(ROOT, folder, name)
    if not os.path.isfile(path): raise SystemExit(f"{folder}/{name} is not in the installed package; run this command from a repository checkout (python main.py ...)")
    old = sys.argv; sys.argv = [path, *argv]
    try: runpy.run_path(path, run_name="__main__")
    finally: sys.argv = old

def _bench_root():
    """The opal-bench checkout behind an editable install, if there is one."""
    spec = importlib.util.find_spec("opal_bench")
    root = os.path.dirname(os.path.dirname(spec.origin)) if spec and spec.origin else None
    if root and os.path.isdir(os.path.join(root, "data", "redistributable")): return root
    raise SystemExit("opal-bench checkout not found; pass --bench PATH")

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "train":   # the remaining options belong to the training command
        from opal.train_fewshot import main as train_main
        return train_main(argv[1:])
    p = argparse.ArgumentParser(prog="opal", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("quickstart", help="run the bundled example screen")
    c = sub.add_parser("check", help="dev-only end-to-end check (no holdout is scored)")
    c.add_argument("--bench", help="opal-bench checkout (default: the one opal_bench is installed from)")
    c.add_argument("--tukey", choices=["on", "off"], default="on"); c.add_argument("--calibration", choices=["robust", "classic"], default="robust")
    sub.add_parser("train", help="train a model")
    a = p.parse_args(argv)
    if a.command == "quickstart": return _run_script("examples", "quickstart.py")
    from opal.depmap import verified_depmap_cache_path
    try:
        verified_depmap_cache_path()
    except (OSError, ValueError) as exc:
        p.exit(1, f"{exc}\n")
    return _run_script("tools", "fewshot_e2e_check.py", ["--bench", a.bench or _bench_root(), "--dev-only", "--tukey", a.tukey, "--calibration", a.calibration])

if __name__ == "__main__":
    sys.exit(main())
