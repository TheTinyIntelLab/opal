"""Isolated single-thread scorer for the norman-expression benchmark track.

Matches Opal-Bench's contract:
  - Anchor baseline: ADD (s_a + s_b) = 100.000
  - Few-shot budgets: k in {0, 5, 10, 20, 50}, 20 MD5-seeded draws per k > 0, 1 draw at k = 0
  - Metrics: all-gene MSE ratio vs ADD, top-20 DE-gene MSE ratio vs ADD,
             composite Norman_Score = 100 / sqrt(Ratio_all * Ratio_de20),
             Pearson delta (all genes & top-20 DE genes)
  - Regimes: 0-seen, 1-seen, 2-seen, and LOCO (86-fold DEV / 126-fold FULL)
  - Caps: CAP_CPU = 600s, CAP_RAM = 8 GB, single-thread BLAS/OMP in isolated subprocess
  - Prints replay results without writing a new receipt or changing the historical ledger.
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import runpy
from pathlib import Path
from typing import BinaryIO
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[2]
runpy.run_path(str(ROOT / "tools" / "use_checkout.py"))

from opal.norman_expression import OpalNormanExpression
SPLITS_PATH = BENCH_DIR / "splits.json"
RECEIPTS_DIR = BENCH_DIR / "receipts"
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
SPEC = "opal.norman_expression:make_opal_norman_expression"

CAP_CPU_S = 600.0
CAP_RAM_GB = 8.0


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def load_context_and_truth(data_path: Path | BinaryIO):
    with np.load(data_path, allow_pickle=False) as data:
        ctx = {key: data[key] for key in ("singles", "control_sd", "single_n_cells", "targets", "genes")}
        pairs = data["pairs"].astype(np.int64)
        doubles = data["doubles"].astype(np.float64)
    de20_idx = np.argsort(-np.abs(doubles), axis=1)[:, :20]
    return ctx, pairs, doubles, de20_idx


class HistoricalNorman(OpalNormanExpression):
    """Preserve the pair orientation and floating-point operation order of the sealed run."""

    def fit(self, pairs, y):
        return self._fit(np.asarray(pairs, dtype=np.int64), np.asarray(y, dtype=np.float64))

    def predict(self, pairs):
        return self._predict(np.asarray(pairs, dtype=np.int64))


def pearson_rows(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean(axis=1, keepdims=True)
    b0 = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a0 * b0, axis=1)
    den = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
    r = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return float(np.mean(r))


def eval_metrics(y_pred: np.ndarray, y_true: np.ndarray, y_add: np.ndarray, de20_idx: np.ndarray) -> dict:
    assert y_pred.shape == y_true.shape, f"shape mismatch {y_pred.shape} vs {y_true.shape}"
    assert np.all(np.isfinite(y_pred)), "non-finite predictions"
    row_idx = np.arange(len(y_true))[:, None]

    mse_all = float(np.mean((y_pred - y_true) ** 2))
    mse_all_add = float(np.mean((y_add - y_true) ** 2))

    yp_de = y_pred[row_idx, de20_idx]
    yt_de = y_true[row_idx, de20_idx]
    ya_de = y_add[row_idx, de20_idx]
    mse_de20 = float(np.mean((yp_de - yt_de) ** 2))
    mse_de20_add = float(np.mean((ya_de - yt_de) ** 2))

    return {
        "mse_all": mse_all,
        "mse_all_add": mse_all_add,
        "ratio_all": mse_all / mse_all_add,
        "mse_de20": mse_de20,
        "mse_de20_add": mse_de20_add,
        "ratio_de20": mse_de20 / mse_de20_add,
        "pearson_delta_all": pearson_rows(y_pred, y_true),
        "pearson_delta_de20": pearson_rows(yp_de, yt_de),
    }


def summarize_fewshot(draws_map: dict, ks: list) -> dict:
    per_k = {}
    log_all_k = []
    log_de20_k = []
    for k in ks:
        ds = draws_map[str(k)]
        r_all = float(np.exp(np.mean([np.log(max(x["ratio_all"], 1e-12)) for x in ds])))
        r_de20 = float(np.exp(np.mean([np.log(max(x["ratio_de20"], 1e-12)) for x in ds])))
        p_all = float(np.mean([x["pearson_delta_all"] for x in ds]))
        p_de20 = float(np.mean([x["pearson_delta_de20"] for x in ds]))
        mse_all = float(np.mean([x["mse_all"] for x in ds]))
        mse_de20 = float(np.mean([x["mse_de20"] for x in ds]))
        per_k[str(k)] = {
            "ratio_all": r_all,
            "ratio_de20": r_de20,
            "score_all": 100.0 / r_all,
            "score_de20": 100.0 / r_de20,
            "norman_score": 100.0 / float(np.sqrt(r_all * r_de20)),
            "mse_all": mse_all,
            "mse_de20": mse_de20,
            "pearson_delta_all": p_all,
            "pearson_delta_de20": p_de20,
        }
        log_all_k.append(np.log(r_all))
        log_de20_k.append(np.log(r_de20))
    ratio_all = float(np.exp(np.mean(log_all_k)))
    ratio_de20 = float(np.exp(np.mean(log_de20_k)))
    score_all = 100.0 / ratio_all
    score_de20 = 100.0 / ratio_de20
    norman_score = 100.0 / float(np.sqrt(ratio_all * ratio_de20))
    return {
        "ratio_all": ratio_all,
        "ratio_de20": ratio_de20,
        "score_all": score_all,
        "score_de20": score_de20,
        "norman_score": norman_score,
        "pearson_delta_all": float(np.mean([per_k[str(k)]["pearson_delta_all"] for k in ks])),
        "pearson_delta_de20": float(np.mean([per_k[str(k)]["pearson_delta_de20"] for k in ks])),
        "per_k": per_k,
    }


def peak_ram_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("size", wintypes.DWORD),
                ("page_faults", wintypes.DWORD),
                ("peak_working_set", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t),
                ("peak_paged_pool", ctypes.c_size_t),
                ("paged_pool", ctypes.c_size_t),
                ("peak_nonpaged_pool", ctypes.c_size_t),
                ("nonpaged_pool", ctypes.c_size_t),
                ("pagefile_usage", ctypes.c_size_t),
                ("peak_pagefile_usage", ctypes.c_size_t),
            ]

        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        counters = MemoryCounters()
        counters.size = ctypes.sizeof(counters)
        if not memory_info(current_process(), ctypes.byref(counters), counters.size):
            raise ctypes.WinError()
        return counters.peak_working_set / 1024**2

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def _worker_main(data_path: Path, mode: str, run_loco: bool):
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    with data_path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_hash != splits["data_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {data_path}: {actual_hash} != {splits['data_sha256']}")
        stream.seek(0)
        ctx, pairs, doubles, de20_idx = load_context_and_truth(stream)
    singles = ctx["singles"]
    add_all = singles[pairs[:, 0]] + singles[pairs[:, 1]]
    ks = splits["ks"]

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    # Check exact symmetry and footprint on a full-DEV fit (k=86)
    dev_idx = np.array(splits["dev_idx"], dtype=int)
    m_full = HistoricalNorman(ctx)
    m_full.fit(pairs[dev_idx], doubles[dev_idx])
    fp = m_full.footprint()

    # Symmetry check on first 10 DEV pairs (and reverse order)
    sym_pairs = pairs[dev_idx[:10]]
    p_fwd = m_full.predict(sym_pairs)
    p_rev = m_full.predict(sym_pairs[:, ::-1])
    sym_max_diff = float(np.max(np.abs(p_fwd - p_rev)))

    out = {
        "name": "OPAL_V2_NORMAN_REPRO",
        "spec": SPEC,
        "mode": mode,
        "track": "norman-expression",
        "timestamp_ist": datetime.datetime.now(IST).isoformat(timespec="seconds"),
        "data_sha256": actual_hash,
        "splits_sha256": sha256_file(SPLITS_PATH),
        "symmetry_max_diff": sym_max_diff,
        "footprint": fp,
    }

    if mode == "dev":
        # 1. DEV few-shot k-curve
        fs_draws = {}
        for k in ks:
            res_k = []
            for drec in splits["dev_fewshot"][str(k)]:
                tr = np.array(drec["train_idx"], dtype=int)
                ev = np.array(drec["eval_idx"], dtype=int)
                m = HistoricalNorman(ctx)
                m.fit(pairs[tr], doubles[tr])
                yp = m.predict(pairs[ev])
                res_k.append(eval_metrics(yp, doubles[ev], add_all[ev], de20_idx[ev]))
            fs_draws[str(k)] = res_k
        out["dev_fewshot"] = summarize_fewshot(fs_draws, ks)

        # 2. Classify DEV gene- and pair-fold rows by visibility in their fitted support.
        # Preserve each locked evaluation batch and its prediction order.
        predictions = [[], [], []]
        eval_rows = [[], [], []]
        for fold_key, eval_keys in (
            ("dev_gene_folds", ("eval_0seen_idx", "eval_1seen_idx")),
            ("dev_pair_folds", ("eval_idx",)),
        ):
            for fold in splits[fold_key]:
                tr = np.array(fold["train_idx"], dtype=int)
                support_pairs = pairs[tr]
                m = HistoricalNorman(ctx).fit(support_pairs, doubles[tr])
                visible_targets = np.unique(support_pairs)
                for key in eval_keys:
                    ev = np.array(fold[key], dtype=int)
                    if not ev.size:
                        continue
                    yp = m.predict(pairs[ev])
                    n_seen = np.isin(pairs[ev], visible_targets).sum(axis=1)
                    for seen in np.unique(n_seen):
                        mask = n_seen == seen
                        predictions[seen].append(yp[mask])
                        eval_rows[seen].append(ev[mask])
        for seen, batches in enumerate(eval_rows):
            ev = np.concatenate(batches)
            out[f"dev_{seen}seen"] = eval_metrics(
                np.vstack(predictions[seen]), doubles[ev], add_all[ev], de20_idx[ev],
            )

        if run_loco:
            yp_loco = np.zeros((len(dev_idx), doubles.shape[1]), dtype=np.float64)
            for pos, idx in enumerate(dev_idx):
                tr = np.delete(dev_idx, pos)
                m = HistoricalNorman(ctx)
                m.fit(pairs[tr], doubles[tr])
                yp_loco[pos] = m.predict(pairs[[idx]])[0]
            out["dev_loco"] = eval_metrics(yp_loco, doubles[dev_idx], add_all[dev_idx], de20_idx[dev_idx])

    elif mode == "holdout":
        # 1. Holdout few-shot k-curve (k in {0,5,10,20,50} drawn from DEV, scored on all 40 holdout pairs)
        fs_draws = {}
        for k in ks:
            res_k = []
            for drec in splits["holdout_fewshot"][str(k)]:
                tr = np.array(drec["train_idx"], dtype=int)
                ev = np.array(drec["eval_idx"], dtype=int)
                m = HistoricalNorman(ctx)
                m.fit(pairs[tr], doubles[tr])
                yp = m.predict(pairs[ev])
                res_k.append(eval_metrics(yp, doubles[ev], add_all[ev], de20_idx[ev]))
            fs_draws[str(k)] = res_k
        out["holdout_fewshot"] = summarize_fewshot(fs_draws, ks)

        # 2. Full-DEV train (k=86) evaluated on sealed holdout regimes (0-seen, 1-seen, 2-seen, all)
        hold_idx = np.array(splits["holdout_idx"], dtype=int)
        yp_hold_all = m_full.predict(pairs[hold_idx])
        out["holdout_full_dev"] = {
            "all": eval_metrics(yp_hold_all, doubles[hold_idx], add_all[hold_idx], de20_idx[hold_idx])
        }
        for reg_name in ["0-seen", "1-seen", "2-seen"]:
            r_idx = np.array(splits["holdout_regimes"][reg_name], dtype=int)
            yp_r = m_full.predict(pairs[r_idx])
            out["holdout_full_dev"][reg_name] = eval_metrics(yp_r, doubles[r_idx], add_all[r_idx], de20_idx[r_idx])

        # 3. Full-dataset LOCO (126-fold, leaderboard comparability only)
        if run_loco:
            all_idx = np.arange(len(pairs))
            yp_loco = np.zeros_like(doubles)
            for idx in all_idx:
                tr = np.delete(all_idx, idx)
                m = HistoricalNorman(ctx)
                m.fit(pairs[tr], doubles[tr])
                yp_loco[idx] = m.predict(pairs[[idx]])[0]
            out["full_loco"] = eval_metrics(yp_loco, doubles, add_all, de20_idx)
    else:
        raise ValueError(f"unknown mode {mode}")

    t_cpu1 = time.process_time()
    t_wall1 = time.perf_counter()
    peak_ram = peak_ram_mb()
    out["runtime"] = {
        "cpu_time_s": float(t_cpu1 - t_cpu0),
        "wall_time_s": float(t_wall1 - t_wall0),
        "peak_ram_mb": float(peak_ram),
        "cap_cpu_s": CAP_CPU_S,
        "cap_ram_gb": CAP_RAM_GB,
        "within_caps": bool((t_cpu1 - t_cpu0) <= CAP_CPU_S and (peak_ram / 1024.0) <= CAP_RAM_GB),
    }
    print("__RESULT_JSON__" + json.dumps(out))


def run_isolated(data_path: Path, mode: str, *, run_loco: bool = True) -> dict:
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--data", str(data_path.resolve()), "--mode", mode,
    ]
    if run_loco:
        cmd.append("--loco")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=int(CAP_CPU_S + 120))
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({mode}):\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    marker = "__RESULT_JSON__"
    line = next(line for line in proc.stdout.splitlines() if line.startswith(marker))
    return json.loads(line[len(marker):])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=["dev", "holdout"], required=True)
    parser.add_argument("--loco", action="store_true")
    args = parser.parse_args()
    _worker_main(args.data, args.mode, args.loco)
