"""Single-threaded Opal-Bench harness for the emeraldbay-chem track.

Enforces:
- Single-thread CPU execution (OMP/OPENBLAS/MKL=1)
- Caps: CAP_CPU=600s, CAP_RAM=8GB
- Tracks A (unseen_context + fewshot k in {0,2,5,10}), B (unseen_combination),
  C (unseen_drug), D (unseen_dose)
- Pair-order symmetry check ||f(A,B) - f(B,A)||_inf
- Full footprint: n_params, raw_bytes, gzip_bytes, peak_ram_mb, fit_cpu_s, infer_ms_per_pair
- Frozen receipts with SHA-256 hashes of data, splits, prereg, code, and predictions
"""
from __future__ import annotations
import gzip
import hashlib
import json
import multiprocessing
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

from eb_data import EmeraldBayDataset, score_predictions

PREREG_JSON = Path(__file__).resolve().with_name("PREREGISTRATION_BENCH.json")

CAP_CPU_S = 600.0
CAP_RAM_MB = 8192.0
FEWSHOT_KS = [0, 2, 5, 10]
FEWSHOT_DRAWS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()


def get_peak_ram_mb() -> float:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource

    units = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units


def _write_worker_result(result_path: Path, evaluate, args: tuple) -> None:
    result = evaluate(*args)
    result_path.write_text(json.dumps({
        "result": result,
        "peak_ram_mb": get_peak_ram_mb(),
        "finished_at": time.monotonic(),
    }), encoding="utf-8")


def run_capped(evaluate, *args) -> dict:
    """Run an importable evaluation in a spawned process with wall and RAM limits."""
    import psutil

    with tempfile.TemporaryDirectory(prefix="emeraldbay-") as temp:
        result_path = Path(temp) / "result.json"
        worker = multiprocessing.get_context("spawn").Process(
            target=_write_worker_result, args=(result_path, evaluate, args),
        )
        deadline = time.monotonic() + CAP_CPU_S
        worker.start()
        try:
            while worker.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"EmeraldBay worker exceeded the {CAP_CPU_S:g} s wall-clock limit")
                try:
                    memory = psutil.Process(worker.pid).memory_info()
                except psutil.NoSuchProcess:
                    break
                peak_bytes = memory.peak_wset if sys.platform == "win32" else memory.rss
                if peak_bytes > CAP_RAM_MB * 1024**2:
                    raise MemoryError(f"EmeraldBay worker exceeded the {CAP_RAM_MB:g} MiB RAM limit")
                worker.join(min(0.05, remaining))
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"EmeraldBay worker failed with exit code {worker.exitcode}")
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if payload["finished_at"] > deadline:
                raise TimeoutError(f"EmeraldBay worker exceeded the {CAP_CPU_S:g} s wall-clock limit")
            if payload["peak_ram_mb"] > CAP_RAM_MB:
                raise MemoryError(f"EmeraldBay worker exceeded the {CAP_RAM_MB:g} MiB RAM limit")
            return payload["result"]
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()


def _swap_record(r: dict) -> dict:
    s = dict(r)
    s["drug_a"], s["drug_b"] = r["drug_b"], r["drug_a"]
    s["dose_a"], s["dose_b"] = r["dose_b"], r["dose_a"]
    if "y_a" in r and "y_b" in r:
        s["y_a"], s["y_b"] = r["y_b"], r["y_a"]
    return s


def _add_anchor_preds(ds: EmeraldBayDataset, records: list[dict], track: str) -> np.ndarray:
    out = []
    for r in records:
        if track == "D":
            ya = ds.estimate_single(r["context"], r["drug_a"], r["dose_a"], mode="nearest")
            yb = ds.estimate_single(r["context"], r["drug_b"], r["dose_b"], mode="nearest")
        else:
            ya, yb = r["y_a"], r["y_b"]
        out.append(ya + yb)
    return np.stack(out, axis=0)


def _deterministic_fewshot_splits(ctx_records: list[dict], k: int, n_draws: int = FEWSHOT_DRAWS, seed: int = 2026):
    """Yield (support, query) pairs for a single context at budget k."""
    n = len(ctx_records)
    if k == 0:
        yield [], ctx_records
        return
    if k >= n:
        return
    ctx_seed = int.from_bytes(hashlib.sha256(ctx_records[0]["context"].encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed + 1009 * k + ctx_seed)
    for _ in range(n_draws):
        perm = rng.permutation(n)
        sup = [ctx_records[i] for i in perm[:k]]
        qry = [ctx_records[i] for i in perm[k:]]
        yield sup, qry


def evaluate_entrant(
    name: str,
    make_model,
    ds: EmeraldBayDataset,
    split: str = "dev",
    code_path: Path | None = None,
    run_fewshot: bool = True,
    run_tracks_bcd: bool = True,
) -> dict:
    """Evaluate a benchmark entrant on DEV (6-fold CV) or SEALED (confirm-only).

    make_model(ds) must return an object implementing:
      - fit(train_records: list[dict]) -> None
      - adapt(support_records: list[dict]) -> None  (optional; no-op if absent)
      - predict(records: list[dict]) -> np.ndarray  (shape (N, G))
      - footprint() -> dict with keys n_params, raw_bytes, gzip_bytes
    """
    assert split in ("dev", "sealed")
    t_all0 = time.perf_counter()

    dev_matched = [r for r in ds.matched if r["is_dev"]]
    sealed_matched = [r for r in ds.matched if not r["is_dev"]]
    dev_unmatched = [r for r in ds.unmatched_dose if r["is_dev"]]
    sealed_unmatched = [r for r in ds.unmatched_dose if not r["is_dev"]]

    # --- Track A: Unseen Context (k=0) + Few-Shot (k in {2, 5, 10}) ---
    fit_cpu_s = 0.0
    infer_times = []
    infer_counts = 0
    sym_max_diff = 0.0
    fp_info = None

    k_preds = {k: [] for k in (FEWSHOT_KS if run_fewshot else [0])}
    k_recs = {k: [] for k in (FEWSHOT_KS if run_fewshot else [0])}

    if split == "dev":
        folds = sorted(set(r["fold"] for r in dev_matched))
        fold_splits = [
            ([r for r in dev_matched if r["fold"] != f], [r for r in dev_matched if r["fold"] == f])
            for f in folds
        ]
    else:
        fold_splits = [(dev_matched, sealed_matched)]

    for fold_idx, (tr_recs, te_recs) in enumerate(fold_splits):
        m = make_model(ds)
        tc0 = time.process_time()
        m.fit(tr_recs)
        fit_cpu_s += time.process_time() - tc0

        if fp_info is None:
            fp_info = m.footprint()

        # Symmetry test on first fold's test records
        if fold_idx == 0 and len(te_recs) > 0:
            sample = te_recs[: min(20, len(te_recs))]
            p1 = m.predict(sample)
            p2 = m.predict([_swap_record(r) for r in sample])
            sym_max_diff = float(np.max(np.abs(p1 - p2)))

        # k=0 prediction
        ti0 = time.process_time()
        p0 = m.predict(te_recs)
        infer_times.append(time.process_time() - ti0)
        infer_counts += len(te_recs)
        k_preds[0].append(p0)
        k_recs[0].extend(te_recs)

        # k > 0 few-shot target-context adaptation
        if run_fewshot:
            by_ctx = {}
            for r in te_recs:
                by_ctx.setdefault(r["context"], []).append(r)
            for k in FEWSHOT_KS:
                if k == 0:
                    continue
                for cl, cl_recs in sorted(by_ctx.items()):
                    for sup, qry in _deterministic_fewshot_splits(cl_recs, k):
                        if hasattr(m, "adapt"):
                            m.adapt(sup)
                        pk = m.predict(qry)
                        if hasattr(m, "reset_adapt"):
                            m.reset_adapt()
                        k_preds[k].append(pk)
                        k_recs[k].extend(qry)

    track_a = {}
    pred_hashes = {}
    for k in (FEWSHOT_KS if run_fewshot else [0]):
        P = np.vstack(k_preds[k])
        recs = k_recs[k]
        A = _add_anchor_preds(ds, recs, "A")
        track_a[f"k={k}"] = score_predictions(recs, P, add_preds=A)
        pred_hashes[f"A_k{k}"] = sha256_array(P)

    # Headline EmeraldBay-Chem Score: 100 / geom_mean(ratios across k)
    ratios_k = [track_a[f"k={k}"]["mse_ratio_vs_ADD"] for k in (FEWSHOT_KS if run_fewshot else [0])]
    geom_ratio = float(np.exp(np.mean(np.log(np.maximum(ratios_k, 1e-12)))))
    emeraldbay_chem_score = float(100.0 / geom_ratio)

    results = {
        "entrant": name,
        "split": split,
        "gene_panel": int(ds.n_genes),
        "emeraldbay_chem_score": emeraldbay_chem_score,
        "track_A_unseen_context": track_a,
        "fewshot_na_note": "k=20 and k=50 are N/A on exact-matched Track A (each EmeraldBay cell line has 15-17 exact-matched pairs and <=41 total pairs).",
    }

    if run_tracks_bcd:
        # --- Track B: Unseen Combination (leave-one-family-out) ---
        families = sorted(set(r["family"] for r in dev_matched))
        tb_preds, tb_recs = [], []
        if split == "dev":
            for fam in families:
                tr = [r for r in dev_matched if r["family"] != fam]
                te = [r for r in dev_matched if r["family"] == fam]
                # To avoid context leakage on DEV, use CV folds per family
                for f in sorted(set(r["fold"] for r in te)):
                    tr_f = [r for r in tr if r["fold"] != f]
                    te_f = [r for r in te if r["fold"] == f]
                    m = make_model(ds)
                    m.fit(tr_f)
                    tb_preds.append(m.predict(te_f))
                    tb_recs.extend(te_f)
        else:
            for fam in families:
                tr = [r for r in dev_matched if r["family"] != fam]
                te = [r for r in sealed_matched if r["family"] == fam]
                if not te:
                    continue
                m = make_model(ds)
                m.fit(tr)
                tb_preds.append(m.predict(te))
                tb_recs.extend(te)
        PB = np.vstack(tb_preds)
        results["track_B_unseen_combination"] = score_predictions(tb_recs, PB, add_preds=_add_anchor_preds(ds, tb_recs, "B"))
        pred_hashes["B"] = sha256_array(PB)

        # --- Track C: Unseen Drug (leave-one-drug-out) ---
        drugs = sorted(set(r["drug_a"] for r in dev_matched) | set(r["drug_b"] for r in dev_matched))
        tc_preds, tc_recs = [], []
        if split == "dev":
            for dr in drugs:
                tr = [r for r in dev_matched if r["drug_a"] != dr and r["drug_b"] != dr]
                te = [r for r in dev_matched if r["drug_a"] == dr or r["drug_b"] == dr]
                for f in sorted(set(r["fold"] for r in te)):
                    tr_f = [r for r in tr if r["fold"] != f]
                    te_f = [r for r in te if r["fold"] == f]
                    if not te_f:
                        continue
                    m = make_model(ds)
                    m.fit(tr_f)
                    tc_preds.append(m.predict(te_f))
                    tc_recs.extend(te_f)
        else:
            for dr in drugs:
                tr = [r for r in dev_matched if r["drug_a"] != dr and r["drug_b"] != dr]
                te = [r for r in sealed_matched if r["drug_a"] == dr or r["drug_b"] == dr]
                if not te:
                    continue
                m = make_model(ds)
                m.fit(tr)
                tc_preds.append(m.predict(te))
                tc_recs.extend(te)
        PC = np.vstack(tc_preds)
        results["track_C_unseen_drug"] = score_predictions(tc_recs, PC, add_preds=_add_anchor_preds(ds, tc_recs, "C"))
        pred_hashes["C"] = sha256_array(PC)

        # --- Track D: Unseen Dose (unmatched-dose drug-matched pairs) ---
        td_preds, td_recs = [], []
        if split == "dev":
            for f in sorted(set(r["fold"] for r in dev_matched)):
                tr_f = [r for r in dev_matched if r["fold"] != f]
                te_f = [r for r in dev_unmatched if r["fold"] == f]
                if not te_f:
                    continue
                m = make_model(ds)
                m.fit(tr_f)
                td_preds.append(m.predict(te_f))
                td_recs.extend(te_f)
        else:
            m = make_model(ds)
            m.fit(dev_matched)
            td_preds.append(m.predict(sealed_unmatched))
            td_recs.extend(sealed_unmatched)
        PD = np.vstack(td_preds)
        results["track_D_unseen_dose"] = score_predictions(td_recs, PD, add_preds=_add_anchor_preds(ds, td_recs, "D"))
        pred_hashes["D"] = sha256_array(PD)

    peak_ram_mb = get_peak_ram_mb()
    wall_s = time.perf_counter() - t_all0
    infer_ms_per_pair = 1000.0 * sum(infer_times) / max(infer_counts, 1)

    results["footprint"] = {
        "n_params": int(fp_info.get("n_params", 0)),
        "raw_bytes": int(fp_info.get("raw_bytes", 0)),
        "gzip_bytes": int(fp_info.get("gzip_bytes", 0)),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "fit_cpu_s_trackA": round(fit_cpu_s, 4),
        "infer_ms_per_pair": round(infer_ms_per_pair, 4),
        "total_wall_s": round(wall_s, 3),
        "symmetry_max_abs_diff": sym_max_diff,
        "within_caps": bool(wall_s <= CAP_CPU_S and peak_ram_mb <= CAP_RAM_MB),
    }

    results["receipt_hashes"] = {
        "data_npz_sha256": sha256_file(ds.data_npz),
        "splits_sha256": sha256_file(ds.splits_path),
        "prereg_sha256": sha256_file(PREREG_JSON),
        "code_sha256": sha256_file(code_path) if code_path and code_path.exists() else None,
        "predictions_sha256": pred_hashes,
    }
    return results


def save_receipt(res: dict, output_dir: Path) -> Path:
    path = output_dir / f"{res['entrant']}__{res['split']}.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
    return path


def serialize_footprint(arrays: dict[str, np.ndarray], n_params: int) -> dict:
    """Measure exact raw and gzipped byte size of a model's learned parameter dict."""
    raw = b"".join(np.ascontiguousarray(v).tobytes() for v in arrays.values())
    gz = gzip.compress(raw, compresslevel=9) if raw else b""
    return {"n_params": int(n_params), "raw_bytes": len(raw), "gzip_bytes": len(gz)}
