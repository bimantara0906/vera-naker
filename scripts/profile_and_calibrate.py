"""2-thread CPU latency profiling (RK-03) and threshold calibration (OQ-02)."""

import ctypes
import ctypes.wintypes
import json
import sys
import time
from pathlib import Path

import numpy as np

from vera_naker.eval_schema import CalibrationQuery, GoldenQAItem
from vera_naker.retriever import HybridNormRetriever

CALIBRATION_PATH = Path("data/eval/calibration_queries.json")
GOLDEN_QA_PATH = Path("data/eval/golden_qa.json")
REPORT_PATH = Path("data/eval/calibration_report.json")
THRESHOLD_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
BATCH_CANDIDATES = [1, 2, 4, 8]
TARGET_RETRIEVAL_MS = 2500.0


def _get_process_rss_mb() -> float:
    """Return current process RSS in MB using stdlib (Windows ctypes / POSIX resource)."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.c_void_p,
            ctypes.wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024.0


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _metrics_for_threshold(
    rows: list[dict],
    threshold: float,
) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        pred_in = row["max_sigmoid"] >= threshold
        actual_in = row["expected_scope"] == "in_scope"
        if pred_in and actual_in:
            tp += 1
        elif pred_in and not actual_in:
            fp += 1
        elif not pred_in and actual_in:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    false_refusal_rate = fn / (tp + fn) if (tp + fn) else 0.0
    false_accept_rate = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "false_accept_rate": round(false_accept_rate, 4),
    }


def main() -> int:
    cal_items = [
        CalibrationQuery.model_validate(item)
        for item in json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    ]
    golden_items = [
        GoldenQAItem.model_validate(item)
        for item in json.loads(GOLDEN_QA_PATH.read_text(encoding="utf-8"))
    ]

    print("Loading HybridNormRetriever (num_threads=2, ONNX INT8)...")
    t_load = time.perf_counter()
    retriever = HybridNormRetriever.from_artifacts(num_threads=2)
    load_s = time.perf_counter() - t_load
    rss_loaded_mb = _get_process_rss_mb()
    print(f"Loaded in {load_s:.2f}s | Peak RSS: {rss_loaded_mb:.1f} MB")

    # Warm-up pass
    retriever.retrieve(cal_items[0].query, threshold=0.0)

    # 1. Reranker micro-batch size benchmark on 3 representative queries.
    probe_queries = [cal_items[0].query, cal_items[4].query, cal_items[9].query]
    batch_timings: dict[int, float] = {}
    print("\n=== Reranker Micro-Batch Check (2 CPU threads, 3 queries) ===")
    for bs in BATCH_CANDIDATES:
        retriever.rerank_batch_size = bs
        times_ms = []
        for q in probe_queries:
            res = retriever.retrieve(q, threshold=0.0)
            times_ms.append(res.timings.rerank_ms)
        avg_ms = float(np.mean(times_ms))
        batch_timings[bs] = round(avg_ms, 1)
        print(f"  batch_size={bs}: avg rerank_ms = {avg_ms:.1f} ms")

    best_batch_size = min(batch_timings, key=lambda bs: batch_timings[bs])
    retriever.rerank_batch_size = best_batch_size
    print(f"Selected rerank_batch_size={best_batch_size}")

    # 2. Full 24-query calibration + 2-thread latency profiling.
    print("\n=== Calibration Queries (24 items, 2 CPU threads) ===")
    cal_rows: list[dict] = []
    stage_times: dict[str, list[float]] = {
        "bm25_ms": [],
        "embed_ms": [],
        "faiss_ms": [],
        "rerank_ms": [],
        "expand_ms": [],
        "total_ms": [],
    }
    print(f"{'ID':<8} {'Scope':<13} {'MaxSig':>7} {'Top1':<24} {'Hit':<5} {'TotalMs':>8}")
    for item in cal_items:
        # Run with threshold=0.0 so we always observe expand_ms and selected clauses.
        res = retriever.retrieve(item.query, threshold=0.0)
        for key, bucket in stage_times.items():
            bucket.append(getattr(res.timings, key))

        top1 = res.reranked_candidates[0].clause_id if res.reranked_candidates else "-"
        selected_ids = {n.clause_id for n in res.selected_clauses}
        expected_hit = (
            any(cid in selected_ids for cid in item.expected_clause_ids)
            if item.expected_scope == "in_scope"
            else None
        )
        cal_rows.append(
            {
                "id": item.id,
                "expected_scope": item.expected_scope,
                "topic": item.topic,
                "max_sigmoid": round(res.max_reranker_sigmoid, 4),
                "top1_clause_id": top1,
                "expected_hit": expected_hit,
                "total_ms": round(res.timings.total_ms, 1),
                "rerank_ms": round(res.timings.rerank_ms, 1),
                "embed_ms": round(res.timings.embed_ms, 1),
            }
        )
        hit_str = "-" if expected_hit is None else ("yes" if expected_hit else "no")
        print(
            f"{item.id:<8} {item.expected_scope:<13} {res.max_reranker_sigmoid:>7.4f} "
            f"{top1:<24} {hit_str:<5} {res.timings.total_ms:>8.1f}"
        )

    rss_after_mb = _get_process_rss_mb()
    print("\n=== 2-Thread CPU Latency Summary (24 calibration queries) ===")
    latency_summary: dict[str, dict[str, float]] = {}
    for key, vals in stage_times.items():
        stats = {
            "p50": round(_pct(vals, 50), 1),
            "p95": round(_pct(vals, 95), 1),
            "max": round(max(vals), 1),
        }
        latency_summary[key] = stats
        print(f"  {key:<10}: p50={stats['p50']:>7.1f} ms | p95={stats['p95']:>7.1f} ms | max={stats['max']:>7.1f} ms")
    target_ok = latency_summary["total_ms"]["p95"] <= TARGET_RETRIEVAL_MS
    print(f"  Target <= {TARGET_RETRIEVAL_MS:.0f} ms (p95): {'PASS' if target_ok else 'FAIL'}")
    print(f"  Peak RSS after run: {rss_after_mb:.1f} MB")

    # 3. OQ-02 threshold grid search.
    print("\n=== OQ-02 Threshold Grid ===")
    print(f"{'Thresh':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FalseRef':>9} {'FalseAcc':>9}")
    grid_results = [_metrics_for_threshold(cal_rows, t) for t in THRESHOLD_GRID]
    for g in grid_results:
        print(
            f"{g['threshold']:>7.2f} {g['precision']:>7.4f} {g['recall']:>7.4f} "
            f"{g['f1']:>7.4f} {g['false_refusal_rate']:>9.4f} {g['false_accept_rate']:>9.4f}"
        )
    # Prefer highest F1, then lowest false_refusal_rate, then closest to default 0.40.
    best_grid = max(
        grid_results,
        key=lambda g: (g["f1"], -g["false_refusal_rate"], -abs(g["threshold"] - 0.40)),
    )
    best_threshold = best_grid["threshold"]
    print(f"Best threshold (OQ-02): {best_threshold:.2f} (F1={best_grid['f1']:.4f})")

    # 4. Golden QA (36 items) retrieval recall sanity check + comparison vs dense-only.
    print(f"\n=== Golden QA Retrieval Check (36 items, threshold={best_threshold:.2f}) ===")
    golden_latencies: list[float] = []
    accepted = 0
    hybrid_hits = 0
    dense_hits = 0
    total_required = 0
    hybrid_all_present = 0
    dense_all_present = 0
    refused_ids: list[str] = []

    for gitem in golden_items:
        res = retriever.retrieve(gitem.question, threshold=best_threshold)
        golden_latencies.append(res.timings.total_ms)
        if not res.out_of_scope:
            accepted += 1
        else:
            refused_ids.append(f"{gitem.id}({res.max_reranker_sigmoid:.3f})")

        req = set(gitem.required_active_clause_ids)
        sel_ids = {n.clause_id for n in res.selected_clauses}
        dense_ids = {n.clause_id for n in retriever.dense_only_retrieve(gitem.question, top_k=5)}

        total_required += len(req)
        hybrid_hits += len(req & sel_ids)
        dense_hits += len(req & dense_ids)
        if req <= sel_ids:
            hybrid_all_present += 1
        if req <= dense_ids:
            dense_all_present += 1

    false_refusal_count = len(golden_items) - accepted
    golden_summary = {
        "threshold": best_threshold,
        "total_items": len(golden_items),
        "accepted_count": accepted,
        "false_refusal_count": false_refusal_count,
        "false_refusal_rate": round(false_refusal_count / len(golden_items), 4),
        "refused_ids": refused_ids,
        "hybrid_required_clause_recall": round(hybrid_hits / total_required, 4),
        "dense_top5_required_clause_recall": round(dense_hits / total_required, 4),
        "hybrid_all_required_rate": round(hybrid_all_present / len(golden_items), 4),
        "dense_top5_all_required_rate": round(dense_all_present / len(golden_items), 4),
        "latency_p50_ms": round(_pct(golden_latencies, 50), 1),
        "latency_p95_ms": round(_pct(golden_latencies, 95), 1),
        "latency_max_ms": round(max(golden_latencies), 1),
    }
    print(f"  Accepted: {accepted}/{len(golden_items)} (false refusals: {false_refusal_count}, {golden_summary['false_refusal_rate']*100:.1f}%)")
    if refused_ids:
        print(f"  Refused: {', '.join(refused_ids)}")
    print(f"  Required active clause recall: Hybrid+Norm={golden_summary['hybrid_required_clause_recall']*100:.1f}% vs Dense-Top5={golden_summary['dense_top5_required_clause_recall']*100:.1f}%")
    print(f"  All-required present per question: Hybrid+Norm={hybrid_all_present}/36 vs Dense-Top5={dense_all_present}/36")
    print(f"  Golden latency: p50={golden_summary['latency_p50_ms']:.1f} ms | p95={golden_summary['latency_p95_ms']:.1f} ms | max={golden_summary['latency_max_ms']:.1f} ms")

    report = {
        "num_threads": 2,
        "load_seconds": round(load_s, 2),
        "rss_loaded_mb": round(rss_loaded_mb, 1),
        "rss_after_mb": round(rss_after_mb, 1),
        "reranker_batch_timings_ms": batch_timings,
        "selected_rerank_batch_size": best_batch_size,
        "calibration_latency_ms": latency_summary,
        "target_p95_ms": TARGET_RETRIEVAL_MS,
        "target_p95_passed": target_ok,
        "threshold_grid": grid_results,
        "best_threshold": best_threshold,
        "golden_qa_summary": golden_summary,
        "calibration_rows": cal_rows,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
