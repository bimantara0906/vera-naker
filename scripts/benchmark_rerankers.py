"""Benchmark 3 ONNX INT8 reranker configs on 2 CPU threads (RK-03 / OQ-02)."""

import ctypes
import ctypes.wintypes
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import faiss
import numpy as np

from vera_naker.eval_schema import CalibrationQuery, GoldenQAItem
from vera_naker.onnx_models import OnnxBgeM3Embedder, OnnxBgeReranker
from vera_naker.retriever import (
    DEFAULT_BM25_PATH,
    DEFAULT_CORPUS_PATH,
    DEFAULT_FAISS_PATH,
    HybridNormRetriever,
)
from vera_naker.schema import ClauseNode

CALIBRATION_PATH = Path("data/eval/calibration_queries.json")
GOLDEN_QA_PATH = Path("data/eval/golden_qa.json")
OUTPUT_PATH = Path("data/eval/reranker_benchmark.json")
THRESHOLD_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]

CONFIGS = [
    {
        "name": "bge-v2-m3-256-top6",
        "repo_id": "onnx-community/bge-reranker-v2-m3-ONNX",
        "onnx_filename": "onnx/model_int8.onnx",
        "rerank_max_length": 256,
        "rrf_top_k": 6,
        "check_batch_sizes": [1],
    },
    {
        "name": "mmarco-mMiniLMv2-512-top8",
        "repo_id": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "onnx_filename": "onnx/model_quint8_avx2.onnx",
        "rerank_max_length": 512,
        "rrf_top_k": 8,
        "check_batch_sizes": [1, 4],
    },
    {
        "name": "gte-multilingual-512-top8",
        "repo_id": "onnx-community/gte-multilingual-reranker-base",
        "onnx_filename": "onnx/model_int8.onnx",
        "rerank_max_length": 512,
        "rrf_top_k": 8,
        "check_batch_sizes": [1],
    },
]


def _get_process_rss_mb() -> float:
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
            return counters.WorkingSetSize / (1024 * 1024)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024.0


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _f1_for_threshold(rows: list[dict], threshold: float) -> dict:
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
    return {
        "threshold": threshold,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_refusal_rate": round(fn / (tp + fn), 4) if (tp + fn) else 0.0,
        "false_accept_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
    }


def main() -> int:
    nodes = [
        ClauseNode.model_validate(item)
        for item in json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    ]
    cal_items = [
        CalibrationQuery.model_validate(item)
        for item in json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    ]
    golden_items = [
        GoldenQAItem.model_validate(item)
        for item in json.loads(GOLDEN_QA_PATH.read_text(encoding="utf-8"))
    ]
    faiss_index = faiss.read_index(str(DEFAULT_FAISS_PATH))
    with Path(DEFAULT_BM25_PATH).open("rb") as fh:
        bm25_payload = pickle.load(fh)

    print("Loading shared OnnxBgeM3Embedder (num_threads=2)...")
    embedder = OnnxBgeM3Embedder.from_hub(num_threads=2)
    print(f"Base RSS (embedder + indexes): {_get_process_rss_mb():.1f} MB")

    results: list[dict] = []
    for cfg in CONFIGS:
        print(f"\n=== Benchmarking: {cfg['name']} ===")
        t_load = time.perf_counter()
        reranker = OnnxBgeReranker.from_hub(
            repo_id=cfg["repo_id"],
            onnx_filename=cfg["onnx_filename"],
            num_threads=2,
        )
        load_s = time.perf_counter() - t_load

        retriever = HybridNormRetriever(
            nodes=nodes,
            bm25=bm25_payload["bm25"],
            bm25_clause_ids=bm25_payload["clause_ids"],
            faiss_index=faiss_index,
            embedder=embedder,
            reranker=reranker,
            threshold=0.25,
            rerank_batch_size=1,
            rerank_max_length=cfg["rerank_max_length"],
        )

        # Warm-up
        retriever.retrieve(
            cal_items[0].query,
            threshold=0.0,
            rrf_top_k=cfg["rrf_top_k"],
        )
        rss_mb = _get_process_rss_mb()

        # Quick batch_size check if multiple candidates specified.
        best_bs = cfg["check_batch_sizes"][0]
        if len(cfg["check_batch_sizes"]) > 1:
            probe = [cal_items[0].query, cal_items[4].query, cal_items[9].query]
            bs_times: dict[int, float] = {}
            for bs in cfg["check_batch_sizes"]:
                retriever.rerank_batch_size = bs
                ms = [
                    retriever.retrieve(q, threshold=0.0, rrf_top_k=cfg["rrf_top_k"]).timings.rerank_ms
                    for q in probe
                ]
                bs_times[bs] = float(np.mean(ms))
                print(f"  batch_size={bs}: avg rerank_ms={bs_times[bs]:.1f} ms")
            best_bs = min(bs_times, key=lambda k: bs_times[k])
            retriever.rerank_batch_size = best_bs
        print(f"Loaded in {load_s:.2f}s | RSS={rss_mb:.1f} MB | batch_size={best_bs}")

        # 24 calibration queries
        cal_rows = []
        cal_total_ms = []
        cal_rerank_ms = []
        for item in cal_items:
            res = retriever.retrieve(
                item.query,
                threshold=0.0,
                rrf_top_k=cfg["rrf_top_k"],
            )
            cal_total_ms.append(res.timings.total_ms)
            cal_rerank_ms.append(res.timings.rerank_ms)
            cal_rows.append(
                {
                    "id": item.id,
                    "expected_scope": item.expected_scope,
                    "max_sigmoid": res.max_reranker_sigmoid,
                }
            )

        grid = [_f1_for_threshold(cal_rows, t) for t in THRESHOLD_GRID]
        best_grid = max(
            grid,
            key=lambda g: (g["f1"], -g["false_refusal_rate"], -abs(g["threshold"] - 0.25)),
        )
        best_t = best_grid["threshold"]

        # 36 Golden QA items
        golden_ms = []
        accepted = 0
        hits = 0
        total_req = 0
        all_present = 0
        for gitem in golden_items:
            res = retriever.retrieve(
                gitem.question,
                threshold=best_t,
                rrf_top_k=cfg["rrf_top_k"],
            )
            golden_ms.append(res.timings.total_ms)
            if not res.out_of_scope:
                accepted += 1
            req = set(gitem.required_active_clause_ids)
            sel = {n.clause_id for n in res.selected_clauses}
            total_req += len(req)
            hits += len(req & sel)
            if req <= sel:
                all_present += 1

        entry = {
            "name": cfg["name"],
            "repo_id": cfg["repo_id"],
            "onnx_filename": cfg["onnx_filename"],
            "rerank_max_length": cfg["rerank_max_length"],
            "rrf_top_k": cfg["rrf_top_k"],
            "batch_size": best_bs,
            "load_s": round(load_s, 2),
            "rss_mb": round(rss_mb, 1),
            "cal_total_p50_ms": round(_pct(cal_total_ms, 50), 1),
            "cal_total_p95_ms": round(_pct(cal_total_ms, 95), 1),
            "cal_total_max_ms": round(max(cal_total_ms), 1),
            "cal_rerank_p50_ms": round(_pct(cal_rerank_ms, 50), 1),
            "cal_rerank_p95_ms": round(_pct(cal_rerank_ms, 95), 1),
            "best_threshold": best_t,
            "oq02_f1": best_grid["f1"],
            "oq02_precision": best_grid["precision"],
            "oq02_recall": best_grid["recall"],
            "oq02_false_refusal": best_grid["false_refusal_rate"],
            "oq02_false_accept": best_grid["false_accept_rate"],
            "golden_p50_ms": round(_pct(golden_ms, 50), 1),
            "golden_p95_ms": round(_pct(golden_ms, 95), 1),
            "golden_false_refusals": len(golden_items) - accepted,
            "golden_recall": round(hits / total_req, 4),
            "golden_all_required": f"{all_present}/{len(golden_items)}",
        }
        results.append(entry)
        print(
            f"  Cal p50/p95={entry['cal_total_p50_ms']}/{entry['cal_total_p95_ms']} ms | "
            f"OQ-02 F1={entry['oq02_f1']:.4f} @ t={best_t:.2f} | "
            f"Golden p95={entry['golden_p95_ms']} ms | "
            f"Recall={entry['golden_recall']*100:.1f}% ({entry['golden_all_required']}) | "
            f"Refusals={entry['golden_false_refusals']}/36"
        )

        # Free reranker before loading next model.
        del retriever, reranker
        gc.collect()

    print("\n=== Side-by-Side Comparison (2 CPU threads) ===")
    print(
        f"{'Config':<28} {'CalP95':>7} {'GldP95':>7} {'RSS':>7} {'F1':>6} {'t':>5} "
        f"{'Rec':>6} {'AllReq':>7} {'Ref':>4} {'Pass':>5}"
    )
    for r in results:
        passed = (
            r["cal_total_p95_ms"] <= 2500.0
            and r["golden_p95_ms"] <= 2500.0
            and r["oq02_f1"] >= 0.90
            and r["golden_false_refusals"] <= 2
            and r["golden_recall"] >= 0.88
        )
        print(
            f"{r['name']:<28} {r['cal_total_p95_ms']:>7.0f} {r['golden_p95_ms']:>7.0f} "
            f"{r['rss_mb']:>6.0f}M {r['oq02_f1']:>6.3f} {r['best_threshold']:>5.2f} "
            f"{r['golden_recall']*100:>5.1f}% {r['golden_all_required']:>7} "
            f"{r['golden_false_refusals']:>4} {'YES' if passed else 'NO':>5}"
        )

    OUTPUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark results to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
