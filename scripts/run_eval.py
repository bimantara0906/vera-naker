"""Evaluate Baseline (Naive Vector RAG) vs VeRA-Naker on Golden QA (PRD v4.1 Tahap 4)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, TypeVar

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vera_naker.engine import (
    GENERATOR_MODEL,
    ClaimGenerator,
    GeminiClaimGenerator,
    VeRAEngine,
    verify_claims,
)
from vera_naker.eval_schema import GoldenQAItem
from vera_naker.retriever import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    EMBEDDING_MODEL,
    GeminiQueryEmbedder,
    LeanHybridRetriever,
    QueryEmbedder,
    l2_normalize,
)
from vera_naker.sanitizer import sanitize_query
from vera_naker.schema import ClaimResult, ClauseNode

DEFAULT_DATASET_PATH = Path("data/eval/golden_qa.json")
DEFAULT_CHECKPOINT_PATH = Path("data/eval/eval_checkpoint.json")
DEFAULT_OUTPUT_PATH = Path("data/eval/eval_report.json")
JUDGE_TIMEOUT_MS = 15000
CATEGORIES: tuple[str, ...] = ("single_clause", "cross_reference", "amendment_trap")

T = TypeVar("T")

JUDGE_SYSTEM_PROMPT = """Anda adalah penilai (judge) evaluasi RAG hukum ketenagakerjaan Indonesia.
Tugas Anda menilai apakah JAWABAN SISTEM secara eksplisit menyatakan atau menyampaikan makna setiap poin pada daftar KEY FACTS dengan tepat dan tanpa bertentangan.

Aturan wajib:
1. Nilai setiap fact_index dari 1 sampai N tepat satu kali.
2. Tetapkan supported=true jika fakta inti tersebut jelas tercantum dalam JAWABAN SISTEM (parafrase yang setara tetap diterima), tanpa syarat atau angka yang keliru/bertentangan.
3. Tetapkan supported=false jika fakta tersebut tidak disebut, hanya tersirat samar, terpotong, atau bertentangan dengan isi JAWABAN SISTEM.
4. Gunakan JAWABAN REFERENSI hanya sebagai konteks pemahaman, bukan sebagai pengganti JAWABAN SISTEM.
5. Berikan reason singkat dalam bahasa Indonesia (maksimal 1 kalimat)."""


class KeyFactDecision(BaseModel):
    """Per-fact judgment returned by the structured LLM judge."""

    fact_index: int = Field(ge=1)
    supported: bool
    reason: str = ""


class KeyFactJudgeOutput(BaseModel):
    """Structured JSON output for Key-Fact Coverage evaluation."""

    decisions: list[KeyFactDecision]


class KeyFactJudge(Protocol):
    """Protocol implemented by GeminiKeyFactJudge and offline test fakes."""

    def evaluate(self, item: GoldenQAItem, combined_answer: str) -> list[KeyFactDecision]: ...


class GeminiKeyFactJudge:
    """Evaluates Key-Fact Coverage using gemini-3.5-flash-lite at temperature=0.0."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = GENERATOR_MODEL,
        timeout_ms: int = JUDGE_TIMEOUT_MS,
    ) -> None:
        self.client = client
        self.model = model
        self.timeout_ms = timeout_ms

    def evaluate(self, item: GoldenQAItem, combined_answer: str) -> list[KeyFactDecision]:
        facts_block = "\n".join(
            f"{idx}. {fact}" for idx, fact in enumerate(item.key_facts, start=1)
        )
        user_prompt = (
            f"=== PERTANYAAN ===\n{item.question}\n\n"
            f"=== JAWABAN REFERENSI (konteks) ===\n{item.reference_answer}\n\n"
            f"=== KEY FACTS (1..{len(item.key_facts)}) ===\n{facts_block}\n\n"
            f"=== JAWABAN SISTEM ===\n{combined_answer}"
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=KeyFactJudgeOutput,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            ),
        )
        if isinstance(response.parsed, KeyFactJudgeOutput):
            output = response.parsed
        elif response.text:
            output = KeyFactJudgeOutput.model_validate_json(response.text)
        else:
            raise ValueError("Judge returned empty response text.")

        expected = set(range(1, len(item.key_facts) + 1))
        by_idx = {d.fact_index: d for d in output.decisions}
        if set(by_idx.keys()) != expected:
            raise ValueError(
                f"Judge decisions mismatch for {item.id}: expected indices {sorted(expected)}, "
                f"got {sorted(by_idx.keys())}"
            )
        return [by_idx[i] for i in range(1, len(item.key_facts) + 1)]


class _CapturingEmbedder:
    """Wraps a QueryEmbedder to share the L2-normalized query vector between VeRA and Baseline."""

    def __init__(self, inner: QueryEmbedder) -> None:
        self.inner = inner
        self.last_text: str | None = None
        self.last_vector: np.ndarray | None = None
        self.last_embed_sec: float = 0.0

    def embed_query(self, text: str) -> np.ndarray:
        t0 = time.perf_counter()
        vec = self.inner.embed_query(text)
        self.last_embed_sec = time.perf_counter() - t0
        self.last_text = text
        self.last_vector = np.asarray(vec, dtype=np.float32)
        return self.last_vector


def _parse_retry_delay_sec(message: str) -> float:
    match = re.search(r"(?:retry in |retryDelay['\"]?:\s*['\"]?)(\d+(?:\.\d+)?)s", message)
    if match:
        return max(float(match.group(1)) + 2.0, 20.0)
    return 35.0


def _call_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 5,
    label: str = "API call",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Retry transient Gemini 429/5xx, timeout, and empty/malformed JSON errors."""
    for attempt in range(max_retries):
        try:
            return fn()
        except APIError as exc:
            status = getattr(exc, "code", None)
            if status not in (429, 500, 502, 503, 504) or attempt == max_retries - 1:
                raise
            wait_sec = (
                _parse_retry_delay_sec(str(exc))
                if status == 429
                else 2.0 ** (attempt + 1) * 5.0
            )
            print(
                f"  [retry] {label} APIError {status}; waiting {wait_sec:.0f}s "
                f"({attempt + 1}/{max_retries})",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(wait_sec)
        except (TimeoutError, ValueError) as exc:
            if attempt == max_retries - 1:
                raise
            wait_sec = 10.0 * (attempt + 1)
            print(
                f"  [retry] {label} {type(exc).__name__}: {exc}; waiting {wait_sec:.0f}s "
                f"({attempt + 1}/{max_retries})",
                file=sys.stderr,
                flush=True,
            )
            sleep_fn(wait_sec)
    raise RuntimeError(f"Unreachable retry exit for {label}.")


def compute_active_clause_recall(
    context_ids: list[str],
    required_active_ids: list[str],
) -> float:
    """Fraction of required_active_clause_ids present in retrieved context_ids."""
    if not required_active_ids:
        return 0.0
    if not context_ids:
        return 0.0
    hits = len(set(context_ids) & set(required_active_ids))
    return round(hits / len(required_active_ids), 6)


def _baseline_top_k_from_vector(
    retriever: LeanHybridRetriever,
    query_vec: np.ndarray,
    *,
    top_k: int = 5,
) -> list[ClauseNode]:
    q_norm = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
    scores = retriever.embeddings @ q_norm
    ranked_idx = np.argsort(-scores)[:top_k]
    return [retriever.corpus_index[retriever.clause_ids[int(i)]] for i in ranked_idx]


def _serialize_claims(claims: list[ClaimResult]) -> list[dict[str, Any]]:
    return [claim.model_dump() for claim in claims]


def _judge_system_output(
    item: GoldenQAItem,
    status: str,
    claims: list[ClaimResult],
    judge: KeyFactJudge,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[float, list[dict[str, Any]]]:
    if status == "OUT_OF_SCOPE":
        return 0.0, []
    combined_answer = "\n".join(claim.claim_text for claim in claims)
    decisions = _call_with_retry(
        lambda: judge.evaluate(item, combined_answer),
        label=f"judge:{item.id}",
        sleep_fn=sleep_fn,
    )
    score = sum(1 for d in decisions if d.supported) / len(item.key_facts)
    return round(score, 6), [d.model_dump() for d in decisions]


def evaluate_item(
    item: GoldenQAItem,
    *,
    engine: VeRAEngine,
    retriever: LeanHybridRetriever,
    capturing_embedder: _CapturingEmbedder,
    generator: ClaimGenerator,
    judge: KeyFactJudge,
    rpm_delay_sec: float = 7.0,
    max_degraded_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Evaluate both VeRA-Naker and Baseline Naive Vector RAG on one GoldenQAItem."""
    # --- 1. VeRA-Naker (genuine uncached end-to-end latency) ---
    vera_resp = None
    for attempt in range(max_degraded_retries):
        resp = engine.ask(item.question, use_cache=False)
        if resp.status != "DEGRADED_RETRIEVAL_ONLY" and not resp.used_bm25_fallback:
            vera_resp = resp
            break
        if attempt == max_degraded_retries - 1:
            raise RuntimeError(
                f"VeRA-Naker stayed degraded/fallback for {item.id} after "
                f"{max_degraded_retries} attempts (status={resp.status}, "
                f"bm25_fallback={resp.used_bm25_fallback})."
            )
        wait_sec = 20.0 + 15.0 * attempt
        print(
            f"  [retry] vera:{item.id} degraded={resp.status} bm25={resp.used_bm25_fallback}; "
            f"waiting {wait_sec:.0f}s ({attempt + 1}/{max_degraded_retries})",
            file=sys.stderr,
            flush=True,
        )
        sleep_fn(wait_sec)
    assert vera_resp is not None

    vera_ctx_ids = [node.clause_id for node in vera_resp.context_clauses]
    vera_recall = compute_active_clause_recall(vera_ctx_ids, item.required_active_clause_ids)
    vera_latency_sec = round(vera_resp.latency_ms / 1000.0, 4)

    if rpm_delay_sec > 0:
        sleep_fn(rpm_delay_sec)

    # --- 2. Judge VeRA-Naker ---
    vera_kfc, vera_decisions = _judge_system_output(
        item,
        vera_resp.status,
        vera_resp.claims,
        judge,
        sleep_fn=sleep_fn,
    )

    if rpm_delay_sec > 0:
        sleep_fn(rpm_delay_sec)

    # --- 3. Baseline Naive Vector RAG (Top-5 cosine only, identical R-03 prompt/model) ---
    sanitized = sanitize_query(item.question)
    base_status: str | None = None
    base_claims: list[ClaimResult] = []
    base_clauses: list[ClauseNode] = []
    base_latency_sec = 0.0

    for attempt in range(max_degraded_retries):
        t0 = time.perf_counter()
        if (
            capturing_embedder.last_vector is not None
            and capturing_embedder.last_text == sanitized.sanitized_query
        ):
            base_clauses = _baseline_top_k_from_vector(
                retriever,
                capturing_embedder.last_vector,
                top_k=5,
            )
            embed_overhead = capturing_embedder.last_embed_sec
        else:
            base_clauses = retriever.vector_only_retrieve(sanitized.sanitized_query, top_k=5)
            embed_overhead = 0.0

        llm_out = _call_with_retry(
            lambda clauses=base_clauses: generator.generate(sanitized.sanitized_query, clauses),
            label=f"baseline:{item.id}",
            sleep_fn=sleep_fn,
        )
        gen_verify_sec = time.perf_counter() - t0

        if not llm_out.in_scope:
            base_status = "OUT_OF_SCOPE"
            base_claims = []
            base_latency_sec = round(embed_overhead + gen_verify_sec, 4)
            break
        if llm_out.claims:
            base_claims = verify_claims(llm_out.claims, base_clauses)
            base_status = "OK"
            base_latency_sec = round(embed_overhead + gen_verify_sec, 4)
            break

        if attempt == max_degraded_retries - 1:
            raise RuntimeError(
                f"Baseline returned empty claims for in_scope=True on {item.id} "
                f"after {max_degraded_retries} attempts."
            )
        wait_sec = 20.0 + 15.0 * attempt
        print(
            f"  [retry] baseline:{item.id} empty claims; waiting {wait_sec:.0f}s "
            f"({attempt + 1}/{max_degraded_retries})",
            file=sys.stderr,
            flush=True,
        )
        sleep_fn(wait_sec)
    assert base_status is not None

    base_ctx_ids = [node.clause_id for node in base_clauses]
    base_recall = compute_active_clause_recall(base_ctx_ids, item.required_active_clause_ids)

    if rpm_delay_sec > 0:
        sleep_fn(rpm_delay_sec)

    # --- 4. Judge Baseline ---
    base_kfc, base_decisions = _judge_system_output(
        item,
        base_status,
        base_claims,
        judge,
        sleep_fn=sleep_fn,
    )

    return {
        "id": item.id,
        "category": item.category,
        "question": item.question,
        "required_active_clause_ids": item.required_active_clause_ids,
        "outdated_trap_clause_ids": item.outdated_trap_clause_ids,
        "key_facts": item.key_facts,
        "vera_naker": {
            "status": vera_resp.status,
            "context_ids": vera_ctx_ids,
            "norm_expanded": vera_resp.norm_expanded,
            "used_bm25_fallback": vera_resp.used_bm25_fallback,
            "claims": _serialize_claims(vera_resp.claims),
            "active_clause_recall": vera_recall,
            "has_outdated_citation": any(
                c.label == "OUTDATED_CITATION" for c in vera_resp.claims
            ),
            "has_unverified_citation": any(
                c.label == "UNVERIFIED_CITATION" for c in vera_resp.claims
            ),
            "key_fact_coverage": vera_kfc,
            "key_fact_decisions": vera_decisions,
            "latency_sec": vera_latency_sec,
        },
        "baseline": {
            "status": base_status,
            "context_ids": base_ctx_ids,
            "claims": _serialize_claims(base_claims),
            "active_clause_recall": base_recall,
            "has_outdated_citation": any(
                c.label == "OUTDATED_CITATION" for c in base_claims
            ),
            "has_unverified_citation": any(
                c.label == "UNVERIFIED_CITATION" for c in base_claims
            ),
            "key_fact_coverage": base_kfc,
            "key_fact_decisions": base_decisions,
            "latency_sec": base_latency_sec,
        },
    }


def aggregate_system_metrics(
    records: list[dict[str, Any]],
    system_key: str,
    corpus_index: dict[str, ClauseNode],
) -> dict[str, Any]:
    """Compute exact PRD v4.1 §2 metrics for one system over a list of item records."""
    total = len(records)
    if total == 0:
        return {
            "total_questions": 0,
            "ok_count": 0,
            "out_of_scope_count": 0,
            "degraded_count": 0,
            "active_clause_recall": 0.0,
            "outdated_ok_count": 0,
            "outdated_citation_rate": 0.0,
            "unlabeled_outdated_guardrail_rate": 0.0,
            "unverified_ok_count": 0,
            "unverified_citation_rate": 0.0,
            "key_fact_coverage": 0.0,
            "false_refusal_rate": 0.0,
            "latency_p50_sec": 0.0,
            "latency_p95_sec": 0.0,
            "latency_mean_sec": 0.0,
        }

    sys_entries = [rec[system_key] for rec in records]
    ok_entries = [e for e in sys_entries if e["status"] == "OK"]
    ok_count = len(ok_entries)
    out_of_scope_count = sum(1 for e in sys_entries if e["status"] == "OUT_OF_SCOPE")
    degraded_count = sum(1 for e in sys_entries if e["status"] == "DEGRADED_RETRIEVAL_ONLY")

    recalls = [float(e["active_clause_recall"]) for e in sys_entries]
    kfc_scores = [
        0.0 if e["status"] == "OUT_OF_SCOPE" else float(e["key_fact_coverage"])
        for e in sys_entries
    ]
    latencies = np.asarray([float(e["latency_sec"]) for e in sys_entries], dtype=np.float64)

    outdated_ok_count = sum(
        1
        for e in ok_entries
        if any(claim.get("label") == "OUTDATED_CITATION" for claim in e["claims"])
    )
    unverified_ok_count = sum(
        1
        for e in ok_entries
        if any(claim.get("label") == "UNVERIFIED_CITATION" for claim in e["claims"])
    )

    total_ok_claims = 0
    unlabeled_outdated_claims = 0
    for e in ok_entries:
        for claim in e["claims"]:
            total_ok_claims += 1
            cits = claim.get("citations") or []
            if (
                cits
                and all(
                    cid in corpus_index and corpus_index[cid].status != "aktif" for cid in cits
                )
                and claim.get("label") != "OUTDATED_CITATION"
            ):
                unlabeled_outdated_claims += 1

    return {
        "total_questions": total,
        "ok_count": ok_count,
        "out_of_scope_count": out_of_scope_count,
        "degraded_count": degraded_count,
        "active_clause_recall": round(float(np.mean(recalls)), 4),
        "outdated_ok_count": outdated_ok_count,
        "outdated_citation_rate": round(outdated_ok_count / ok_count, 4) if ok_count else 0.0,
        "unlabeled_outdated_guardrail_rate": (
            round(unlabeled_outdated_claims / total_ok_claims, 4) if total_ok_claims else 0.0
        ),
        "unverified_ok_count": unverified_ok_count,
        "unverified_citation_rate": round(unverified_ok_count / ok_count, 4) if ok_count else 0.0,
        "key_fact_coverage": round(float(np.mean(kfc_scores)), 4),
        "false_refusal_rate": round(out_of_scope_count / total, 4),
        "latency_p50_sec": round(float(np.percentile(latencies, 50)), 4),
        "latency_p95_sec": round(float(np.percentile(latencies, 95)), 4),
        "latency_mean_sec": round(float(np.mean(latencies)), 4),
    }


def build_report(
    records: list[dict[str, Any]],
    corpus_index: dict[str, ClauseNode],
    *,
    dataset_path: str,
    rpm_delay_sec: float,
) -> dict[str, Any]:
    """Assemble the complete eval_report.json payload with deltas and PRD §2 target checks."""
    vera_overall = aggregate_system_metrics(records, "vera_naker", corpus_index)
    base_overall = aggregate_system_metrics(records, "baseline", corpus_index)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORIES:
        cat_records = [r for r in records if r["category"] == cat]
        if cat_records:
            by_category[cat] = {
                "vera_naker": aggregate_system_metrics(cat_records, "vera_naker", corpus_index),
                "baseline": aggregate_system_metrics(cat_records, "baseline", corpus_index),
            }

    delta = {
        "active_clause_recall": round(
            vera_overall["active_clause_recall"] - base_overall["active_clause_recall"], 4
        ),
        "outdated_citation_rate": round(
            vera_overall["outdated_citation_rate"] - base_overall["outdated_citation_rate"], 4
        ),
        "key_fact_coverage": round(
            vera_overall["key_fact_coverage"] - base_overall["key_fact_coverage"], 4
        ),
        "false_refusal_rate": round(
            vera_overall["false_refusal_rate"] - base_overall["false_refusal_rate"], 4
        ),
    }

    target_checks = {
        "active_clause_recall_gte_0_85": vera_overall["active_clause_recall"] >= 0.85,
        "active_clause_recall_delta_gte_0_10": delta["active_clause_recall"] >= 0.10,
        "ocr_lte_0_056": vera_overall["outdated_citation_rate"] <= (2 / 36 + 1e-9),
        "guardrail_unlabeled_outdated_zero": (
            vera_overall["unlabeled_outdated_guardrail_rate"] == 0.0
        ),
        "key_fact_coverage_gte_0_80": vera_overall["key_fact_coverage"] >= 0.80,
        "false_refusal_rate_lte_0_056": vera_overall["false_refusal_rate"] <= (2 / 36 + 1e-9),
        "latency_p50_lte_3_5s": vera_overall["latency_p50_sec"] <= 3.5,
        "latency_p95_lte_6_0s": vera_overall["latency_p95_sec"] <= 6.0,
        "zero_degraded_items": (
            vera_overall["degraded_count"] == 0 and base_overall["degraded_count"] == 0
        ),
    }

    return {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset_path": dataset_path,
            "total_questions": len(records),
            "embedding_model": EMBEDDING_MODEL,
            "generator_model": GENERATOR_MODEL,
            "judge_model": GENERATOR_MODEL,
            "rpm_delay_sec": rpm_delay_sec,
        },
        "summary": {
            "vera_naker": vera_overall,
            "baseline": base_overall,
            "delta": delta,
        },
        "by_category": by_category,
        "target_checks": target_checks,
        "results": records,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("results", {})
    if isinstance(items, dict):
        return items
    return {entry["id"]: entry for entry in items}


def run_evaluation(
    items: list[GoldenQAItem],
    *,
    retriever: LeanHybridRetriever,
    capturing_embedder: _CapturingEmbedder,
    generator: ClaimGenerator,
    judge: KeyFactJudge,
    dataset_path: str,
    checkpoint_path: Path,
    output_path: Path,
    rpm_delay_sec: float = 7.0,
    limit: int | None = None,
    resume: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run or resume the full evaluation pipeline with per-question atomic checkpointing."""
    target_items = items[:limit] if limit is not None else items
    completed = _load_checkpoint(checkpoint_path) if resume else {}

    engine = VeRAEngine(
        retriever=retriever,
        generator=generator,
        session_rpm_limit=None,
        global_rpm_limit=None,
        maintenance_mode=False,
    )

    total = len(target_items)
    for idx, item in enumerate(target_items, start=1):
        if item.id in completed:
            rec = completed[item.id]
            print(f"[{idx}/{total}] {item.id} ({item.category}) | cached in checkpoint", flush=True)
            continue

        rec = evaluate_item(
            item,
            engine=engine,
            retriever=retriever,
            capturing_embedder=capturing_embedder,
            generator=generator,
            judge=judge,
            rpm_delay_sec=rpm_delay_sec,
            sleep_fn=sleep_fn,
        )
        completed[item.id] = rec
        _atomic_write_json(
            checkpoint_path,
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "completed_count": len(completed),
                "results": completed,
            },
        )
        v = rec["vera_naker"]
        b = rec["baseline"]
        print(
            f"[{idx}/{total}] {item.id} ({item.category}) | "
            f"vera recall={v['active_clause_recall']:.2f} ocr={int(v['has_outdated_citation'])} "
            f"kfc={v['key_fact_coverage']:.2f} lat={v['latency_sec']:.2f}s | "
            f"base recall={b['active_clause_recall']:.2f} ocr={int(b['has_outdated_citation'])} "
            f"kfc={b['key_fact_coverage']:.2f}",
            flush=True,
        )
        if idx < total and rpm_delay_sec > 0:
            sleep_fn(rpm_delay_sec)

    ordered_records = [completed[item.id] for item in target_items]
    report = build_report(
        ordered_records,
        retriever.corpus_index,
        dataset_path=dataset_path,
        rpm_delay_sec=rpm_delay_sec,
    )
    if not report["target_checks"]["zero_degraded_items"]:
        raise RuntimeError("Evaluation report contains degraded items; refusing to write output.")

    _atomic_write_json(output_path, report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline Naive Vector RAG vs VeRA-Naker on golden_qa.json."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--rpm-delay-sec", type=float, default=7.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    args = _parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY is not set. Add it to .env before running evaluation.",
            file=sys.stderr,
        )
        return 2

    raw_items = json.loads(args.dataset.read_text(encoding="utf-8"))
    items = [GoldenQAItem.model_validate(entry) for entry in raw_items]

    client = genai.Client(api_key=api_key)
    capturing_embedder = _CapturingEmbedder(GeminiQueryEmbedder(client))
    retriever = LeanHybridRetriever.from_artifacts(
        corpus_path=args.corpus,
        embeddings_path=args.embeddings,
        query_embedder=capturing_embedder,
    )
    generator = GeminiClaimGenerator(client)
    judge = GeminiKeyFactJudge(client)

    report = run_evaluation(
        items,
        retriever=retriever,
        capturing_embedder=capturing_embedder,
        generator=generator,
        judge=judge,
        dataset_path=str(args.dataset),
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        rpm_delay_sec=args.rpm_delay_sec,
        limit=args.limit,
        resume=not args.no_resume,
    )

    vera = report["summary"]["vera_naker"]
    base = report["summary"]["baseline"]
    print("\n=== EVALUATION SUMMARY ===")
    print(
        f"VeRA-Naker | Recall={vera['active_clause_recall']:.4f} | "
        f"OCR={vera['outdated_citation_rate']:.4f} ({vera['outdated_ok_count']}/{vera['ok_count']}) | "
        f"KFC={vera['key_fact_coverage']:.4f} | FRR={vera['false_refusal_rate']:.4f} | "
        f"p50={vera['latency_p50_sec']:.2f}s | p95={vera['latency_p95_sec']:.2f}s"
    )
    print(
        f"Baseline   | Recall={base['active_clause_recall']:.4f} | "
        f"OCR={base['outdated_citation_rate']:.4f} ({base['outdated_ok_count']}/{base['ok_count']}) | "
        f"KFC={base['key_fact_coverage']:.4f} | FRR={base['false_refusal_rate']:.4f} | "
        f"p50={base['latency_p50_sec']:.2f}s | p95={base['latency_p95_sec']:.2f}s"
    )
    print("Target checks:", json.dumps(report["target_checks"], indent=2))
    print(f"Saved report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
