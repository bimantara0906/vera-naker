"""Offline unit tests for scripts/run_eval.py metric aggregation and checkpointing."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

import run_eval

from vera_naker.eval_schema import GoldenQAItem
from vera_naker.retriever import LeanHybridRetriever
from vera_naker.schema import (
    ClauseNode,
    ClauseRelations,
    DraftClaim,
    LLMGenerationOutput,
)


def _node(
    clause_id: str,
    *,
    status: str = "aktif",
    text_body: str = "Aturan ketenagakerjaan tentang PKWT maksimal lima tahun.",
    amended_by: list[str] | None = None,
    amends: list[str] | None = None,
) -> ClauseNode:
    return ClauseNode(
        clause_id=clause_id,
        source_doc="UU No. 13 Tahun 2003",
        pasal_number="56",
        norm_cluster_id="pkwt",
        status=status,
        effective_date=date(2024, 10, 31),
        text_body=text_body,
        relations=ClauseRelations(amends=amends or [], amended_by=amended_by or []),
    )


class _FakeEmbedder:
    def __init__(self, mapping: dict[str, np.ndarray]) -> None:
        self.mapping = mapping

    def embed_query(self, text: str) -> np.ndarray:
        for key, vec in self.mapping.items():
            if key in text:
                return vec
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class _CountingGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, sanitized_query: str, clauses: list[ClauseNode]) -> LLMGenerationOutput:
        self.calls += 1
        active = [c.clause_id for c in clauses if c.status == "aktif"]
        cit = active[0] if active else clauses[0].clause_id
        return LLMGenerationOutput(
            in_scope=True,
            claims=[
                DraftClaim(
                    claim_text="PKWT maksimal 5 tahun termasuk perpanjangannya.",
                    citations=[cit],
                )
            ],
        )


class _CountingJudge:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, item: GoldenQAItem, combined_answer: str) -> list[run_eval.KeyFactDecision]:
        self.calls += 1
        return [
            run_eval.KeyFactDecision(fact_index=i, supported=True, reason="Didukung")
            for i in range(1, len(item.key_facts) + 1)
        ]


def test_compute_active_clause_recall() -> None:
    assert run_eval.compute_active_clause_recall(["A", "B"], ["A", "B"]) == 1.0
    assert run_eval.compute_active_clause_recall(["A", "C"], ["A", "B"]) == 0.5
    assert run_eval.compute_active_clause_recall([], ["A", "B"]) == 0.0
    assert run_eval.compute_active_clause_recall(["A"], []) == 0.0


def test_aggregate_system_metrics_ocr_kfc_frr_and_latency() -> None:
    corpus_index = {
        "ACT-1": _node("ACT-1", status="aktif"),
        "OLD-1": _node("OLD-1", status="diubah"),
    }
    records = [
        {
            "category": "single_clause",
            "vera_naker": {
                "status": "OK",
                "active_clause_recall": 1.0,
                "key_fact_coverage": 1.0,
                "latency_sec": 1.0,
                "claims": [
                    {"claim_text": "c1", "citations": ["ACT-1"], "label": "ACTIVE_CITATION"}
                ],
            },
        },
        {
            "category": "amendment_trap",
            "vera_naker": {
                "status": "OK",
                "active_clause_recall": 0.5,
                "key_fact_coverage": 0.5,
                "latency_sec": 2.0,
                "claims": [
                    {"claim_text": "c2", "citations": ["OLD-1"], "label": "OUTDATED_CITATION"}
                ],
            },
        },
        {
            "category": "cross_reference",
            "vera_naker": {
                "status": "OK",
                "active_clause_recall": 1.0,
                "key_fact_coverage": 0.5,
                "latency_sec": 3.0,
                "claims": [
                    {"claim_text": "c3", "citations": [], "label": "UNVERIFIED_CITATION"}
                ],
            },
        },
        {
            "category": "single_clause",
            "vera_naker": {
                "status": "OUT_OF_SCOPE",
                "active_clause_recall": 0.0,
                "key_fact_coverage": 1.0,  # Must be forced to 0.0 in macro mean
                "latency_sec": 4.0,
                "claims": [],
            },
        },
    ]

    metrics = run_eval.aggregate_system_metrics(records, "vera_naker", corpus_index)
    assert metrics["total_questions"] == 4
    assert metrics["ok_count"] == 3
    assert metrics["out_of_scope_count"] == 1
    assert metrics["degraded_count"] == 0
    assert metrics["outdated_ok_count"] == 1
    assert metrics["outdated_citation_rate"] == round(1 / 3, 4)
    assert metrics["unverified_ok_count"] == 1
    assert metrics["unverified_citation_rate"] == round(1 / 3, 4)
    assert metrics["unlabeled_outdated_guardrail_rate"] == 0.0
    assert metrics["key_fact_coverage"] == 0.5  # (1.0 + 0.5 + 0.5 + 0.0) / 4
    assert metrics["false_refusal_rate"] == 0.25  # 1 / 4
    assert metrics["active_clause_recall"] == 0.625  # (1.0 + 0.5 + 1.0 + 0.0) / 4
    assert metrics["latency_p50_sec"] == 2.5
    assert metrics["latency_p95_sec"] == 3.85


def test_run_evaluation_checkpoint_resume_offline(tmp_path: Path) -> None:
    nodes = [
        _node(
            "UU-13-2003-Ps56",
            status="diubah",
            text_body="Aturan lama kontrak PKWT.",
            amended_by=["MK-168-2023-Ps56"],
        ),
        _node(
            "MK-168-2023-Ps56",
            status="aktif",
            text_body="Aturan aktif PKWT paling lama 5 tahun termasuk perpanjangan.",
            amends=["UU-13-2003-Ps56"],
        ),
        _node(
            "PP-35-2021-Ps26",
            status="aktif",
            text_body="Waktu kerja lembur paling lama 4 jam sehari dan 18 jam seminggu.",
        ),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    capturing = run_eval._CapturingEmbedder(
        _FakeEmbedder(
            {
                "PKWT": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "lembur": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            }
        )
    )
    retriever = LeanHybridRetriever(nodes, embeddings, capturing, bm25_fallback_threshold=0.1)
    generator = _CountingGenerator()
    judge = _CountingJudge()

    items = [
        GoldenQAItem(
            id="GQA-01",
            category="amendment_trap",
            question="Berapa lama jangka waktu kontrak PKWT setelah putusan MK?",
            norm_cluster_ids=["pkwt"],
            required_active_clause_ids=["MK-168-2023-Ps56"],
            outdated_trap_clause_ids=["UU-13-2003-Ps56"],
            reference_answer="Paling lama 5 tahun.",
            key_facts=["Paling lama 5 tahun", "Termasuk perpanjangan"],
        ),
        GoldenQAItem(
            id="GQA-02",
            category="single_clause",
            question="Berapa batas maksimal lembur per hari dan per minggu?",
            norm_cluster_ids=["waktu_kerja_istirahat"],
            required_active_clause_ids=["PP-35-2021-Ps26"],
            reference_answer="4 jam per hari dan 18 jam per minggu.",
            key_facts=["4 jam sehari", "18 jam seminggu"],
        ),
    ]

    ckpt = tmp_path / "checkpoint.json"
    out = tmp_path / "report.json"

    first = run_eval.run_evaluation(
        items,
        retriever=retriever,
        capturing_embedder=capturing,
        generator=generator,
        judge=judge,
        dataset_path="golden_qa.json",
        checkpoint_path=ckpt,
        output_path=out,
        rpm_delay_sec=0.0,
        limit=1,
        resume=True,
        sleep_fn=lambda _: None,
    )
    assert first["metadata"]["total_questions"] == 1
    assert generator.calls == 2  # vera + baseline for GQA-01
    assert judge.calls == 2

    # Resume with all 2 items: GQA-01 must come from checkpoint, only GQA-02 is evaluated.
    second = run_eval.run_evaluation(
        items,
        retriever=retriever,
        capturing_embedder=capturing,
        generator=generator,
        judge=judge,
        dataset_path="golden_qa.json",
        checkpoint_path=ckpt,
        output_path=out,
        rpm_delay_sec=0.0,
        limit=None,
        resume=True,
        sleep_fn=lambda _: None,
    )
    assert second["metadata"]["total_questions"] == 2
    assert generator.calls == 4
    assert judge.calls == 4
    assert second["summary"]["vera_naker"]["degraded_count"] == 0
    assert second["summary"]["baseline"]["degraded_count"] == 0
    assert second["summary"]["vera_naker"]["active_clause_recall"] == 1.0
    assert second["summary"]["vera_naker"]["key_fact_coverage"] == 1.0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert len(saved["results"]) == 2
