"""Integrity tests for golden_qa.json and updated v4.1 Pydantic schemas."""

import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from vera_naker.eval_schema import GoldenQAItem
from vera_naker.sanitizer import sanitize_query
from vera_naker.schema import AskResponse, ClaimResult, ClauseNode, DraftClaim, LLMGenerationOutput

ROOT_DIR = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT_DIR / "data" / "processed" / "corpus_ketenagakerjaan_6docs_v1.json"
GOLDEN_QA_PATH = ROOT_DIR / "data" / "eval" / "golden_qa.json"


def _load_corpus_index() -> dict[str, ClauseNode]:
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    nodes = [ClauseNode(**item) for item in raw]
    return {node.clause_id: node for node in nodes}


def test_golden_qa_integrity() -> None:
    index = _load_corpus_index()
    raw = json.loads(GOLDEN_QA_PATH.read_text(encoding="utf-8"))
    items = [GoldenQAItem(**entry) for entry in raw]

    assert len(items) == 36
    assert len({item.id for item in items}) == 36
    assert Counter(item.category for item in items) == {
        "single_clause": 12,
        "cross_reference": 12,
        "amendment_trap": 12,
    }

    for item in items:
        sanitized = sanitize_query(item.question)
        assert sanitized.pii_masked_count == 0, f"Unexpected PII mask in {item.id}"

        all_ids = (
            item.required_active_clause_ids
            + item.supporting_clause_ids
            + item.outdated_trap_clause_ids
        )
        for cid in all_ids:
            assert cid in index, f"{item.id}: unknown clause_id {cid}"

        for cid in item.required_active_clause_ids:
            assert index[cid].status == "aktif", (
                f"{item.id}: required_active_clause_id {cid} has status {index[cid].status}"
            )

        for cid in item.outdated_trap_clause_ids:
            assert index[cid].status != "aktif", (
                f"{item.id}: outdated_trap_clause_id {cid} must not have status 'aktif'"
            )


def test_v41_generation_and_response_schemas() -> None:
    oos = LLMGenerationOutput(in_scope=False, out_of_scope_reason="Di luar cakupan.")
    assert oos.claims == []

    valid = LLMGenerationOutput(
        in_scope=True,
        claims=[DraftClaim(claim_text=f"Klaim {i}", citations=["MK-168-2023-Ps56"]) for i in range(5)],
    )
    assert len(valid.claims) == 5

    with pytest.raises(ValidationError):
        LLMGenerationOutput(
            in_scope=True,
            claims=[DraftClaim(claim_text=f"Klaim {i}") for i in range(6)],
        )

    claim = ClaimResult(
        claim_text="PKWT maksimal 5 tahun.",
        citations=["MK-168-2023-Ps56"],
        label="ACTIVE_CITATION",
    )
    assert not hasattr(claim, "confidence")

    resp = AskResponse(status="OK", claims=[claim], norm_expanded=True, latency_ms=123.4)
    assert resp.status == "OK"
    assert resp.from_cache is False
    assert resp.used_bm25_fallback is False
