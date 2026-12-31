"""Offline unit tests for VeRAEngine (R-03, R-04, R-05, R-08, R-09)."""

from datetime import date

import numpy as np

from vera_naker.engine import VeRAEngine, verify_claims
from vera_naker.retriever import LeanHybridRetriever
from vera_naker.schema import ClauseNode, ClauseRelations, DraftClaim, LLMGenerationOutput


def _node(
    clause_id: str,
    *,
    status: str = "aktif",
    text_body: str = "Ketentuan PKWT jangka waktu maksimal lima tahun.",
    amends: list[str] | None = None,
    amended_by: list[str] | None = None,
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
    def __init__(self, vec: np.ndarray) -> None:
        self.vec = vec

    def embed_query(self, text: str) -> np.ndarray:
        return self.vec


class _SequenceGenerator:
    """Returns a scripted sequence of LLMGenerationOutput or raises Exceptions."""

    def __init__(self, outcomes: list[LLMGenerationOutput | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def generate(self, sanitized_query: str, clauses: list[ClauseNode]) -> LLMGenerationOutput:
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_retriever() -> LeanHybridRetriever:
    nodes = [
        _node(
            "UU-13-2003-Ps56",
            status="diubah",
            text_body="Perjanjian kerja waktu tertentu pkwt aturan lama.",
            amended_by=["MK-168-2023-Ps56"],
        ),
        _node(
            "MK-168-2023-Ps56",
            status="aktif",
            text_body="Jangka waktu pkwt paling lama lima tahun termasuk perpanjangan.",
            amends=["UU-13-2003-Ps56"],
        ),
        *[
            _node(f"BG-{i}", text_body=f"Ketentuan umum administrasi nomor {i}.")
            for i in range(6)
        ],
    ]
    embeddings = np.zeros((len(nodes), 4), dtype=np.float32)
    embeddings[0] = [1.0, 0.0, 0.0, 0.0]
    embeddings[1] = [0.9, 0.1, 0.0, 0.0]
    embeddings[2:] = [0.0, 0.0, 1.0, 0.0]
    return LeanHybridRetriever(
        nodes,
        embeddings,
        _FakeEmbedder(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)),
        bm25_fallback_threshold=0.1,
    )


def test_verify_claims_all_three_labels_and_strips_fictional() -> None:
    clauses = [
        _node("UU-13-2003-Ps59", status="diubah"),
        _node("UU-13-2003-Ps56", status="diubah", amended_by=["MK-168-2023-Ps56"]),
        _node("MK-168-2023-Ps56", status="aktif", amends=["UU-13-2003-Ps56"]),
    ]
    drafts = [
        DraftClaim(claim_text="Klaim aturan lama saja.", citations=["UU-13-2003-Ps59"]),
        DraftClaim(
            claim_text="Klaim historis dengan pasal aktif.",
            citations=["UU-13-2003-Ps56", "MK-168-2023-Ps56", "PASAL-FIKTIF"],
        ),
        DraftClaim(claim_text="Klaim tanpa pasal konteks.", citations=["PASAL-FIKTIF-999"]),
    ]
    results = verify_claims(drafts, clauses)
    assert results[0].label == "OUTDATED_CITATION"
    assert results[0].citations == ["UU-13-2003-Ps59"]

    assert results[1].label == "ACTIVE_CITATION"
    assert results[1].citations == ["UU-13-2003-Ps56", "MK-168-2023-Ps56"]

    assert results[2].label == "UNVERIFIED_CITATION"
    assert results[2].citations == []


def test_verify_claims_normalizes_header_wrapped_citations_and_rejects_fake() -> None:
    clauses = [
        _node("PP-35-2021-Ps8", status="aktif"),
        _node("UU-13-2003-Ps59", status="diubah"),
    ]
    drafts = [
        DraftClaim(
            claim_text="PKWT maksimal 5 tahun.",
            citations=["[PP-35-2021-Ps8 | STATUS: aktif | DIUBAH_OLEH: -]", "[PP-35-2021-Ps8]"],
        ),
        DraftClaim(
            claim_text="Aturan lama.",
            citations=["[UU-13-2003-Ps59 | STATUS: diubah | DIUBAH_OLEH: -]"],
        ),
        DraftClaim(
            claim_text="Sitasi fiktif dengan format header.",
            citations=["[PASAL-FIKTIF-999 | STATUS: aktif | DIUBAH_OLEH: -]"],
        ),
    ]
    results = verify_claims(drafts, clauses)
    assert results[0].citations == ["PP-35-2021-Ps8"]
    assert results[0].label == "ACTIVE_CITATION"

    assert results[1].citations == ["UU-13-2003-Ps59"]
    assert results[1].label == "OUTDATED_CITATION"

    assert results[2].citations == []
    assert results[2].label == "UNVERIFIED_CITATION"


def test_engine_validation_rejects_short_query_without_calling_llm() -> None:
    gen = _SequenceGenerator([])
    engine = VeRAEngine(_make_retriever(), gen)
    resp = engine.ask("PKWT?")
    assert resp.status == "INVALID_QUERY_LENGTH"
    assert gen.calls == 0


def test_engine_out_of_scope_from_llm_forces_empty_claims_and_caches() -> None:
    gen = _SequenceGenerator(
        [
            LLMGenerationOutput(
                in_scope=False,
                out_of_scope_reason="Nominal UMP daerah di luar 6 regulasi inti.",
                claims=[DraftClaim(claim_text="Harus diabaikan", citations=["MK-168-2023-Ps56"])],
            )
        ]
    )
    engine = VeRAEngine(_make_retriever(), gen)
    first = engine.ask("Berapa rupiah nominal UMP DKI Jakarta tahun 2026?")
    assert first.status == "OUT_OF_SCOPE"
    assert first.claims == []
    assert first.from_cache is False
    assert gen.calls == 1

    second = engine.ask("Berapa rupiah nominal UMP DKI Jakarta tahun 2026?")
    assert second.status == "OUT_OF_SCOPE"
    assert second.from_cache is True
    assert gen.calls == 1


def test_engine_anti_poisoning_cache_never_caches_degraded_responses() -> None:
    gen = _SequenceGenerator(
        [
            RuntimeError("HTTP 429 quota exceeded"),
            LLMGenerationOutput(
                in_scope=True,
                claims=[
                    DraftClaim(
                        claim_text="Jangka waktu PKWT paling lama 5 tahun.",
                        citations=["MK-168-2023-Ps56"],
                    )
                ],
            ),
        ]
    )
    engine = VeRAEngine(_make_retriever(), gen)

    first = engine.ask("Berapa lama batas maksimal kontrak PKWT saat ini?")
    assert first.status == "DEGRADED_RETRIEVAL_ONLY"
    assert len(first.context_clauses) >= 2
    assert first.from_cache is False

    # Identical query must NOT reuse the degraded response; it should retry and succeed.
    second = engine.ask("Berapa lama batas maksimal kontrak PKWT saat ini?")
    assert second.status == "OK"
    assert second.from_cache is False
    assert second.claims[0].label == "ACTIVE_CITATION"
    assert gen.calls == 2

    # Third identical query hits the valid OK cache.
    third = engine.ask("Berapa lama batas maksimal kontrak PKWT saat ini?")
    assert third.status == "OK"
    assert third.from_cache is True
    assert gen.calls == 2


def test_engine_empty_claims_when_in_scope_true_falls_back_to_degraded() -> None:
    gen = _SequenceGenerator([LLMGenerationOutput(in_scope=True, claims=[])])
    engine = VeRAEngine(_make_retriever(), gen)
    resp = engine.ask("Berapa lama batas maksimal kontrak PKWT saat ini?")
    assert resp.status == "DEGRADED_RETRIEVAL_ONLY"
    assert len(resp.context_clauses) > 0


def test_engine_maintenance_mode_bypasses_gemini() -> None:
    gen = _SequenceGenerator([AssertionError("Generator must not be called in maintenance mode")])
    engine = VeRAEngine(_make_retriever(), gen, maintenance_mode=True)
    resp = engine.ask("Ketentuan perjanjian kerja waktu tertentu pkwt")
    assert resp.status == "DEGRADED_RETRIEVAL_ONLY"
    assert resp.used_bm25_fallback is True
    assert len(resp.context_clauses) > 0
    assert gen.calls == 0


def test_engine_session_rate_limit_blocks_7th_cache_miss() -> None:
    now = [1000.0]
    gen = _SequenceGenerator(
        [
            LLMGenerationOutput(
                in_scope=True,
                claims=[DraftClaim(claim_text="OK", citations=["MK-168-2023-Ps56"])],
            )
        ]
    )
    engine = VeRAEngine(
        _make_retriever(),
        gen,
        session_rpm_limit=6,
        global_rpm_limit=12,
        clock=lambda: now[0],
    )

    for i in range(6):
        resp = engine.ask(f"Pertanyaan unik mengenai PKWT ke-{i} sekarang", session_id="sess-1")
        assert resp.status == "OK"

    blocked = engine.ask("Pertanyaan unik mengenai PKWT ke-6 sekarang", session_id="sess-1")
    assert blocked.status == "RATE_LIMITED"
    assert gen.calls == 6

    # Advance 61 seconds: sliding window resets.
    now[0] += 61.0
    unblocked = engine.ask("Pertanyaan unik mengenai PKWT ke-7 sekarang", session_id="sess-1")
    assert unblocked.status == "OK"
    assert gen.calls == 7
