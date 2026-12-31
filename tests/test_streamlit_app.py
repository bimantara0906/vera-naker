"""Offline unit and AppTest integration tests for streamlit_app.py."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import streamlit_app
from vera_naker.engine import LEGAL_DISCLAIMER, VeRAEngine
from vera_naker.retriever import LeanHybridRetriever
from vera_naker.schema import (
    AskResponse,
    ClaimLabel,
    ClaimResult,
    ClauseNode,
    ClauseRelations,
    ClauseStatus,
    DraftClaim,
    LLMGenerationOutput,
)


def _make_app_test() -> AppTest:
    def _runner() -> None:
        import streamlit_app as app

        app.main()

    return AppTest.from_function(_runner, default_timeout=10)


def _sample_nodes() -> list[ClauseNode]:
    return [
        ClauseNode(
            clause_id="UU-13-2003-Ps56",
            source_doc="UU No. 13 Tahun 2003",
            pasal_number="56",
            norm_cluster_id="pkwt",
            status="diubah",
            effective_date=date(2003, 3, 25),
            text_body="Perjanjian kerja dibuat untuk waktu tertentu atau waktu tidak tertentu.",
            relations=ClauseRelations(amended_by=["UU-6-2023-Ps81-Ps56"]),
        ),
        ClauseNode(
            clause_id="UU-6-2023-Ps81-Ps56",
            source_doc="UU No. 6 Tahun 2023",
            pasal_number="81 (Ps. 56)",
            norm_cluster_id="pkwt",
            status="inkonstitusional_bersyarat",
            effective_date=date(2023, 3, 31),
            text_body="PKWT berdasarkan jangka waktu atau selesainya suatu pekerjaan tertentu.",
            relations=ClauseRelations(
                amends=["UU-13-2003-Ps56"],
                amended_by=["MK-168-2023-Ps56"],
            ),
        ),
        ClauseNode(
            clause_id="MK-168-2023-Ps56",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            pasal_number="56",
            norm_cluster_id="pkwt",
            status="aktif",
            effective_date=date(2024, 10, 31),
            text_body="Jangka waktu PKWT paling lama 5 tahun termasuk perpanjangannya.",
            relations=ClauseRelations(amends=["UU-6-2023-Ps81-Ps56"]),
        ),
        ClauseNode(
            clause_id="PP-35-2021-Ps26",
            source_doc="PP No. 35 Tahun 2021",
            pasal_number="26",
            norm_cluster_id="waktu_kerja_istirahat",
            status="aktif",
            effective_date=date(2021, 2, 2),
            text_body="Waktu kerja lembur paling lama 4 jam dalam 1 hari dan 18 jam dalam 1 minggu.",
        ),
    ]


class _FakeEmbedder:
    def __init__(self, vector: np.ndarray | None = None, *, fail: bool = False) -> None:
        self._vector = vector
        self._fail = fail

    def embed_query(self, text: str) -> np.ndarray:
        if self._fail:
            raise TimeoutError("simulated embed timeout")
        assert self._vector is not None
        return self._vector


class _FakeGenerator:
    def __init__(
        self,
        output: LLMGenerationOutput | None = None,
        *,
        fail: bool = False,
    ) -> None:
        self._output = output
        self._fail = fail
        self.calls = 0

    def generate(self, sanitized_query: str, clauses: list[ClauseNode]) -> LLMGenerationOutput:
        self.calls += 1
        if self._fail:
            raise RuntimeError("HTTP 429 quota exceeded")
        assert self._output is not None
        return self._output


def _make_fake_engine(
    *,
    embedder: _FakeEmbedder | None = None,
    generator: _FakeGenerator | None = None,
    maintenance_mode: bool = False,
    session_rpm_limit: int = 6,
) -> VeRAEngine:
    nodes = _sample_nodes()
    embeddings = np.eye(len(nodes), 4, dtype=np.float32)
    retriever = LeanHybridRetriever(
        nodes=nodes,
        embeddings=embeddings,
        query_embedder=embedder,
        cosine_threshold=0.35,
        bm25_fallback_threshold=0.1,
    )
    return VeRAEngine(
        retriever=retriever,
        generator=generator,
        cache_ttl_sec=300.0,
        cache_max_entries=100,
        session_rpm_limit=session_rpm_limit,
        global_rpm_limit=50,
        maintenance_mode=maintenance_mode,
    )


def _run_app_with_engine(engine: VeRAEngine) -> AppTest:
    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        return at


def test_should_show_copy_block_matrix() -> None:
    expected = {
        "OK": True,
        "DEGRADED_RETRIEVAL_ONLY": True,
        "OUT_OF_SCOPE": False,
        "RATE_LIMITED": False,
        "INVALID_QUERY_LENGTH": False,
        "INVALID_QUERY_CONTENT": False,
    }
    for status, flag in expected.items():
        resp = AskResponse(status=status)  # type: ignore[arg-type]
        assert streamlit_app.should_show_copy_block(resp) is flag


def test_badges_and_expander_title() -> None:
    claim_labels: list[ClaimLabel] = [
        "ACTIVE_CITATION",
        "UNVERIFIED_CITATION",
        "OUTDATED_CITATION",
    ]
    for label in claim_labels:
        badge = streamlit_app.get_claim_badge(label)
        assert badge["icon"]
        assert badge["text"].startswith("[")

    statuses: list[ClauseStatus] = [
        "aktif",
        "diubah",
        "inkonstitusional_bersyarat",
        "dicabut",
    ]
    for status in statuses:
        badge = streamlit_app.get_clause_status_badge(status)
        assert badge["icon"]
        assert badge["label"]

    title = streamlit_app.format_clause_expander_title(_sample_nodes()[2])
    assert "Aktif" in title
    assert "MK-168-2023-Ps56" in title


def test_build_copyable_text_ends_with_exact_disclaimer() -> None:
    node = _sample_nodes()[2]
    ok_resp = AskResponse(
        status="OK",
        claims=[
            ClaimResult(
                claim_text="PKWT paling lama 5 tahun.",
                citations=[node.clause_id],
                label="ACTIVE_CITATION",
            )
        ],
        context_clauses=[node],
    )
    ok_text = streamlit_app.build_copyable_text("Berapa lama PKWT?", ok_resp)
    assert ok_text.endswith(LEGAL_DISCLAIMER)
    assert "[MK-168-2023-Ps56]" in ok_text
    assert "[✓ Mengutip Pasal Aktif]" in ok_text

    degraded_resp = AskResponse(
        status="DEGRADED_RETRIEVAL_ONLY",
        context_clauses=[node],
        message="Mode degradasi aktif.",
    )
    degraded_text = streamlit_app.build_copyable_text("Berapa lama PKWT?", degraded_resp)
    assert degraded_text.endswith(LEGAL_DISCLAIMER)
    assert "Mode degradasi aktif." in degraded_text
    assert node.clause_id in degraded_text


def test_read_config_value_and_maintenance_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAINTENANCE_MODE", "true")
    monkeypatch.setenv("CUSTOM_TEST_KEY", "  abc123  ")
    assert streamlit_app.read_config_value("CUSTOM_TEST_KEY") == "abc123"
    assert streamlit_app.is_maintenance_mode() is True

    monkeypatch.delenv("CUSTOM_TEST_KEY", raising=False)
    monkeypatch.setenv("MAINTENANCE_MODE", "false")
    assert streamlit_app.read_config_value("CUSTOM_TEST_KEY", "fallback") == "fallback"
    assert streamlit_app.is_maintenance_mode() is False


def test_build_engine_without_api_key_boots_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(streamlit_app, "read_config_value", lambda key, default="": default)
    engine = streamlit_app.build_engine()
    assert len(engine.retriever.nodes) == 458
    assert engine.generator is None


def test_apptest_initial_render() -> None:
    engine = _make_fake_engine()
    at = _run_app_with_engine(engine)
    assert not at.exception
    assert len(at.button) == 5  # 4 example buttons + 1 submit button
    captions = " ".join(c.value for c in at.caption)
    assert streamlit_app.PRIVACY_NOTICE in captions
    rendered_html = " ".join(m.value for m in at.markdown)
    assert LEGAL_DISCLAIMER in rendered_html


def test_apptest_ok_flow_renders_claims_expanders_and_copy_block() -> None:
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gen = _FakeGenerator(
        output=LLMGenerationOutput(
            in_scope=True,
            claims=[
                DraftClaim(
                    claim_text="Jangka waktu PKWT paling lama 5 tahun termasuk perpanjangannya.",
                    citations=["MK-168-2023-Ps56"],
                )
            ],
        )
    )
    engine = _make_fake_engine(embedder=_FakeEmbedder(vec), generator=gen)

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        at.button(key="example_btn_0").click().run()

    assert not at.exception
    assert at.session_state["is_loading"] is False
    assert at.session_state["last_response"].status == "OK"
    assert len(at.code) == 1
    assert at.code[0].value.endswith(LEGAL_DISCLAIMER)
    assert any("MK-168-2023-Ps56" in exp.label for exp in at.expander)
    assert gen.calls == 1


def test_apptest_out_of_scope_hides_copy_block() -> None:
    zero_vec = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gen = _FakeGenerator(output=LLMGenerationOutput(in_scope=False, claims=[]))
    engine = _make_fake_engine(embedder=_FakeEmbedder(zero_vec), generator=gen)

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        at.text_area(key="query_input").set_value("Berapa rupiah UMP DKI Jakarta tahun 2026?")
        at.button(key="submit_btn").click().run()

    assert not at.exception
    assert at.session_state["last_response"].status == "OUT_OF_SCOPE"
    assert len(at.info) >= 1
    assert len(at.code) == 0


def test_apptest_degraded_flow_shows_warning_and_copy_block() -> None:
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gen = _FakeGenerator(fail=True)
    engine = _make_fake_engine(embedder=_FakeEmbedder(vec), generator=gen)

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        at.text_area(key="query_input").set_value(
            "Berapa batas maksimal jangka waktu PKWT setelah putusan MK?"
        )
        at.button(key="submit_btn").click().run()

    assert not at.exception
    assert at.session_state["last_response"].status == "DEGRADED_RETRIEVAL_ONLY"
    assert len(at.warning) >= 1
    assert len(at.code) == 1
    assert at.code[0].value.endswith(LEGAL_DISCLAIMER)


def test_apptest_invalid_query_shows_exact_r01_error() -> None:
    engine = _make_fake_engine()

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        at.text_area(key="query_input").set_value("12345 ???!!!")
        at.button(key="submit_btn").click().run()

    assert not at.exception
    assert at.session_state["last_response"].status == "INVALID_QUERY_CONTENT"
    assert at.error[0].value == "Pertanyaan harus memuat minimal 5 huruf Latin."
    assert len(at.code) == 0


def test_apptest_rate_limit_triggers_on_seventh_request() -> None:
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    gen = _FakeGenerator(
        output=LLMGenerationOutput(
            in_scope=True,
            claims=[DraftClaim(claim_text="PKWT maksimal 5 tahun.", citations=["MK-168-2023-Ps56"])],
        )
    )
    engine = _make_fake_engine(
        embedder=_FakeEmbedder(vec),
        generator=gen,
        session_rpm_limit=6,
    )

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        for idx in range(7):
            at.text_area(key="query_input").set_value(
                f"Pertanyaan uji ke-{idx + 1} tentang jangka waktu kontrak PKWT"
            )
            at.button(key="submit_btn").click().run()

    assert not at.exception
    assert at.session_state["last_response"].status == "RATE_LIMITED"
    assert len(at.warning) >= 1
    assert gen.calls == 6


def test_apptest_maintenance_mode_skips_generator() -> None:
    gen = _FakeGenerator(
        output=LLMGenerationOutput(
            in_scope=True,
            claims=[DraftClaim(claim_text="Seharusnya tidak dipanggil.", citations=[])],
        )
    )
    engine = _make_fake_engine(generator=gen, maintenance_mode=True)

    with patch("streamlit_app.get_engine", return_value=engine):
        at = _make_app_test()
        at.run()
        assert any("Mode pemeliharaan" in w.value for w in at.warning)
        at.text_area(key="query_input").set_value(
            "Berapa lama batas maksimal waktu kerja lembur menurut PP 35?"
        )
        at.button(key="submit_btn").click().run()

    assert not at.exception
    assert at.session_state["last_response"].status == "DEGRADED_RETRIEVAL_ONLY"
    assert gen.calls == 0
