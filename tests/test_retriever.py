"""Offline unit tests for ONNX sigmoid stability, R-02 retrieval/expansion, and R-03 gate."""

from datetime import date

import faiss
import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from vera_naker.onnx_models import sigmoid
from vera_naker.retriever import (
    HybridNormRetriever,
    expand_and_pack_context,
    format_clause_for_index,
    reciprocal_rank_fusion,
    tokenize_bm25,
)
from vera_naker.schema import ClauseNode, ClauseRelations


def _node(
    clause_id: str,
    *,
    source_doc: str = "UU No. 13 Tahun 2003",
    pasal_number: str = "56",
    status: str = "aktif",
    text_body: str = "Ketentuan PKWT dan hubungan kerja.",
    amends: list[str] | None = None,
    amended_by: list[str] | None = None,
    references: list[str] | None = None,
) -> ClauseNode:
    return ClauseNode(
        clause_id=clause_id,
        source_doc=source_doc,
        pasal_number=pasal_number,
        norm_cluster_id="pkwt",
        status=status,
        effective_date=date(2024, 10, 31),
        text_body=text_body,
        relations=ClauseRelations(
            amends=amends or [],
            amended_by=amended_by or [],
            references=references or [],
        ),
    )


class _FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim

    def encode(
        self,
        texts: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> np.ndarray:
        vec = np.zeros((len(texts), self.dim), dtype=np.float32)
        vec[:, 0] = 1.0
        return vec

    def count_tokens(self, text: str) -> int:
        return len(text.split())


class _FakeReranker:
    def __init__(self, logit_by_marker: dict[str, float], default_logit: float = 0.0) -> None:
        self.logit_by_marker = logit_by_marker
        self.default_logit = default_logit

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 4,
    ) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for passage in passages:
            logit = self.default_logit
            for marker, val in self.logit_by_marker.items():
                if marker in passage:
                    logit = val
                    break
            sig = float(sigmoid(np.array([logit]))[0])
            out.append((logit, sig))
        return out


def test_tokenize_and_format_clause() -> None:
    node = _node(
        "PP-35-2021-Ps8",
        source_doc="PP No. 35 Tahun 2021",
        pasal_number="8",
        text_body="PKWT paling lama 5 (lima) tahun.",
    )
    formatted = format_clause_for_index(node)
    assert formatted.startswith("PP No. 35 Tahun 2021 Pasal 8 (PP-35-2021-Ps8)\n")
    tokens = tokenize_bm25(formatted)
    assert "pp" in tokens
    assert "35" in tokens
    assert "pkwt" in tokens
    assert "5" in tokens


def test_sigmoid_numerical_stability() -> None:
    out = sigmoid(np.array([-1000.0, -1.80, 0.0, 1000.0]))
    assert out[0] == pytest.approx(0.0, abs=1e-12)
    assert out[1] == pytest.approx(0.14185106, abs=1e-6)
    assert out[2] == pytest.approx(0.5, abs=1e-12)
    assert out[3] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.isfinite(out))


def test_reciprocal_rank_fusion_exact_and_cap() -> None:
    list_a = [f"A-{i}" for i in range(10)]
    list_b = ["A-2", "A-0", "B-0"]
    fused = reciprocal_rank_fusion([list_a, list_b], k=60, top_n=8)
    assert len(fused) == 8
    score_map = dict(fused)
    # A-0 is rank 1 in list_a and rank 2 in list_b
    assert score_map["A-0"] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)
    # A-2 is rank 3 in list_a and rank 1 in list_b
    assert score_map["A-2"] == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)
    assert fused[0][0] == "A-0"
    assert fused[1][0] == "A-2"


def test_expand_p1_two_hop_amendment_chain_and_p3_single_hop_refs() -> None:
    nodes = [
        _node("UU-13-2003-Ps56", status="diubah", amended_by=["UU-6-2023-Ps81-Ps56"]),
        _node(
            "UU-6-2023-Ps81-Ps56",
            source_doc="UU No. 6 Tahun 2023",
            status="inkonstitusional_bersyarat",
            amends=["UU-13-2003-Ps56"],
            amended_by=["MK-168-2023-Ps56"],
        ),
        _node(
            "MK-168-2023-Ps56",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            status="aktif",
            amends=["UU-6-2023-Ps81-Ps56"],
        ),
        _node("REF-1", pasal_number="1", references=["REF-2"]),
        _node("REF-2", pasal_number="2"),
    ]
    index = {n.clause_id: n for n in nodes}
    # Give UU-13-2003-Ps56 a direct reference to REF-1 (which references REF-2).
    index["UU-13-2003-Ps56"].relations.references.append("REF-1")

    selected, total_tokens, norm_expanded = expand_and_pack_context(
        ["UU-13-2003-Ps56"],
        index,
        lambda t: len(t.split()),
        max_nodes=7,
        max_tokens=3500,
    )
    selected_ids = [n.clause_id for n in selected]
    # P1: active MK node first, then intermediate UU-6 node; P2: UU-13; P3: direct REF-1 only.
    assert selected_ids == ["MK-168-2023-Ps56", "UU-6-2023-Ps81-Ps56", "UU-13-2003-Ps56", "REF-1"]
    assert "REF-2" not in selected_ids
    assert norm_expanded is True
    assert total_tokens == sum(len(n.text_body.split()) for n in selected)


def test_expand_enforces_max_nodes_and_max_tokens() -> None:
    nodes = [_node(f"N-{i}", text_body="kata " * 100) for i in range(10)]
    index = {n.clause_id: n for n in nodes}
    top_ids = [f"N-{i}" for i in range(10)]

    selected_nodes, total_tokens, _ = expand_and_pack_context(
        top_ids,
        index,
        lambda t: len(t.split()),
        max_nodes=7,
        max_tokens=3500,
    )
    assert len(selected_nodes) == 7
    assert total_tokens == 700

    # Token cap stops before exceeding 250 tokens.
    selected_capped, capped_tokens, _ = expand_and_pack_context(
        top_ids,
        index,
        lambda t: len(t.split()),
        max_nodes=7,
        max_tokens=250,
    )
    assert len(selected_capped) == 2
    assert capped_tokens == 200


def _build_fake_retriever(reranker: _FakeReranker) -> HybridNormRetriever:
    nodes = [
        _node(
            "UU-13-2003-Ps56",
            status="diubah",
            text_body="perjanjian kerja waktu tertentu pkwt lama",
            amended_by=["UU-6-2023-Ps81-Ps56"],
        ),
        _node(
            "UU-6-2023-Ps81-Ps56",
            source_doc="UU No. 6 Tahun 2023",
            status="inkonstitusional_bersyarat",
            text_body="pkwt cipta kerja bersyarat",
            amends=["UU-13-2003-Ps56"],
            amended_by=["MK-168-2023-Ps56"],
        ),
        _node(
            "MK-168-2023-Ps56",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            status="aktif",
            text_body="pkwt maksimal lima tahun putusan mk",
            amends=["UU-6-2023-Ps81-Ps56"],
        ),
    ]
    bm25_corpus = [tokenize_bm25(format_clause_for_index(n)) for n in nodes]
    bm25 = BM25Okapi(bm25_corpus, k1=1.5, b=0.75)

    faiss_index = faiss.IndexFlatIP(4)
    vecs = np.zeros((len(nodes), 4), dtype=np.float32)
    vecs[:, 0] = 1.0
    faiss_index.add(vecs)

    return HybridNormRetriever(
        nodes=nodes,
        bm25=bm25,
        bm25_clause_ids=[n.clause_id for n in nodes],
        faiss_index=faiss_index,
        embedder=_FakeEmbedder(dim=4),
        reranker=reranker,
        threshold=0.25,
    )


def test_r03_out_of_scope_gate_blocks_low_sigmoid() -> None:
    retriever = _build_fake_retriever(_FakeReranker({}, default_logit=-1.80))
    res = retriever.retrieve("cara bikin rendang padang")
    assert res.out_of_scope is True
    assert res.selected_clauses == []
    assert res.context_token_count == 0
    assert res.norm_expanded is False
    assert res.max_reranker_sigmoid == pytest.approx(0.14185106, abs=1e-6)


def test_r03_in_scope_passes_and_expands_active_norm() -> None:
    retriever = _build_fake_retriever(_FakeReranker({"UU-13-2003-Ps56": 0.0}, default_logit=-2.0))
    res = retriever.retrieve("batas waktu pkwt")
    assert res.out_of_scope is False
    assert res.max_reranker_sigmoid == pytest.approx(0.5, abs=1e-6)
    assert res.selected_clauses[0].clause_id == "MK-168-2023-Ps56"
    assert res.timings.total_ms >= 0.0
