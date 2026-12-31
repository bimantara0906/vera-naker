"""Offline unit tests for LeanHybridRetriever (R-02, R-05) and embedding builder."""

from datetime import date

import numpy as np
import pytest

from scripts.build_embeddings import build_corpus_embeddings
from vera_naker.retriever import (
    LeanHybridRetriever,
    collect_amendment_chain,
    expand_and_pack_context,
    format_clause_for_index,
    l2_normalize,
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


class _FakeQueryEmbedder:
    def __init__(self, vec: np.ndarray | None = None, error: Exception | None = None) -> None:
        self.vec = vec
        self.error = error

    def embed_query(self, text: str) -> np.ndarray:
        if self.error is not None:
            raise self.error
        assert self.vec is not None
        return self.vec


def _pkwt_nodes() -> list[ClauseNode]:
    return [
        _node(
            "UU-13-2003-Ps56",
            status="diubah",
            text_body="Perjanjian kerja waktu tertentu pkwt jangka waktu lama.",
            amended_by=["UU-6-2023-Ps81-Ps56"],
        ),
        _node(
            "UU-6-2023-Ps81-Ps56",
            source_doc="UU No. 6 Tahun 2023",
            status="inkonstitusional_bersyarat",
            text_body="Perubahan pkwt cipta kerja bersyarat.",
            amends=["UU-13-2003-Ps56"],
            amended_by=["MK-168-2023-Ps56"],
        ),
        _node(
            "MK-168-2023-Ps56",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            status="aktif",
            text_body="Batas maksimal jangka waktu pkwt lima tahun termasuk perpanjangan.",
            amends=["UU-6-2023-Ps81-Ps56"],
        ),
    ]


def test_l2_normalize_1d_and_2d() -> None:
    vec = l2_normalize(np.array([3.0, 4.0], dtype=np.float64))
    assert vec.dtype == np.float32
    assert vec.shape == (2,)
    assert np.allclose(vec, [0.6, 0.8], atol=1e-6)

    mat = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert mat.dtype == np.float32
    assert np.isclose(np.linalg.norm(mat[0]), 1.0, atol=1e-6)
    assert np.allclose(mat[1], [0.0, 0.0])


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
    assert {"pp", "35", "pkwt", "5"}.issubset(tokens)


def test_reciprocal_rank_fusion_exact_and_top_n_default() -> None:
    list_a = [f"A-{i}" for i in range(10)]
    list_b = ["A-2", "A-0", "B-0"]
    fused = reciprocal_rank_fusion([list_a, list_b], k=60)
    assert len(fused) == 5
    score_map = dict(fused)
    assert score_map["A-0"] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)
    assert score_map["A-2"] == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)
    assert fused[0][0] == "A-0"
    assert fused[1][0] == "A-2"


def test_collect_amendment_chain_and_expand_p1_p2_p3() -> None:
    nodes = _pkwt_nodes() + [
        _node("REF-1", pasal_number="1", references=["REF-2"]),
        _node("REF-2", pasal_number="2"),
    ]
    index = {n.clause_id: n for n in nodes}
    index["UU-13-2003-Ps56"].relations.references.append("REF-1")

    chain = [n.clause_id for n in collect_amendment_chain("UU-13-2003-Ps56", index)]
    assert chain == ["MK-168-2023-Ps56", "UU-6-2023-Ps81-Ps56"]

    selected, norm_expanded = expand_and_pack_context(["UU-13-2003-Ps56"], index)
    selected_ids = [n.clause_id for n in selected]
    assert selected_ids == ["MK-168-2023-Ps56", "UU-6-2023-Ps81-Ps56", "UU-13-2003-Ps56", "REF-1"]
    assert "REF-2" not in selected_ids
    assert norm_expanded is True


def test_expand_enforces_max_nodes_8() -> None:
    nodes = [_node(f"N-{i}") for i in range(12)]
    index = {n.clause_id: n for n in nodes}
    selected, norm_expanded = expand_and_pack_context([f"N-{i}" for i in range(12)], index)
    assert len(selected) == 8
    assert norm_expanded is False


def test_retriever_rejects_mismatched_embedding_shape() -> None:
    nodes = _pkwt_nodes()
    with pytest.raises(ValueError, match="Embeddings shape mismatch"):
        LeanHybridRetriever(nodes, np.ones((2, 4), dtype=np.float32))


def test_retriever_normalizes_query_vec_and_expands_p1() -> None:
    nodes = _pkwt_nodes()
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Unnormalized query vector (norm=0.2) pointing directly at UU-13-2003-Ps56.
    # Without L2-norm, dot product would be 0.2 < 0.35; with L2-norm it is 1.0.
    embedder = _FakeQueryEmbedder(vec=np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float32))
    retriever = LeanHybridRetriever(nodes, embeddings, embedder)

    res = retriever.retrieve("batas kontrak pkwt lama", rrf_top_n=1)
    assert res.out_of_scope is False
    assert res.used_bm25_fallback is False
    assert res.max_cosine == pytest.approx(1.0, abs=1e-5)
    assert [n.clause_id for n in res.selected_clauses] == [
        "MK-168-2023-Ps56",
        "UU-6-2023-Ps81-Ps56",
        "UU-13-2003-Ps56",
    ]
    assert res.norm_expanded is True


def test_retriever_cosine_gate_blocks_out_of_scope() -> None:
    nodes = _pkwt_nodes()
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    embedder = _FakeQueryEmbedder(vec=np.array([0.1, 1.0, 0.0, 0.0], dtype=np.float32))
    retriever = LeanHybridRetriever(nodes, embeddings, embedder, cosine_threshold=0.35)

    res = retriever.retrieve("resep rendang daging sapi")
    assert res.out_of_scope is True
    assert res.selected_clauses == []
    assert res.max_cosine is not None and res.max_cosine < 0.35


def test_retriever_bm25_fallback_on_embed_error_and_gate() -> None:
    nodes = _pkwt_nodes() + [_node(f"EXTRA-{i}", text_body=f"pasal umum nomor {i}") for i in range(10)]
    embeddings = np.ones((len(nodes), 4), dtype=np.float32)
    embedder = _FakeQueryEmbedder(error=TimeoutError("embed timeout"))
    retriever = LeanHybridRetriever(nodes, embeddings, embedder, bm25_fallback_threshold=1.5)

    ok_res = retriever.retrieve("perjanjian kerja waktu tertentu pkwt jangka waktu")
    assert ok_res.used_bm25_fallback is True
    assert ok_res.out_of_scope is False
    assert any(n.clause_id == "MK-168-2023-Ps56" for n in ok_res.selected_clauses)

    oos_res = retriever.retrieve("resep masakan rendang padang")
    assert oos_res.used_bm25_fallback is True
    assert oos_res.out_of_scope is True
    assert oos_res.selected_clauses == []


def test_vector_only_retrieve_returns_raw_top_k() -> None:
    nodes = _pkwt_nodes()
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    embedder = _FakeQueryEmbedder(vec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    retriever = LeanHybridRetriever(nodes, embeddings, embedder)
    top1 = retriever.vector_only_retrieve("apa saja", top_k=1)
    assert [n.clause_id for n in top1] == ["UU-13-2003-Ps56"]


def test_build_corpus_embeddings_batches_and_normalizes() -> None:
    nodes = [_node(f"N-{i}", text_body=f"Isi pasal {i}") for i in range(5)]
    batch_sizes: list[int] = []

    def fake_embed(batch: list[str]) -> np.ndarray:
        batch_sizes.append(len(batch))
        return np.full((len(batch), 4), 2.0, dtype=np.float32)

    matrix = build_corpus_embeddings(
        nodes,
        fake_embed,
        batch_size=2,
        delay_sec=0.0,
        expected_dim=4,
    )
    assert batch_sizes == [2, 2, 1]
    assert matrix.shape == (5, 4)
    assert matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)
