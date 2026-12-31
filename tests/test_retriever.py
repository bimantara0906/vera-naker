"""Offline unit tests for pure-Python retriever helpers and embedding builder."""

from datetime import date

import numpy as np
import pytest

from scripts.build_embeddings import build_corpus_embeddings
from vera_naker.retriever import (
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
