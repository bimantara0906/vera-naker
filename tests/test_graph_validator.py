"""Unit tests for corpus graph integrity validation and active amendment lookup."""

from datetime import date

from vera_naker.graph_validator import resolve_active_amendments, validate_corpus_graph
from vera_naker.schema import ClauseNode, ClauseRelations


def _valid_pkwt_chain() -> list[ClauseNode]:
    return [
        ClauseNode(
            clause_id="UU-13-2003-Ps59",
            source_doc="UU No. 13 Tahun 2003",
            pasal_number="59",
            norm_cluster_id="pkwt",
            status="diubah",
            effective_date=date(2003, 3, 25),
            text_body="Ketentuan lama PKWT.",
            relations=ClauseRelations(amended_by=["UU-6-2023-Ps81-Ps59"]),
        ),
        ClauseNode(
            clause_id="UU-6-2023-Ps81-Ps59",
            source_doc="UU No. 6 Tahun 2023",
            pasal_number="59",
            norm_cluster_id="pkwt",
            status="inkonstitusional_bersyarat",
            effective_date=date(2023, 3, 31),
            text_body="Perubahan PKWT dalam UU Cipta Kerja.",
            relations=ClauseRelations(
                amends=["UU-13-2003-Ps59"],
                amended_by=["MK-168-2023-Ps59"],
            ),
        ),
        ClauseNode(
            clause_id="MK-168-2023-Ps59",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            pasal_number="59",
            norm_cluster_id="pkwt",
            status="aktif",
            effective_date=date(2024, 10, 31),
            text_body="Batas maksimal PKWT 5 tahun termasuk perpanjangan.",
            relations=ClauseRelations(amends=["UU-6-2023-Ps81-Ps59"]),
        ),
    ]


def test_valid_three_node_chain() -> None:
    nodes = _valid_pkwt_chain()
    report = validate_corpus_graph(nodes)
    assert report.is_valid is True
    assert report.errors == []
    assert report.node_count == 3


def test_resolve_active_amendments() -> None:
    nodes = _valid_pkwt_chain()
    index = {n.clause_id: n for n in nodes}
    active = resolve_active_amendments("UU-13-2003-Ps59", index)
    assert [n.clause_id for n in active] == ["MK-168-2023-Ps59"]


def test_detects_duplicate_clause_id() -> None:
    nodes = _valid_pkwt_chain()
    nodes.append(nodes[0].model_copy(deep=True))
    report = validate_corpus_graph(nodes)
    assert report.is_valid is False
    assert any("Duplicate clause_id" in err for err in report.errors)


def test_detects_missing_target_and_asymmetry() -> None:
    node_a = ClauseNode(
        clause_id="A",
        source_doc="Doc",
        pasal_number="1",
        norm_cluster_id="c1",
        status="aktif",
        effective_date=date(2024, 1, 1),
        text_body="Isi A",
        relations=ClauseRelations(amends=["B"], references=["MISSING"]),
    )
    node_b = ClauseNode(
        clause_id="B",
        source_doc="Doc",
        pasal_number="2",
        norm_cluster_id="c1",
        status="aktif",
        effective_date=date(2024, 1, 1),
        text_body="Isi B",
    )
    report = validate_corpus_graph([node_a, node_b])
    assert report.is_valid is False
    assert any("Missing target 'MISSING'" in err for err in report.errors)
    assert any("Asymmetric relation" in err for err in report.errors)


def test_detects_self_loop_and_missing_amended_by() -> None:
    node = ClauseNode(
        clause_id="X",
        source_doc="Doc",
        pasal_number="10",
        norm_cluster_id="c1",
        status="diubah",
        effective_date=date(2024, 1, 1),
        text_body="Isi X",
        relations=ClauseRelations(references=["X"]),
    )
    report = validate_corpus_graph([node])
    assert report.is_valid is False
    assert any("Self-loop" in err for err in report.errors)
    assert any("amended_by is empty" in err for err in report.errors)


def test_detects_amended_by_cycle() -> None:
    node_a = ClauseNode(
        clause_id="A",
        source_doc="Doc",
        pasal_number="1",
        norm_cluster_id="c1",
        status="diubah",
        effective_date=date(2024, 1, 1),
        text_body="Isi A",
        relations=ClauseRelations(amends=["B"], amended_by=["B"]),
    )
    node_b = ClauseNode(
        clause_id="B",
        source_doc="Doc",
        pasal_number="2",
        norm_cluster_id="c1",
        status="diubah",
        effective_date=date(2024, 1, 1),
        text_body="Isi B",
        relations=ClauseRelations(amends=["A"], amended_by=["A"]),
    )
    report = validate_corpus_graph([node_a, node_b])
    assert report.is_valid is False
    assert any("Cycle detected" in err for err in report.errors)


def test_optional_token_counter_limit() -> None:
    nodes = _valid_pkwt_chain()
    report = validate_corpus_graph(nodes, token_counter=lambda text: len(text.split()), max_tokens=4)
    assert report.is_valid is False
    assert any("exceeds token limit" in err for err in report.errors)
