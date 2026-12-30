"""Regression tests for the extracted 6-regulation corpus norm graph JSON."""

import json
from pathlib import Path

from vera_naker.graph_validator import resolve_active_amendments, validate_corpus_graph
from vera_naker.schema import ClauseNode

CORPUS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "corpus_ketenagakerjaan_6docs_v1.json"
)

EXPECTED_DOCS = {
    "UU No. 13 Tahun 2003",
    "UU No. 6 Tahun 2023 (Pasal 81)",
    "PP No. 35 Tahun 2021",
    "PP No. 36 Tahun 2021",
    "PP No. 51 Tahun 2023",
    "Putusan MK No. 168/PUU-XXI/2023",
}


def _load_corpus() -> tuple[list[ClauseNode], dict[str, ClauseNode]]:
    assert CORPUS_PATH.exists(), f"Missing extracted corpus file: {CORPUS_PATH}"
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    nodes = [ClauseNode(**item) for item in raw]
    return nodes, {n.clause_id: n for n in nodes}


def test_corpus_graph_is_valid() -> None:
    nodes, _ = _load_corpus()
    report = validate_corpus_graph(nodes)
    assert report.is_valid is True, f"Graph errors: {report.errors[:10]}"
    assert report.errors == []


def test_all_six_docs_and_21_mk_norms_present() -> None:
    nodes, _ = _load_corpus()
    present_docs = {n.source_doc for n in nodes}
    assert present_docs == EXPECTED_DOCS
    mk_nodes = [n for n in nodes if n.source_doc == "Putusan MK No. 168/PUU-XXI/2023"]
    assert len(mk_nodes) == 21


def test_critical_amendment_and_repeal_chains() -> None:
    _, index = _load_corpus()

    pkwt_active = [n.clause_id for n in resolve_active_amendments("UU-13-2003-Ps56", index)]
    assert "MK-168-2023-Ps56" in pkwt_active
    assert "5 (lima) tahun" in index["MK-168-2023-Ps56"].text_body

    pesangon_active = [n.clause_id for n in resolve_active_amendments("UU-13-2003-Ps156", index)]
    assert "MK-168-2023-Ps156" in pesangon_active
    assert "paling sedikit" in index["MK-168-2023-Ps156"].text_body

    assert index["UU-13-2003-Ps161"].status == "dicabut"

    assert index["PP-36-2021-Ps26"].status == "diubah"
    assert "PP-51-2023-Ps26" in index["PP-36-2021-Ps26"].relations.amended_by


def test_node_word_count_ceiling() -> None:
    nodes, _ = _load_corpus()
    oversized = [
        (n.clause_id, len(n.text_body.split()))
        for n in nodes
        if len(n.text_body.split()) > 800
    ]
    assert oversized == []
