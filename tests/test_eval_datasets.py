"""Integrity, anti-leakage, and compatibility tests for data/eval/ datasets."""

import json
from collections import Counter
from pathlib import Path

from vera_naker.eval_schema import (
    CalibrationQuery,
    ClusterSplit,
    GoldenQAItem,
    VerifierTestClaim,
)
from vera_naker.graph_validator import resolve_active_amendments
from vera_naker.prompts import format_verifier_prompt
from vera_naker.sanitizer import sanitize_query
from vera_naker.schema import ClauseNode

ROOT_DIR = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT_DIR / "data" / "processed" / "corpus_ketenagakerjaan_6docs_v1.json"
EVAL_DIR = ROOT_DIR / "data" / "eval"


def _load_corpus() -> tuple[list[ClauseNode], dict[str, ClauseNode]]:
    raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    nodes = [ClauseNode(**item) for item in raw]
    return nodes, {node.clause_id: node for node in nodes}


def _load_split() -> ClusterSplit:
    raw = json.loads((EVAL_DIR / "cluster_split.json").read_text(encoding="utf-8"))
    return ClusterSplit(**raw)


def test_cluster_split_covers_all_clusters_with_zero_leakage() -> None:
    nodes, _ = _load_corpus()
    split = _load_split()

    corpus_clusters = {node.norm_cluster_id for node in nodes}
    train_set = set(split.train_val_clusters)
    held_set = set(split.held_out_test_clusters)

    assert train_set.isdisjoint(held_set)
    assert train_set | held_set == corpus_clusters
    assert len(train_set) == 7
    assert len(held_set) == 3

    train_nodes = [n for n in nodes if n.norm_cluster_id in train_set]
    held_nodes = [n for n in nodes if n.norm_cluster_id in held_set]
    assert len(train_nodes) == 377
    assert len(held_nodes) == 81


def test_golden_qa_integrity() -> None:
    _, index = _load_corpus()
    split = _load_split()
    excluded = set(split.excluded_noisy_clause_ids)

    raw = json.loads((EVAL_DIR / "golden_qa.json").read_text(encoding="utf-8"))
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
            assert cid not in excluded, f"{item.id}: references excluded noisy clause_id {cid}"

        for cid in item.required_active_clause_ids:
            assert index[cid].status == "aktif", (
                f"{item.id}: required_active_clause_id {cid} has status {index[cid].status}"
            )

        for cid in item.outdated_trap_clause_ids:
            assert index[cid].status != "aktif", (
                f"{item.id}: outdated_trap_clause_id {cid} must not have status 'aktif'"
            )


def test_verifier_claims_integrity_and_zero_leakage() -> None:
    _, index = _load_corpus()
    split = _load_split()
    held_clusters = set(split.held_out_test_clusters)
    excluded = set(split.excluded_noisy_clause_ids)

    raw = json.loads((EVAL_DIR / "verifier_test_claims.json").read_text(encoding="utf-8"))
    claims = [VerifierTestClaim(**entry) for entry in raw]

    assert len(claims) == 90
    assert len({c.id for c in claims}) == 90
    assert Counter(c.expected_label for c in claims) == {
        "SUPPORTED": 30,
        "UNVERIFIED": 30,
        "CONTRADICTED_OR_OUTDATED": 30,
    }

    c_subtypes = Counter(c.subtype for c in claims if c.expected_label == "CONTRADICTED_OR_OUTDATED")
    assert set(c_subtypes.keys()) == {
        "operator_deontic_flip",
        "numeric_distortion",
        "missing_condition",
        "outdated_or_repealed_citation",
        "wrong_citation",
    }
    assert all(count >= 4 for count in c_subtypes.values())

    multi_ctx_count = sum(1 for c in claims if len(c.context_clause_ids) >= 2)
    assert multi_ctx_count >= 45, f"Expected >= 45 multi-clause contexts, got {multi_ctx_count}"

    for claim in claims:
        assert claim.norm_cluster_id in held_clusters, (
            f"{claim.id}: cluster {claim.norm_cluster_id} leaks outside held-out set"
        )

        ctx_set = set(claim.context_clause_ids)
        for cid in claim.context_clause_ids + claim.citations:
            assert cid in index, f"{claim.id}: unknown clause_id {cid}"
            assert cid not in excluded, f"{claim.id}: references excluded noisy clause_id {cid}"
            assert index[cid].norm_cluster_id in held_clusters, (
                f"{claim.id}: clause {cid} ({index[cid].norm_cluster_id}) leaks outside held-out"
            )

        if claim.expected_label == "SUPPORTED":
            assert any(index[cid].status == "aktif" for cid in claim.citations), (
                f"{claim.id}: SUPPORTED claim must cite at least one active clause"
            )

        # R-04 / RK-02: if any cited clause is non-active, all resolved active amendments
        # must be present in context_clause_ids.
        for cid in claim.citations:
            if index[cid].status != "aktif":
                active_ids = {node.clause_id for node in resolve_active_amendments(cid, index)}
                missing = active_ids - ctx_set
                assert not missing, (
                    f"{claim.id}: missing active amended_by nodes {sorted(missing)} for {cid}"
                )

        # Verify seamless compatibility with shared prompt formatter.
        ctx_nodes = [index[cid] for cid in claim.context_clause_ids]
        prompt = format_verifier_prompt(ctx_nodes, claim.claim_text, claim.citations)
        assert f"Pasal Rujukan Klaim Ini: [{', '.join(claim.citations)}]" in prompt
        assert len(prompt.split()) <= 2500, f"{claim.id}: prompt exceeds 2500 words"


def test_calibration_queries_integrity() -> None:
    _, index = _load_corpus()
    split = _load_split()
    excluded = set(split.excluded_noisy_clause_ids)

    raw = json.loads((EVAL_DIR / "calibration_queries.json").read_text(encoding="utf-8"))
    queries = [CalibrationQuery(**entry) for entry in raw]

    assert len(queries) == 24
    assert len({q.id for q in queries}) == 24
    assert Counter(q.expected_scope for q in queries) == {
        "in_scope": 12,
        "out_of_scope": 12,
    }

    for q in queries:
        sanitized = sanitize_query(q.query)
        assert sanitized.pii_masked_count == 0, f"Unexpected PII mask in {q.id}"
        for cid in q.expected_clause_ids:
            assert cid in index, f"{q.id}: unknown clause_id {cid}"
            assert cid not in excluded, f"{q.id}: references excluded noisy clause_id {cid}"
            assert index[cid].status == "aktif", (
                f"{q.id}: expected_clause_id {cid} has status {index[cid].status}"
            )
