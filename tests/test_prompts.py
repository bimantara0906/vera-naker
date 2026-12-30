"""Unit tests for shared verifier prompt formatter (F-01) and R-04 decision rules."""

from datetime import date

import pytest

from vera_naker.prompts import (
    decide_claim_label,
    format_verifier_claim_suffix,
    format_verifier_prompt,
    format_verifier_shared_prefix,
)
from vera_naker.schema import ClauseNode, ClauseRelations


def _sample_clauses() -> list[ClauseNode]:
    return [
        ClauseNode(
            clause_id="UU-13-2003-Ps59",
            source_doc="UU No. 13 Tahun 2003",
            pasal_number="59",
            norm_cluster_id="pkwt",
            status="diubah",
            effective_date=date(2003, 3, 25),
            text_body="PKWT paling lama 2 tahun dan dapat diperpanjang 1 tahun.",
            relations=ClauseRelations(amended_by=["MK-168-2023-Ps59"]),
        ),
        ClauseNode(
            clause_id="MK-168-2023-Ps59",
            source_doc="Putusan MK No. 168/PUU-XXI/2023",
            pasal_number="59",
            norm_cluster_id="pkwt",
            status="aktif",
            effective_date=date(2024, 10, 31),
            text_body="Jangka waktu PKWT paling lama 5 tahun termasuk perpanjangan.",
            relations=ClauseRelations(amends=["UU-13-2003-Ps59"]),
        ),
    ]


def test_shared_prefix_and_f01_citation_scope_tag() -> None:
    clauses = _sample_clauses()
    prefix = format_verifier_shared_prefix(clauses)
    assert "[UU-13-2003-Ps59 | diubah | amends=- | amended_by=MK-168-2023-Ps59]" in prefix
    assert "[MK-168-2023-Ps59 | aktif | amends=UU-13-2003-Ps59 | amended_by=-]" in prefix

    suffix = format_verifier_claim_suffix(
        "PKWT maksimal 5 tahun termasuk perpanjangan.",
        ["MK-168-2023-Ps59"],
    )
    assert "Pasal Rujukan Klaim Ini: [MK-168-2023-Ps59]" in suffix

    full = format_verifier_prompt(
        clauses,
        "PKWT maksimal 5 tahun termasuk perpanjangan.",
        ["MK-168-2023-Ps59"],
    )
    assert full == prefix + suffix


def test_r04_and_f01_exact_probability_cases() -> None:
    # Claim 1 from PRD R-04: p_A=0.18, p_B=0.34, p_C=0.48 -> CONTRADICTED_OR_OUTDATED (0.48)
    label1, conf1 = decide_claim_label({"A": 0.18, "B": 0.34, "C": 0.48}, from_logprobs=False)
    assert label1 == "CONTRADICTED_OR_OUTDATED"
    assert conf1 == pytest.approx(0.48)

    # Claim 2 from PRD R-04 / F-01: p_A=0.54, p_B=0.30, p_C=0.16 -> UNVERIFIED (0.46)
    label2, conf2 = decide_claim_label({"A": 0.54, "B": 0.30, "C": 0.16}, from_logprobs=False)
    assert label2 == "UNVERIFIED"
    assert conf2 == pytest.approx(0.46)

    # Supported case: argmax == A and p_A >= 0.60, p_C < 0.40
    label3, conf3 = decide_claim_label({"A": 0.72, "B": 0.20, "C": 0.08}, from_logprobs=False)
    assert label3 == "SUPPORTED"
    assert conf3 == pytest.approx(0.72)


def test_decide_claim_label_from_logprobs_and_missing_key() -> None:
    label, conf = decide_claim_label({"A": 2.0, "B": 0.0, "C": -1.0}, from_logprobs=True)
    assert label == "SUPPORTED"
    assert conf > 0.80

    with pytest.raises(ValueError, match="must contain all keys"):
        decide_claim_label({"A": 1.0, "B": 0.0})
