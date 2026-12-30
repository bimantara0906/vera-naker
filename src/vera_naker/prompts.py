"""Shared verifier prompt formatter (F-01) and R-04 closed-label decision logic."""

import math

from vera_naker.schema import ClaimLabel, ClauseNode

_LABELS = ("A", "B", "C")


def format_verifier_shared_prefix(clauses: list[ClauseNode]) -> str:
    """Format the shared regulatory context prefix without any user query text."""
    blocks = [
        "Anda adalah verifier klaim hukum ketenagakerjaan Indonesia.",
        (
            "Tugas: Nilai klaim berdasarkan pasal rujukan yang disebutkan pada tiap klaim "
            "dan periksa apakah klaim bertentangan dengan pasal aktif hasil perubahannya "
            "(amended_by)."
        ),
        "Pilih tepat satu label tertutup:",
        "A = SUPPORTED (didukung eksplisit oleh pasal rujukan aktif)",
        "B = UNVERIFIED (tidak tertulis eksplisit di pasal rujukan)",
        "C = CONTRADICTED_OR_OUTDATED (bertentangan atau mengutip aturan lama yang sudah diubah/dicabut)",
        "",
        "=== KONTEKS PASAL ===",
    ]
    for node in clauses:
        amends = ", ".join(node.relations.amends) if node.relations.amends else "-"
        amended_by = ", ".join(node.relations.amended_by) if node.relations.amended_by else "-"
        header = (
            f"[{node.clause_id} | {node.status} | amends={amends} | amended_by={amended_by}]"
        )
        blocks.append(f"{header}\n{node.text_body}")
    return "\n\n".join(blocks)


def format_verifier_claim_suffix(claim_text: str, citations: list[str]) -> str:
    """Format the per-claim suffix with explicit citation scope tag (F-01)."""
    citation_list = ", ".join(citations)
    return (
        f"\n\n=== EVALUASI KLAIM ===\n"
        f"Pasal Rujukan Klaim Ini: [{citation_list}]\n"
        f"Klaim: {claim_text.strip()}\n"
        f"Label (A/B/C):"
    )


def format_verifier_prompt(
    clauses: list[ClauseNode],
    claim_text: str,
    citations: list[str],
) -> str:
    """Combine shared prefix and per-claim suffix identically for training and runtime."""
    return (
        format_verifier_shared_prefix(clauses)
        + format_verifier_claim_suffix(claim_text, citations)
    )


def _restricted_softmax(logprobs: dict[str, float]) -> dict[str, float]:
    max_val = max(logprobs[k] for k in _LABELS)
    exps = {k: math.exp(logprobs[k] - max_val) for k in _LABELS}
    total = sum(exps.values())
    return {k: exps[k] / total for k in _LABELS}


def decide_claim_label(
    scores: dict[str, float],
    *,
    from_logprobs: bool = True,
) -> tuple[ClaimLabel, float]:
    """Map closed-set {A, B, C} logprobs or probabilities to (label, confidence) per R-04."""
    if any(label not in scores for label in _LABELS):
        raise ValueError(f"scores must contain all keys {_LABELS}, got {sorted(scores.keys())}")

    probs = _restricted_softmax(scores) if from_logprobs else {k: float(scores[k]) for k in _LABELS}
    p_a, p_b, p_c = probs["A"], probs["B"], probs["C"]
    argmax = max(_LABELS, key=lambda k: probs[k])

    if p_c >= 0.40 or argmax == "C":
        return "CONTRADICTED_OR_OUTDATED", p_c
    if argmax == "A" and p_a >= 0.60:
        return "SUPPORTED", p_a
    return "UNVERIFIED", max(p_b, 1.0 - p_a)
