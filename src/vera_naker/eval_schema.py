"""Pydantic schemas for VeRA-Naker evaluation datasets in data/eval/."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

GoldenQACategory = Literal["single_clause", "cross_reference", "amendment_trap"]
VerifierExpectedLabel = Literal["SUPPORTED", "UNVERIFIED", "CONTRADICTED_OR_OUTDATED"]
VerifierToken = Literal["A", "B", "C"]
VerifierSubtype = Literal[
    "explicit_active",
    "multi_clause_active",
    "missing_detail",
    "unmentioned_exception",
    "out_of_context_clause",
    "operator_deontic_flip",
    "numeric_distortion",
    "missing_condition",
    "outdated_or_repealed_citation",
    "wrong_citation",
]
CalibrationScope = Literal["in_scope", "out_of_scope"]

_LABEL_TO_TOKEN: dict[VerifierExpectedLabel, VerifierToken] = {
    "SUPPORTED": "A",
    "UNVERIFIED": "B",
    "CONTRADICTED_OR_OUTDATED": "C",
}

_LABEL_TO_SUBTYPES: dict[VerifierExpectedLabel, set[str]] = {
    "SUPPORTED": {"explicit_active", "multi_clause_active"},
    "UNVERIFIED": {"missing_detail", "unmentioned_exception", "out_of_context_clause"},
    "CONTRADICTED_OR_OUTDATED": {
        "operator_deontic_flip",
        "numeric_distortion",
        "missing_condition",
        "outdated_or_repealed_citation",
        "wrong_citation",
    },
}


class ClusterSplit(BaseModel):
    """Locked anti-leakage norm_cluster_id split between train/val and held-out test."""

    version: str
    cutoff_date: date
    random_state: int
    strategy: str
    train_val_clusters: list[str]
    held_out_test_clusters: list[str]
    excluded_noisy_clause_ids: list[str] = Field(default_factory=list)

    @field_validator("version", "strategy")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @model_validator(mode="after")
    def _validate_disjoint_clusters(self) -> "ClusterSplit":
        if not self.train_val_clusters:
            raise ValueError("train_val_clusters must not be empty.")
        if not self.held_out_test_clusters:
            raise ValueError("held_out_test_clusters must not be empty.")
        overlap = set(self.train_val_clusters) & set(self.held_out_test_clusters)
        if overlap:
            raise ValueError(f"Clusters overlap between train_val and held_out: {sorted(overlap)}")
        return self


class GoldenQAItem(BaseModel):
    """Single Golden QA benchmark item with required active and optional trap clause IDs."""

    id: str
    category: GoldenQACategory
    question: str
    norm_cluster_ids: list[str]
    required_active_clause_ids: list[str]
    supporting_clause_ids: list[str] = Field(default_factory=list)
    outdated_trap_clause_ids: list[str] = Field(default_factory=list)
    reference_answer: str
    key_facts: list[str]

    @field_validator("id", "question", "reference_answer")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @field_validator("norm_cluster_ids", "required_active_clause_ids")
    @classmethod
    def _require_non_empty_list(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("List field must not be empty.")
        return value

    @field_validator("key_facts")
    @classmethod
    def _validate_key_facts(cls, value: list[str]) -> list[str]:
        if not (2 <= len(value) <= 5):
            raise ValueError(f"key_facts must contain 2 to 5 items, got {len(value)}.")
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("key_facts entries must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _validate_category_constraints(self) -> "GoldenQAItem":
        if self.category == "single_clause" and len(self.required_active_clause_ids) != 1:
            raise ValueError(
                f"{self.id}: single_clause requires exactly 1 required_active_clause_id."
            )
        if self.category == "cross_reference" and len(self.required_active_clause_ids) < 2:
            raise ValueError(
                f"{self.id}: cross_reference requires at least 2 required_active_clause_ids."
            )
        if self.category == "amendment_trap" and not self.outdated_trap_clause_ids:
            raise ValueError(
                f"{self.id}: amendment_trap requires non-empty outdated_trap_clause_ids."
            )
        return self


class VerifierTestClaim(BaseModel):
    """Held-out claim item formatted for R-04 / F-01 verifier evaluation."""

    id: str
    norm_cluster_id: str
    context_clause_ids: list[str]
    citations: list[str]
    claim_text: str
    expected_label: VerifierExpectedLabel
    expected_token: VerifierToken
    subtype: VerifierSubtype
    rationale: str

    @field_validator("id", "norm_cluster_id", "claim_text", "rationale")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @model_validator(mode="after")
    def _validate_claim_consistency(self) -> "VerifierTestClaim":
        if not self.context_clause_ids:
            raise ValueError(f"{self.id}: context_clause_ids must not be empty.")
        if len(set(self.context_clause_ids)) != len(self.context_clause_ids):
            raise ValueError(f"{self.id}: context_clause_ids must contain unique values.")
        if not self.citations:
            raise ValueError(f"{self.id}: citations must not be empty.")
        if len(set(self.citations)) != len(self.citations):
            raise ValueError(f"{self.id}: citations must contain unique values.")
        missing_in_ctx = set(self.citations) - set(self.context_clause_ids)
        if missing_in_ctx:
            raise ValueError(
                f"{self.id}: citations missing from context_clause_ids: {sorted(missing_in_ctx)}"
            )
        expected_tok = _LABEL_TO_TOKEN[self.expected_label]
        if self.expected_token != expected_tok:
            raise ValueError(
                f"{self.id}: expected_token '{self.expected_token}' does not match "
                f"expected_label '{self.expected_label}' (expected '{expected_tok}')."
            )
        allowed_subtypes = _LABEL_TO_SUBTYPES[self.expected_label]
        if self.subtype not in allowed_subtypes:
            raise ValueError(
                f"{self.id}: subtype '{self.subtype}' is invalid for label "
                f"'{self.expected_label}' (allowed: {sorted(allowed_subtypes)})."
            )
        return self


class CalibrationQuery(BaseModel):
    """Query used to calibrate the R-03 out-of-scope reranker sigmoid threshold."""

    id: str
    query: str
    expected_scope: CalibrationScope
    topic: str
    expected_clause_ids: list[str] = Field(default_factory=list)
    rationale: str

    @field_validator("id", "query", "topic", "rationale")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned

    @model_validator(mode="after")
    def _validate_scope_clause_ids(self) -> "CalibrationQuery":
        if self.expected_scope == "in_scope" and not self.expected_clause_ids:
            raise ValueError(f"{self.id}: in_scope query requires non-empty expected_clause_ids.")
        if self.expected_scope == "out_of_scope" and self.expected_clause_ids:
            raise ValueError(f"{self.id}: out_of_scope query must have empty expected_clause_ids.")
        return self
