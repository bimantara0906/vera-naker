"""Pydantic schemas for VeRA-Naker Golden QA benchmark dataset."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

GoldenQACategory = Literal["single_clause", "cross_reference", "amendment_trap"]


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
