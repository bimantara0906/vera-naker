"""Pydantic schemas for VeRA-Naker corpus nodes and claim verification results."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ClauseStatus = Literal["aktif", "diubah", "dicabut", "inkonstitusional_bersyarat"]
ClaimLabel = Literal[
    "SUPPORTED",
    "UNVERIFIED",
    "CONTRADICTED_OR_OUTDATED",
    "VERIFICATION_UNAVAILABLE",
]


class ClauseRelations(BaseModel):
    """Directed relations between regulatory clause nodes."""

    amends: list[str] = Field(default_factory=list)
    amended_by: list[str] = Field(default_factory=list)
    implements: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class ClauseNode(BaseModel):
    """Single normative unit across the 6 core Indonesian labor regulations."""

    clause_id: str
    source_doc: str
    pasal_number: str
    norm_cluster_id: str
    status: ClauseStatus
    effective_date: date
    text_body: str
    relations: ClauseRelations = Field(default_factory=ClauseRelations)

    @field_validator("clause_id", "source_doc", "pasal_number", "norm_cluster_id", "text_body")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned


class ClaimResult(BaseModel):
    """Verified (or degraded) atomic claim returned by VeRAEngine."""

    claim_text: str
    citations: list[str] = Field(default_factory=list)
    label: ClaimLabel
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str | None = None
