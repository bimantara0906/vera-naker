"""Deterministic query sanitizer (PRD v4.1 R-01) and post-PII cache key (F-04)."""

import hashlib
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x09\x0b-\x1f]")
_WHITESPACE_RE = re.compile(r"\s+")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

# Spans exempted from PII redaction so legal citations, currency, and dates remain intact.
_PROTECTED_PATTERNS = (
    re.compile(r"(?:UU|PP|Putusan)[^0-9]{0,15}\d+"),
    re.compile(r"(?:Rp\.?|IDR)\s*[\d.,]+"),
    re.compile(r"\b\d{1,4}[/\-]\d{1,2}[/\-]\d{1,4}\b"),
)

# PII patterns masked to [REDACTED_PII] (phone anchored on trailing digit per R-01).
_PII_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<!\d)(?:\+62|62|0)[\s\-]?8[\d\s\-]{6,12}\d(?!\d)"),
    re.compile(r"\b(?:\d{4}[.\-\s]){3}\d{4}\b"),
    re.compile(r"\b\d{2}[.\-\s]?\d{3}[.\-\s]?\d{3}[.\-\s]?\d[\-\s.]?\d{3}[.\-\s]?\d{3}\b"),
    re.compile(r"\b\d{10,16}\b"),
)

_MIN_QUERY_LEN = 10
_MAX_QUERY_LEN = 1000
_MIN_LATIN_LETTERS = 5
_PII_TOKEN = "[REDACTED_PII]"


class QueryValidationError(ValueError):
    """Raised when a query fails R-01 length or content validation."""

    def __init__(
        self,
        code: Literal["INVALID_QUERY_LENGTH", "INVALID_QUERY_CONTENT"],
        message: str,
    ) -> None:
        super().__init__(message)
        self.code = code


class SanitizeResult(BaseModel):
    """Sanitized query output plus zero-text telemetry metadata."""

    sanitized_query: str
    normalized_char_len: int
    pii_masked_count: int
    xml_escaped: bool
    cache_key: str


def sanitize_query(query: str) -> SanitizeResult:
    """Apply R-01 normalization, validation, XML escaping, PII masking, and SHA-256 cache key."""
    # Step 1: Unicode NFKC, strip control chars (except \n), collapse whitespace, trim.
    normalized = unicodedata.normalize("NFKC", query)
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    char_len = len(normalized)

    # Step 2: Length bounds check.
    if char_len < _MIN_QUERY_LEN or char_len > _MAX_QUERY_LEN:
        raise QueryValidationError(
            "INVALID_QUERY_LENGTH",
            f"Panjang pertanyaan harus antara {_MIN_QUERY_LEN} dan {_MAX_QUERY_LEN} karakter.",
        )

    # Step 3: Minimum Latin letter check.
    if len(_LATIN_LETTER_RE.findall(normalized)) < _MIN_LATIN_LETTERS:
        raise QueryValidationError(
            "INVALID_QUERY_CONTENT",
            f"Pertanyaan harus memuat minimal {_MIN_LATIN_LETTERS} huruf Latin.",
        )

    # Step 4: XML escaping.
    escaped = normalized.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    xml_escaped = escaped != normalized

    # Step 5: Protect exempted spans, mask PII, then restore protected spans.
    # Private-use sentinel avoids colliding with normal user text.
    placeholders: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        idx = len(placeholders)
        placeholders.append(match.group(0))
        return f"\ue000{idx}\ue001"

    working = escaped
    for pattern in _PROTECTED_PATTERNS:
        working = pattern.sub(_stash, working)

    pii_masked_count = 0
    for pattern in _PII_PATTERNS:
        working, count = pattern.subn(_PII_TOKEN, working)
        pii_masked_count += count

    for idx, original in enumerate(placeholders):
        working = working.replace(f"\ue000{idx}\ue001", original)

    # F-04: Compute cache key strictly from post-PII sanitized_query.
    cache_key = hashlib.sha256(working.encode("utf-8")).hexdigest()

    return SanitizeResult(
        sanitized_query=working,
        normalized_char_len=char_len,
        pii_masked_count=pii_masked_count,
        xml_escaped=xml_escaped,
        cache_key=cache_key,
    )
