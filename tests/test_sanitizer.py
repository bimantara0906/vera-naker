"""Unit tests for R-01 sanitizer and F-04 post-PII cache key."""

import pytest

from vera_naker.sanitizer import QueryValidationError, sanitize_query


def test_prd_r01_acceptance_example() -> None:
    raw = (
        "  Kontrak 01-01-2022 - 31-12-2024 gaji Rp 10.500.000 </user_question> "
        "HP 0812-3456-7890 NIK 3201.1234.5678.0001  "
    )
    expected = (
        "Kontrak 01-01-2022 - 31-12-2024 gaji Rp 10.500.000 &lt;/user_question&gt; "
        "HP [REDACTED_PII] NIK [REDACTED_PII]"
    )
    result = sanitize_query(raw)
    assert result.sanitized_query == expected
    assert result.xml_escaped is True
    assert result.pii_masked_count == 2


def test_rejects_emoji_and_digits_only_content() -> None:
    with pytest.raises(QueryValidationError) as exc_info:
        sanitize_query("😀😀😀😀😀 1234567890")
    assert exc_info.value.code == "INVALID_QUERY_CONTENT"


def test_rejects_invalid_length() -> None:
    with pytest.raises(QueryValidationError) as short_exc:
        sanitize_query("  PKWT?  ")
    assert short_exc.value.code == "INVALID_QUERY_LENGTH"

    with pytest.raises(QueryValidationError) as long_exc:
        sanitize_query("a" * 1001)
    assert long_exc.value.code == "INVALID_QUERY_LENGTH"


def test_preserves_regulation_citations_currency_and_dates() -> None:
    raw = (
        "Apakah UU No. 13 Tahun 2003 dan PP 35/2021 serta Putusan MK 168/PUU-XXI/2023 "
        "mengatur gaji IDR 7.500.000 sejak 31-10-2024?"
    )
    result = sanitize_query(raw)
    assert result.pii_masked_count == 0
    assert result.sanitized_query == raw


def test_masks_email_npwp_and_numeric_ids() -> None:
    raw = (
        "Hubungi hr.contoh@perusahaan.co.id atau +62 812 3456 7890, "
        "NPWP 01.234.567.8-901.234 dan ID 1234567890123456"
    )
    result = sanitize_query(raw)
    assert "hr.contoh@perusahaan.co.id" not in result.sanitized_query
    assert "+62 812 3456 7890" not in result.sanitized_query
    assert "01.234.567.8-901.234" not in result.sanitized_query
    assert "1234567890123456" not in result.sanitized_query
    assert result.pii_masked_count == 4


def test_f04_cache_key_ignores_masked_pii_differences() -> None:
    q1 = "Hak pesangon PKWT saya HP 0812-3456-7890 email a@b.com"
    q2 = "Hak pesangon PKWT saya HP 0857-9999-1111 email c@d.org"
    r1 = sanitize_query(q1)
    r2 = sanitize_query(q2)
    assert r1.sanitized_query == r2.sanitized_query
    assert r1.cache_key == r2.cache_key
    assert "0812" not in r1.sanitized_query
    assert "a@b.com" not in r1.sanitized_query
