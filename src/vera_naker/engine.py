"""VeRAEngine: Structured Gemini Generation (R-03), Deterministic Verifier (R-04), and Safeguards."""

import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Protocol

from google import genai
from google.genai import types

from vera_naker.retriever import LeanHybridRetriever
from vera_naker.sanitizer import QueryValidationError, sanitize_query
from vera_naker.schema import (
    AskResponse,
    ClaimLabel,
    ClaimResult,
    ClauseNode,
    DraftClaim,
    LLMGenerationOutput,
)

GENERATOR_MODEL = "gemini-3.5-flash-lite"
GENERATE_TIMEOUT_MS = 10000
LEGAL_DISCLAIMER = (
    "Catatan: Informasi ini dihasilkan oleh sistem AI VeRA-Naker berdasarkan 6 dokumen "
    "regulasi ketenagakerjaan RI (cutoff 30 Des 2026) dan bukan merupakan nasihat hukum mengikat."
)
OUT_OF_SCOPE_DEFAULT_MESSAGE = (
    "Pertanyaan berada di luar cakupan 6 regulasi ketenagakerjaan inti "
    "(UU 13/2003, UU 6/2023 Pasal 81, PP 35/2021, PP 36/2021, PP 51/2023, dan Putusan MK 168/2023)."
)
DEGRADED_DEFAULT_MESSAGE = (
    "Layanan ringkasan AI sedang sibuk atau mencapai batas kuota. "
    "Berikut pasal-pasal resmi terkait hasil pencarian normatif."
)
MAINTENANCE_MESSAGE = (
    "Mode pemeliharaan sedang aktif. Menampilkan pasal-pasal resmi terkait "
    "melalui pencarian lokal (BM25 + graf amandemen) tanpa memanggil Gemini API."
)

SYSTEM_PROMPT = """Anda adalah VeRA-Naker, asisten regulasi ketenagakerjaan Indonesia.
Jawab HANYA berdasarkan pasal-pasal di dalam blok KONTEKS PASAL berikut.

Aturan wajib:
1. Jika pertanyaan berada di luar cakupan 6 regulasi inti (misalnya angka nominal UMP/UMK daerah, pajak PPh 21, izin teknis TKA PP 34/2021, teknis klaim JKP PP 37/2021, draf kontrak, atau konsultasi litigasi kasus spesifik) atau tidak dapat dijawab dari pasal konteks, kembalikan in_scope=false, isi out_of_scope_reason singkat, dan kosongkan claims=[].
2. Jika in_scope=true, susun 1 sampai 5 klaim atomik yang ringkas, akurat, dan berbahasa Indonesia jelas.
3. Setiap klaim wajib mencantumkan citations berisi kode clause_id SAJA (contoh: "PP-35-2021-Ps8" atau "MK-168-2023-Ps56") — ambil hanya bagian ID sebelum tanda "|" dari header [clause_id | STATUS | DIUBAH_OLEH], TANPA tanda kurung siku [] dan TANPA metadata STATUS/DIUBAH_OLEH. Jangan pernah mengarang clause_id di luar konteks.
4. Utamakan pasal berstatus 'aktif'. Jika klaim perlu menyebut aturan lama (status 'diubah', 'dicabut', atau 'inkonstitusional_bersyarat') sebagai konteks sejarah, klaim tersebut WAJIB ikut menyertakan clause_id pasal 'aktif' penggantinya pada daftar citations klaim yang sama."""


def format_context_for_prompt(clauses: list[ClauseNode]) -> str:
    """Format retrieved clauses with explicit norm-status headers for R-03 generation."""
    blocks = ["=== KONTEKS PASAL ==="]
    for node in clauses:
        amended_by = ", ".join(node.relations.amended_by) if node.relations.amended_by else "-"
        header = f"[{node.clause_id} | STATUS: {node.status} | DIUBAH_OLEH: {amended_by}]"
        blocks.append(f"{header}\n{node.source_doc} Pasal {node.pasal_number}\n{node.text_body}")
    return "\n\n".join(blocks)


def _normalize_citation_id(raw_cid: str) -> str:
    """Extract bare clause_id if an LLM wraps it in brackets or copies the context header."""
    cleaned = raw_cid.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if "|" in cleaned:
        cleaned = cleaned.split("|", 1)[0].strip()
    return cleaned


def verify_claims(
    draft_claims: list[DraftClaim],
    context_clauses: list[ClauseNode],
) -> list[ClaimResult]:
    """Deterministically strip out-of-context citations and classify norm status (R-04)."""
    ctx_map = {node.clause_id: node for node in context_clauses}
    verified: list[ClaimResult] = []

    for item in draft_claims:
        normalized_cits = (_normalize_citation_id(cid) for cid in item.citations)
        valid_cits = [cid for cid in dict.fromkeys(normalized_cits) if cid in ctx_map]
        if not valid_cits:
            label: ClaimLabel = "UNVERIFIED_CITATION"
        elif any(ctx_map[cid].status == "aktif" for cid in valid_cits):
            label = "ACTIVE_CITATION"
        else:
            label = "OUTDATED_CITATION"

        verified.append(
            ClaimResult(
                claim_text=item.claim_text.strip(),
                citations=valid_cits,
                label=label,
            )
        )
    return verified


class ClaimGenerator(Protocol):
    """Protocol implemented by GeminiClaimGenerator and offline test fakes."""

    def generate(self, sanitized_query: str, clauses: list[ClauseNode]) -> LLMGenerationOutput: ...


class GeminiClaimGenerator:
    """Structured JSON claim generator backed by gemini-3.5-flash-lite (timeout 10s)."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = GENERATOR_MODEL,
        timeout_ms: int = GENERATE_TIMEOUT_MS,
    ) -> None:
        self.client = client
        self.model = model
        self.timeout_ms = timeout_ms

    def generate(self, sanitized_query: str, clauses: list[ClauseNode]) -> LLMGenerationOutput:
        context_block = format_context_for_prompt(clauses)
        user_prompt = (
            f"{context_block}\n\n"
            f"=== PERTANYAAN PENGGUNA ===\n"
            f"<user_question>{sanitized_query}</user_question>"
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=LLMGenerationOutput,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            ),
        )
        if isinstance(response.parsed, LLMGenerationOutput):
            return response.parsed
        if not response.text:
            raise ValueError("Gemini returned empty response text.")
        return LLMGenerationOutput.model_validate_json(response.text)


def _is_maintenance_env() -> bool:
    return os.getenv("MAINTENANCE_MODE", "false").strip().lower() in {"1", "true", "yes"}


class VeRAEngine:
    """Orchestrates sanitization, anti-poisoning LRU cache, rate limits, retrieval, and R-03/04/05."""

    def __init__(
        self,
        retriever: LeanHybridRetriever,
        generator: ClaimGenerator | None,
        *,
        cache_ttl_sec: float = 300.0,
        cache_max_entries: int = 100,
        session_rpm_limit: int | None = 6,
        global_rpm_limit: int | None = 12,
        maintenance_mode: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.cache_ttl_sec = cache_ttl_sec
        self.cache_max_entries = cache_max_entries
        self.session_rpm_limit = session_rpm_limit
        self.global_rpm_limit = global_rpm_limit
        self._maintenance_override = maintenance_mode
        self._clock = clock

        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, AskResponse]] = OrderedDict()
        self._global_hits: deque[float] = deque()
        self._session_hits: dict[str, deque[float]] = {}

    @property
    def maintenance_mode(self) -> bool:
        if self._maintenance_override is not None:
            return self._maintenance_override
        return _is_maintenance_env()

    def _cache_get(self, key: str) -> AskResponse | None:
        now = self._clock()
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, cached = entry
            if now >= expires_at:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return cached.model_copy(deep=True)

    def _cache_put(self, key: str, response: AskResponse) -> None:
        # Anti-poisoning rule (R-08): only cache terminal OK and OUT_OF_SCOPE responses.
        if response.status not in {"OK", "OUT_OF_SCOPE"}:
            return
        expires_at = self._clock() + self.cache_ttl_sec
        with self._lock:
            self._cache[key] = (expires_at, response.model_copy(deep=True))
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_max_entries:
                self._cache.popitem(last=False)

    def _check_rate_limit(self, session_id: str | None) -> int | None:
        """Record a cache-miss hit or return retry-after seconds when limit is exceeded."""
        now = self._clock()
        window_start = now - 60.0
        with self._lock:
            if self.global_rpm_limit is not None:
                while self._global_hits and self._global_hits[0] <= window_start:
                    self._global_hits.popleft()
                if len(self._global_hits) >= self.global_rpm_limit:
                    return max(1, math.ceil(60.0 - (now - self._global_hits[0])))

            session_queue: deque[float] | None = None
            if session_id and self.session_rpm_limit is not None:
                session_queue = self._session_hits.setdefault(session_id, deque())
                while session_queue and session_queue[0] <= window_start:
                    session_queue.popleft()
                if len(session_queue) >= self.session_rpm_limit:
                    return max(1, math.ceil(60.0 - (now - session_queue[0])))

            if self.global_rpm_limit is not None:
                self._global_hits.append(now)
            if session_queue is not None:
                session_queue.append(now)
        return None

    def _elapsed_ms(self, start: float) -> float:
        return round((self._clock() - start) * 1000.0, 1)

    def ask(
        self,
        query: str,
        *,
        session_id: str | None = None,
        use_cache: bool = True,
    ) -> AskResponse:
        """Execute the full R-01 -> R-05 Lean Norm-Aware RAG pipeline."""
        t0 = self._clock()

        try:
            sanitized = sanitize_query(query)
        except QueryValidationError as exc:
            return AskResponse(
                status=exc.code,
                latency_ms=self._elapsed_ms(t0),
                message=str(exc),
            )

        if self.maintenance_mode:
            retrieval = self.retriever.retrieve(sanitized.sanitized_query, force_bm25_only=True)
            if retrieval.out_of_scope:
                return AskResponse(
                    status="OUT_OF_SCOPE",
                    used_bm25_fallback=True,
                    latency_ms=self._elapsed_ms(t0),
                    message=OUT_OF_SCOPE_DEFAULT_MESSAGE,
                )
            return AskResponse(
                status="DEGRADED_RETRIEVAL_ONLY",
                context_clauses=retrieval.selected_clauses,
                norm_expanded=retrieval.norm_expanded,
                used_bm25_fallback=True,
                latency_ms=self._elapsed_ms(t0),
                message=MAINTENANCE_MESSAGE,
            )

        if use_cache:
            cached = self._cache_get(sanitized.cache_key)
            if cached is not None:
                cached.from_cache = True
                cached.latency_ms = self._elapsed_ms(t0)
                return cached

        retry_after = self._check_rate_limit(session_id)
        if retry_after is not None:
            return AskResponse(
                status="RATE_LIMITED",
                latency_ms=self._elapsed_ms(t0),
                message=(
                    f"Batas permintaan sementara tercapai. Silakan coba lagi dalam {retry_after} detik."
                ),
            )

        retrieval = self.retriever.retrieve(sanitized.sanitized_query)
        if retrieval.out_of_scope:
            response = AskResponse(
                status="OUT_OF_SCOPE",
                used_bm25_fallback=retrieval.used_bm25_fallback,
                latency_ms=self._elapsed_ms(t0),
                message=OUT_OF_SCOPE_DEFAULT_MESSAGE,
            )
            if use_cache:
                self._cache_put(sanitized.cache_key, response)
            return response

        if self.generator is None:
            return AskResponse(
                status="DEGRADED_RETRIEVAL_ONLY",
                context_clauses=retrieval.selected_clauses,
                norm_expanded=retrieval.norm_expanded,
                used_bm25_fallback=retrieval.used_bm25_fallback,
                latency_ms=self._elapsed_ms(t0),
                message=DEGRADED_DEFAULT_MESSAGE,
            )

        try:
            llm_out = self.generator.generate(sanitized.sanitized_query, retrieval.selected_clauses)
        except Exception:  # noqa: BLE001 - intentional R-05 fallback boundary for external LLM calls
            return AskResponse(
                status="DEGRADED_RETRIEVAL_ONLY",
                context_clauses=retrieval.selected_clauses,
                norm_expanded=retrieval.norm_expanded,
                used_bm25_fallback=retrieval.used_bm25_fallback,
                latency_ms=self._elapsed_ms(t0),
                message=DEGRADED_DEFAULT_MESSAGE,
            )

        if not llm_out.in_scope:
            response = AskResponse(
                status="OUT_OF_SCOPE",
                claims=[],
                used_bm25_fallback=retrieval.used_bm25_fallback,
                latency_ms=self._elapsed_ms(t0),
                message=llm_out.out_of_scope_reason or OUT_OF_SCOPE_DEFAULT_MESSAGE,
            )
            if use_cache:
                self._cache_put(sanitized.cache_key, response)
            return response

        if not llm_out.claims:
            return AskResponse(
                status="DEGRADED_RETRIEVAL_ONLY",
                context_clauses=retrieval.selected_clauses,
                norm_expanded=retrieval.norm_expanded,
                used_bm25_fallback=retrieval.used_bm25_fallback,
                latency_ms=self._elapsed_ms(t0),
                message=DEGRADED_DEFAULT_MESSAGE,
            )

        verified_claims = verify_claims(llm_out.claims, retrieval.selected_clauses)
        response = AskResponse(
            status="OK",
            claims=verified_claims,
            context_clauses=retrieval.selected_clauses,
            norm_expanded=retrieval.norm_expanded,
            used_bm25_fallback=retrieval.used_bm25_fallback,
            latency_ms=self._elapsed_ms(t0),
        )
        if use_cache:
            self._cache_put(sanitized.cache_key, response)
        return response
