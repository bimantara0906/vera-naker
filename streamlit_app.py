"""Streamlit two-column UI for VeRA-Naker (PRD v4.1 R-06, R-07, R-08, R-09, R-10)."""

from __future__ import annotations

import html
import os
import sys
import uuid
from pathlib import Path
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv
from google import genai

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vera_naker.engine import (
    LEGAL_DISCLAIMER,
    GeminiClaimGenerator,
    VeRAEngine,
)
from vera_naker.retriever import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    GeminiQueryEmbedder,
    LeanHybridRetriever,
)
from vera_naker.schema import AskResponse, ClaimLabel, ClauseNode, ClauseStatus

load_dotenv(ROOT_DIR / ".env")

CORPUS_PATH = ROOT_DIR / DEFAULT_CORPUS_PATH
EMBEDDINGS_PATH = ROOT_DIR / DEFAULT_EMBEDDINGS_PATH

CORE_REGULATIONS: tuple[str, ...] = (
    "UU No. 13 Tahun 2003 (Ketenagakerjaan)",
    "UU No. 6 Tahun 2023 (Cipta Kerja — Bab IV Bagian Kedua Pasal 81)",
    "PP No. 35 Tahun 2021 (PKWT, Alih Daya, Waktu Kerja & Istirahat, PHK)",
    "PP No. 36 Tahun 2021 (Pengupahan)",
    "PP No. 51 Tahun 2023 (Perubahan PP No. 36 Tahun 2021)",
    "Putusan MK No. 168/PUU-XXI/2023 (21 norma pemaknaan ulang)",
)

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Berapa batas maksimal jangka waktu PKWT beserta perpanjangannya setelah Putusan MK 168/2023?",
    "Apakah besaran uang pesangon pada Pasal 156 ayat (2) bersifat batas minimal setelah Putusan MK 168/2023?",
    "Berapa lama batas maksimal waktu kerja lembur per hari dan per minggu menurut PP 35 Tahun 2021?",
    "Apakah upah minimum sektoral masih dihapus setelah Putusan MK No. 168/PUU-XXI/2023?",
)

PRIVACY_NOTICE = (
    "Jangan masukkan nama lengkap atau data rahasia perusahaan. "
    "Pertanyaan diproses melalui Google Gemini API (Free Tier)."
)

VERIFIER_EXPLANATION = (
    "Badge memeriksa keberadaan ID sitasi di konteks dan status keberlakuan pasal rujukan "
    "(bukan verifikasi hukum/semantik isi kalimat). Cocokkan angka dan bunyi aturan dengan "
    "teks pasal resmi di panel Bukti Pasal."
)


class BadgeStyle(TypedDict):
    icon: str
    label: str
    text: str
    bg: str
    fg: str
    border: str


CLAIM_BADGES: dict[ClaimLabel, BadgeStyle] = {
    "ACTIVE_CITATION": {
        "icon": "✓",
        "label": "Mengutip Pasal Aktif",
        "text": "[✓ Mengutip Pasal Aktif]",
        "bg": "#DCFCE7",
        "fg": "#14532D",
        "border": "#15803D",
    },
    "UNVERIFIED_CITATION": {
        "icon": "⚠",
        "label": "Tanpa Sitasi Konteks Valid",
        "text": "[⚠ Tanpa Sitasi Konteks Valid]",
        "bg": "#FEF9C3",
        "fg": "#713F12",
        "border": "#A16207",
    },
    "OUTDATED_CITATION": {
        "icon": "✕",
        "label": "Mengutip Pasal Lama/Dicabut",
        "text": "[✕ Mengutip Pasal Lama/Dicabut]",
        "bg": "#FEE2E2",
        "fg": "#7F1D1D",
        "border": "#B91C1C",
    },
}

CLAUSE_STATUS_BADGES: dict[ClauseStatus, BadgeStyle] = {
    "aktif": {
        "icon": "✓",
        "label": "Aktif",
        "text": "✓ Aktif",
        "bg": "#DCFCE7",
        "fg": "#14532D",
        "border": "#15803D",
    },
    "diubah": {
        "icon": "↻",
        "label": "Diubah",
        "text": "↻ Diubah",
        "bg": "#FEF3C7",
        "fg": "#78350F",
        "border": "#B45309",
    },
    "inkonstitusional_bersyarat": {
        "icon": "⚠",
        "label": "Inkonstitusional Bersyarat",
        "text": "⚠ Inkonstitusional Bersyarat",
        "bg": "#FFEDD5",
        "fg": "#7C2D12",
        "border": "#C2410C",
    },
    "dicabut": {
        "icon": "✕",
        "label": "Dicabut",
        "text": "✕ Dicabut",
        "bg": "#FEE2E2",
        "fg": "#7F1D1D",
        "border": "#B91C1C",
    },
}

_APP_CSS = """
<style>
.vera-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    line-height: 1.3;
    border: 1px solid transparent;
    margin-bottom: 0.35rem;
}
.vera-cit-chip {
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    padding: 0.12rem 0.45rem;
    margin: 0.25rem 0.3rem 0 0;
    border-radius: 0.3rem;
    border: 1px solid rgba(100, 116, 139, 0.45);
    background-color: rgba(148, 163, 184, 0.12);
    word-break: break-word;
}
.vera-claim-text {
    margin: 0.2rem 0 0.35rem 0;
    line-height: 1.55;
}
.vera-clause-body {
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 0.9rem;
    line-height: 1.55;
    padding: 0.6rem 0.75rem;
    border-radius: 0.4rem;
    border: 1px solid rgba(100, 116, 139, 0.3);
    background-color: rgba(148, 163, 184, 0.08);
    margin-top: 0.45rem;
}
.vera-disclaimer-banner {
    padding: 0.65rem 0.85rem;
    border-radius: 0.45rem;
    border-left: 4px solid #0F766E;
    background-color: rgba(15, 118, 110, 0.1);
    font-size: 0.88rem;
    line-height: 1.45;
    margin: 0.35rem 0 0.75rem 0;
}
.vera-meta-line {
    font-size: 0.82rem;
    opacity: 0.82;
    margin-bottom: 0.55rem;
}
</style>
"""


def read_config_value(key: str, default: str = "") -> str:
    """Read a non-empty config value from environment first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:  # noqa: BLE001 - secrets.toml is absent in local runs
        return default
    return default


def is_maintenance_mode() -> bool:
    """Return True when MAINTENANCE_MODE is enabled via env or Streamlit secrets."""
    return read_config_value("MAINTENANCE_MODE", "false").lower() in {"1", "true", "yes"}


def build_engine() -> VeRAEngine:
    """Construct the VeRAEngine with graceful degradation when GEMINI_API_KEY is missing."""
    api_key = read_config_value("GEMINI_API_KEY")
    if api_key:
        client = genai.Client(api_key=api_key)
        query_embedder: GeminiQueryEmbedder | None = GeminiQueryEmbedder(client)
        generator: GeminiClaimGenerator | None = GeminiClaimGenerator(client)
    else:
        query_embedder = None
        generator = None

    retriever = LeanHybridRetriever.from_artifacts(
        corpus_path=CORPUS_PATH,
        embeddings_path=EMBEDDINGS_PATH,
        query_embedder=query_embedder,
    )
    return VeRAEngine(
        retriever=retriever,
        generator=generator,
        cache_ttl_sec=300.0,
        cache_max_entries=100,
        session_rpm_limit=6,
        global_rpm_limit=12,
        maintenance_mode=is_maintenance_mode(),
    )


@st.cache_resource(show_spinner=False)
def get_engine() -> VeRAEngine:
    """Load corpus, embeddings, and shared anti-poisoning cache once per server process."""
    return build_engine()


def get_claim_badge(label: ClaimLabel) -> BadgeStyle:
    """Return high-contrast badge metadata for a verified claim label."""
    return CLAIM_BADGES[label]


def get_clause_status_badge(status: ClauseStatus) -> BadgeStyle:
    """Return high-contrast badge metadata for a regulatory clause status."""
    return CLAUSE_STATUS_BADGES[status]


def should_show_copy_block(response: AskResponse) -> bool:
    """Copyable text block is shown only for OK and DEGRADED_RETRIEVAL_ONLY (R-06)."""
    return response.status in {"OK", "DEGRADED_RETRIEVAL_ONLY"}


def build_copyable_text(query: str, response: AskResponse) -> str:
    """Format copyable plain text that strictly ends with LEGAL_DISCLAIMER."""
    lines = [f"Pertanyaan: {query.strip()}", ""]

    if response.status == "OK":
        lines.append("Jawaban VeRA-Naker:")
        for idx, claim in enumerate(response.claims, start=1):
            badge = get_claim_badge(claim.label)
            cit_str = (
                " ".join(f"[{cid}]" for cid in claim.citations)
                if claim.citations
                else "[tanpa sitasi valid]"
            )
            lines.append(f"{idx}. {badge['text']} {claim.claim_text} {cit_str}")
    else:
        if response.message:
            lines.append(response.message.strip())
            lines.append("")
        lines.append("Pasal terkait:")
        for clause in response.context_clauses:
            badge = get_clause_status_badge(clause.status)
            lines.append(
                f"- [{clause.clause_id}] {clause.source_doc} Pasal {clause.pasal_number} "
                f"({badge['label']})"
            )

    lines.extend(["", LEGAL_DISCLAIMER])
    return "\n".join(lines)


def format_clause_expander_title(clause: ClauseNode) -> str:
    """Build a scannable expander header showing status, doc, pasal, and clause ID."""
    badge = get_clause_status_badge(clause.status)
    return (
        f"{badge['icon']} {badge['label']} · {clause.source_doc} "
        f"Pasal {clause.pasal_number} ({clause.clause_id})"
    )


def _render_badge_html(badge: BadgeStyle, *, label_text: str) -> str:
    safe_text = html.escape(label_text)
    return (
        f'<span class="vera-badge" style="background-color:{badge["bg"]};'
        f'color:{badge["fg"]};border-color:{badge["border"]};">{safe_text}</span>'
    )


def _init_session_state() -> None:
    defaults: dict[str, object] = {
        "session_id": uuid.uuid4().hex,
        "query_input": "",
        "pending_query": None,
        "is_loading": False,
        "last_query": None,
        "last_response": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _handle_example(question: str) -> None:
    st.session_state["query_input"] = question
    st.session_state["pending_query"] = question
    st.session_state["is_loading"] = True


def _handle_submit() -> None:
    st.session_state["pending_query"] = str(st.session_state.get("query_input", ""))
    st.session_state["is_loading"] = True


def _format_response_meta(response: AskResponse) -> str:
    parts = [f"Waktu proses: {response.latency_ms:.0f} ms"]
    parts.append("Sumber: Cache 5 menit" if response.from_cache else "Sumber: Permintaan langsung")
    if response.norm_expanded:
        parts.append("Graf amandemen: Diperluas")
    if response.used_bm25_fallback:
        parts.append("Mode pencarian: BM25 lokal")
    return " · ".join(parts)


def _render_left_column(query: str, response: AskResponse) -> None:
    st.subheader("Jawaban & Status Sitasi")
    st.markdown(
        f'<div class="vera-meta-line">{html.escape(_format_response_meta(response))}</div>',
        unsafe_allow_html=True,
    )

    if response.status == "OK":
        st.caption(VERIFIER_EXPLANATION)
        for claim in response.claims:
            badge = get_claim_badge(claim.label)
            chips_html = "".join(
                f'<span class="vera-cit-chip">[{html.escape(cid)}]</span>'
                for cid in claim.citations
            )
            with st.container(border=True):
                st.markdown(
                    _render_badge_html(badge, label_text=badge["text"]),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<p class="vera-claim-text">{html.escape(claim.claim_text)}</p>',
                    unsafe_allow_html=True,
                )
                if chips_html:
                    st.markdown(chips_html, unsafe_allow_html=True)
                else:
                    st.caption("Tidak ada clause_id valid dari konteks pasal pada klaim ini.")
    elif response.status == "DEGRADED_RETRIEVAL_ONLY":
        st.warning(response.message or "Menampilkan pasal hasil pencarian normatif.")
        if response.context_clauses:
            st.markdown("**Ringkasan pasal yang ditemukan:**")
            for clause in response.context_clauses:
                badge = get_clause_status_badge(clause.status)
                st.markdown(
                    f"- `{clause.clause_id}` — {clause.source_doc} Pasal {clause.pasal_number} "
                    f"({badge['icon']} {badge['label']})"
                )
    elif response.status == "OUT_OF_SCOPE":
        st.info(response.message or "Pertanyaan berada di luar cakupan 6 regulasi inti.")
    elif response.status == "RATE_LIMITED":
        st.warning(response.message or "Batas permintaan sementara tercapai.")
    else:
        st.error(response.message or "Input pertanyaan tidak valid.")

    if should_show_copy_block(response):
        st.markdown("**Salin Jawaban (dengan Disclaimer Wajib)**")
        st.code(build_copyable_text(query, response), language=None, wrap_lines=True)


def _render_right_column(response: AskResponse) -> None:
    st.subheader(f"Bukti Pasal Resmi ({len(response.context_clauses)})")
    if not response.context_clauses:
        st.caption("Belum ada pasal konteks untuk pertanyaan ini.")
        return

    for idx, clause in enumerate(response.context_clauses):
        badge = get_clause_status_badge(clause.status)
        title = format_clause_expander_title(clause)
        with st.expander(title, expanded=(idx == 0)):
            st.markdown(
                f"{_render_badge_html(badge, label_text=badge['text'])} "
                f"&nbsp;<code>{html.escape(clause.clause_id)}</code>"
                f" · Berlaku: {html.escape(clause.effective_date.isoformat())}",
                unsafe_allow_html=True,
            )
            amends_text = ", ".join(clause.relations.amends) if clause.relations.amends else "-"
            amended_by_text = (
                ", ".join(clause.relations.amended_by) if clause.relations.amended_by else "-"
            )
            st.caption(f"Mengubah (amends): {amends_text}")
            st.caption(f"Diubah oleh (amended_by): {amended_by_text}")
            if clause.relations.references:
                st.caption(f"Rujukan (references): {', '.join(clause.relations.references)}")
            st.markdown(
                f'<div class="vera-clause-body">{html.escape(clause.text_body)}</div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    """Render the VeRA-Naker Streamlit application."""
    st.set_page_config(page_title="VeRA-Naker", page_icon="§", layout="wide")
    st.markdown(_APP_CSS, unsafe_allow_html=True)
    _init_session_state()

    engine = get_engine()
    is_loading = bool(st.session_state["is_loading"])

    st.title("VeRA-Naker")
    st.caption(
        "Verifiable Regulatory Assistant untuk Ketenagakerjaan Indonesia "
        "(Lean Norm-Aware Hybrid RAG · Cutoff: 30 Desember 2026)"
    )
    st.markdown(
        f'<div class="vera-disclaimer-banner">{html.escape(LEGAL_DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )

    if engine.maintenance_mode:
        st.warning(
            "Mode pemeliharaan aktif: pencarian berjalan lokal menggunakan BM25 + graf amandemen "
            "tanpa memanggil Gemini API."
        )

    with st.expander("Cakupan 6 Regulasi Inti (458 Node · Cutoff 30 Des 2026)", expanded=False):
        for reg in CORE_REGULATIONS:
            st.markdown(f"- {reg}")

    st.markdown("**Contoh pertanyaan:**")
    ex_col1, ex_col2 = st.columns(2)
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        target_col = ex_col1 if idx % 2 == 0 else ex_col2
        target_col.button(
            question,
            key=f"example_btn_{idx}",
            on_click=_handle_example,
            args=(question,),
            disabled=is_loading,
            use_container_width=True,
        )

    st.text_area(
        "Pertanyaan hukum ketenagakerjaan",
        key="query_input",
        height=105,
        placeholder="Contoh: Berapa lama batas maksimal waktu kerja lembur menurut PP 35/2021?",
        disabled=is_loading,
    )
    st.caption(PRIVACY_NOTICE)

    st.button(
        "Verifikasi & Jawab",
        key="submit_btn",
        type="primary",
        on_click=_handle_submit,
        disabled=is_loading,
    )

    pending_query = st.session_state.get("pending_query")
    if is_loading and pending_query is not None:
        try:
            with st.spinner("Menelusuri pasal aktif & memverifikasi sitasi..."):
                response = engine.ask(
                    str(pending_query),
                    session_id=str(st.session_state["session_id"]),
                )
            st.session_state["last_query"] = str(pending_query)
            st.session_state["last_response"] = response
        finally:
            st.session_state["is_loading"] = False
            st.session_state["pending_query"] = None
        st.rerun()

    last_response = st.session_state.get("last_response")
    if isinstance(last_response, AskResponse):
        st.divider()
        left_col, right_col = st.columns([1.15, 1.0], gap="large")
        with left_col:
            _render_left_column(str(st.session_state.get("last_query", "")), last_response)
        with right_col:
            _render_right_column(last_response)


if __name__ == "__main__":
    main()
