"""Deterministic PDF-to-JSON norm-graph extractor for VeRA-Naker's 6 core regulations.

Usage:
    PYTHONPATH=src python scripts/extract_corpus.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from pathlib import Path

from pypdf import PdfReader

from vera_naker.graph_validator import validate_corpus_graph
from vera_naker.schema import ClauseNode, ClauseRelations

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "corpus_ketenagakerjaan_6docs_v1.json"

# Conservative word-count ceiling (~1,200 bge-m3 tokens ~= ~750-850 Indonesian words).
MAX_WORDS_PER_NODE = 750

# Clean Indonesian Lembaran Negara headers, footers, catchwords, and light OCR noise.
_HEADER_FOOTER_PATTERNS = (
    re.compile(r"(?im)^\s*(?:SALIN\s*AN|PRES[Il1\]][A-Z0-9\s]{2,25}\s+INDONESIA)\s*$"),
    re.compile(r"(?im)^\s*[PF]RES[Il1\]DE]{1,5}[NSY]{0,3}\s*$"),
    re.compile(
        r"(?im)^\s*(?:[RB]?E?P[UV1L][EB1J]?L[Il1][K\}\(]|PUBLIK|PUELIK)\s+[IT1]?NDONES[\w\]&\{]{0,5}\s*$"
    ),
    re.compile(r"(?im)^\s*SK\s+No\s+[\dA-Za-z]+\s*[A-Z]?\s*$"),
    re.compile(r"(?m)^\s*[-–—]\s*[sStT]?\d{1,4}\s*[-–—]?\s*$"),
    re.compile(r"(?m)^\s*\d{1,4}\s*$"),
    re.compile(r"(?m)^.*\.\s+\.\s+\.\s*$"),  # Lembaran Negara page-break catchwords
)


def _clean_ocr_text(
    text: str,
    *,
    fix_pp51_letters: bool = False,
    fix_uu6_letters: bool = False,
) -> str:
    text = unicodedata.normalize("NFKC", text)
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if any(pat.match(line) for pat in _HEADER_FOOTER_PATTERNS):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    # Safe deterministic OCR fixes observed in JDIH PDFs
    text = re.sub(r"\bPasa[1lI]\b", "Pasal", text)
    text = re.sub(r"\bPasal(\d+[A-Z]?)\b", r"Pasal \g<1>", text)
    text = re.sub(r"\bPasal\s+l(\d+)l\b", r"Pasal 1\g<1>1", text)
    text = re.sub(r"\bPasal\s+l(\d+)\b", r"Pasal 1\g<1>", text)
    text = re.sub(r"\bPasal\s+(\d+)l\b", r"Pasal \g<1>1", text)
    text = re.sub(r"\((\d+)[1lI]\b(?=\s)", r"(\g<1>)", text)
    text = re.sub(r"\([lI]\)", "(1)", text)
    text = re.sub(r"\bflagian\b", "Bagian", text, flags=re.IGNORECASE)

    if fix_pp51_letters:
        # In PP 51/2023 OCR, "26B" was misread as "268"/"26E}" and "34B" as "348".
        text = re.sub(r"\bPasal\s+26E\}", "Pasal 26B", text)
        text = re.sub(r"\bPasal\s+268\b", "Pasal 26B", text)
        text = re.sub(r"\bPasal\s+348\b", "Pasal 34B", text)

    if fix_uu6_letters:
        # In UU 6/2023 Pasal 81 OCR, "Pasal 61A" was misread as "Pasal 614".
        text = re.sub(r"\bPasal\s+614\b", "Pasal 61A", text)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pages(
    pdf_path: Path,
    start_page: int,
    end_page: int,
    *,
    fix_pp51: bool = False,
    fix_uu6: bool = False,
) -> str:
    """Read 1-indexed inclusive page range from a PDF and normalize text."""
    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    chunks = []
    for p in range(start_page, min(end_page, total) + 1):
        chunks.append(reader.pages[p - 1].extract_text() or "")
    return _clean_ocr_text("\n".join(chunks), fix_pp51_letters=fix_pp51, fix_uu6_letters=fix_uu6)


def _assign_cluster(source_doc: str, pasal_num: str) -> str:
    """Assign a coarse semantic norm_cluster_id for anti-leakage group splitting."""
    if "35 Tahun 2021" in source_doc:
        num = int(re.match(r"\d+", pasal_num).group(0))
        if num <= 17:
            return "pkwt"
        if num <= 20:
            return "alih_daya"
        if num <= 35:
            return "waktu_kerja_istirahat"
        if num <= 60:
            return "phk_pesangon"
        return "ketentuan_umum_peralihan"

    if "36 Tahun 2021" in source_doc or "51 Tahun 2023" in source_doc:
        return "pengupahan"

    # UU 13/2003, UU 6/2023 Pasal 81, and MK 168/2023 share UU 13/2003 numbering.
    num = int(re.match(r"\d+", pasal_num).group(0))
    if num <= 8:
        return "ketentuan_umum_peralihan"
    if num <= 41:
        return "pelatihan_penempatan"
    if num <= 49:
        return "tka"
    if num <= 63:
        return "pkwt"
    if num <= 66:
        return "alih_daya"
    if num <= 87:
        return "waktu_kerja_istirahat"
    if num <= 98:
        return "pengupahan"
    if num <= 149:
        return "hubungan_industrial"
    if num <= 172:
        return "phk_pesangon"
    return "pembinaan_pengawasan_sanksi"


def _parse_penjelasan_map(text: str) -> dict[str, str]:
    """Extract Pasal -> explanation mapping, omitting trivial 'Cukup jelas.' entries."""
    m = re.search(r"PASAL\s+DEMI\s+PASAL", text, flags=re.IGNORECASE)
    body = text[m.end() :] if m else text
    matches = list(re.finditer(r"(?m)^\s*Pasal\s+(\d+[A-Z]?)\s*$", body))
    result: dict[str, str] = {}
    for idx, match in enumerate(matches):
        pnum = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        chunk = re.sub(r"(?m)^\s*Angka\s+\d+.*$", "", chunk).strip()
        if chunk and not re.fullmatch(r"Cukup\s+jelas\.?", chunk, flags=re.IGNORECASE):
            result[pnum] = chunk
    return result


def _split_standard_pasals(
    batang_tubuh: str,
    penjelasan_map: dict[str, str],
    prefix: str,
    source_doc: str,
    effective_date: date,
) -> list[ClauseNode]:
    """Parse standard sequential Pasal 1..N regulations (UU 13/2003, PP 35/2021, PP 36/2021)."""
    first = re.search(r"(?m)^\s*Pasal\s+1\s*$", batang_tubuh)
    body = batang_tubuh[first.start() :] if first else batang_tubuh
    closing = re.search(r"(?m)^\s*Agar\s+setiap\s+orang\s+mengetahuinya", body, flags=re.IGNORECASE)
    if closing:
        body = body[: closing.start()]

    matches = list(re.finditer(r"(?m)^\s*Pasal\s+(\d+[A-Z]?)\s*$", body))
    # Keep the longest cleaned chunk per Pasal so page-bottom catchwords never shadow real bodies.
    best_chunks: dict[str, str] = {}
    order: list[str] = []
    for idx, match in enumerate(matches):
        pnum = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        chunk = re.sub(
            r"(?ms)\n(?:BAB\s+[IVXLC]+|Bagian\s+Ke\w+|Paragraf\s+\d+).*$",
            "",
            chunk,
        ).strip()
        if not chunk:
            continue
        if pnum not in best_chunks:
            order.append(pnum)
            best_chunks[pnum] = chunk
        elif len(chunk) > len(best_chunks[pnum]):
            best_chunks[pnum] = chunk

    nodes: list[ClauseNode] = []
    for pnum in order:
        chunk = best_chunks[pnum]
        full_text = f"Pasal {pnum}\n{chunk}"
        if pnum in penjelasan_map:
            full_text = f"{full_text}\n\n[Penjelasan Pasal {pnum}]\n{penjelasan_map[pnum]}"

        nodes.append(
            ClauseNode(
                clause_id=f"{prefix}-Ps{pnum}",
                source_doc=source_doc,
                pasal_number=pnum,
                norm_cluster_id=_assign_cluster(source_doc, pnum),
                status="aktif",
                effective_date=effective_date,
                text_body=full_text,
                relations=ClauseRelations(),
            )
        )
    return nodes


def _parse_amendment_doc(
    batang_tubuh: str,
    penjelasan_map: dict[str, str],
    prefix: str,
    target_prefix: str,
    source_doc: str,
    effective_date: date,
) -> tuple[list[ClauseNode], dict[str, str]]:
    """Parse omnibus/amendment Pasal items (UU 6/2023 Pasal 81 & PP 51/2023 Pasal I)."""
    nodes: list[ClauseNode] = []
    target_status_map: dict[str, str] = {}
    seen_pnums: set[str] = set()

    # 1. Explicit repealed Pasals ("Pasal <N> dihapus.")
    for m in re.finditer(
        r"(?m)^\s*(?:\d{1,2}\.\s+)?Pasal\s+(\d+[A-Z]?)\s+dihapus\.?\s*$",
        batang_tubuh,
    ):
        pnum = m.group(1)
        if pnum in seen_pnums:
            continue
        seen_pnums.add(pnum)
        cid = f"{prefix}-Ps{pnum}"
        target_cid = f"{target_prefix}-Ps{pnum}"
        target_status_map[target_cid] = "dicabut"
        nodes.append(
            ClauseNode(
                clause_id=cid,
                source_doc=source_doc,
                pasal_number=pnum,
                norm_cluster_id=_assign_cluster(source_doc, pnum),
                status="aktif",
                effective_date=effective_date,
                text_body=f"Pasal {pnum} dihapus berdasarkan {source_doc}.",
                relations=ClauseRelations(),
            )
        )

    # 2. Standalone amended / newly inserted Pasal blocks (prefer longest chunk per Pasal)
    matches = list(re.finditer(r"(?m)^\s*Pasal\s+(\d+[A-Z]?)\s*$", batang_tubuh))
    best_chunks: dict[str, str] = {}
    order: list[str] = []
    for idx, match in enumerate(matches):
        pnum = match.group(1)
        if pnum in seen_pnums:
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(batang_tubuh)
        chunk = batang_tubuh[start:end].strip()

        chunk = re.sub(
            r"(?ms)\n\d{1,2}\.\s+(?:Ketentuan|Pasal|Di\s+antara|Diantara|Judul|BAB).*$",
            "",
            chunk,
        ).strip()
        chunk = re.sub(r"(?ms)\n(?:Pasal\s+II\b|Agar\s+setiap\s+orang).*$", "", chunk).strip()
        if not chunk:
            continue
        if pnum not in best_chunks:
            order.append(pnum)
            best_chunks[pnum] = chunk
        elif len(chunk) > len(best_chunks[pnum]):
            best_chunks[pnum] = chunk

    for pnum in order:
        seen_pnums.add(pnum)
        chunk = best_chunks[pnum]
        full_text = f"Pasal {pnum}\n{chunk}"
        if pnum in penjelasan_map:
            full_text = f"{full_text}\n\n[Penjelasan Pasal {pnum}]\n{penjelasan_map[pnum]}"

        cid = f"{prefix}-Ps{pnum}"
        target_cid = f"{target_prefix}-Ps{pnum}"
        target_status_map[target_cid] = "diubah"
        nodes.append(
            ClauseNode(
                clause_id=cid,
                source_doc=source_doc,
                pasal_number=pnum,
                norm_cluster_id=_assign_cluster(source_doc, pnum),
                status="aktif",
                effective_date=effective_date,
                text_body=full_text,
                relations=ClauseRelations(),
            )
        )

    return nodes, target_status_map


# Explicit mapping of all 21 substantive amar points (Amar 2..22) in Putusan MK 168/PUU-XXI/2023.
_MK_AMAR_SPECS: list[tuple[int, str, str, str]] = [
    (2, "MK-168-2023-Ps42-Ayat1", "42", "UU-6-2023-Ps81-Ps42"),
    (3, "MK-168-2023-Ps42-Ayat4", "42", "UU-6-2023-Ps81-Ps42"),
    (4, "MK-168-2023-Ps56", "56", "UU-6-2023-Ps81-Ps56"),
    (5, "MK-168-2023-Ps57", "57", "UU-6-2023-Ps81-Ps57"),
    (6, "MK-168-2023-Ps64", "64", "UU-6-2023-Ps81-Ps64"),
    (7, "MK-168-2023-Ps79-Ayat2b", "79", "UU-6-2023-Ps81-Ps79"),
    (8, "MK-168-2023-Ps79-Ayat5", "79", "UU-6-2023-Ps81-Ps79"),
    (9, "MK-168-2023-Ps88-Ayat1", "88", "UU-6-2023-Ps81-Ps88"),
    (10, "MK-168-2023-Ps88-Ayat2", "88", "UU-6-2023-Ps81-Ps88"),
    (11, "MK-168-2023-Ps88-Ayat3b", "88", "UU-6-2023-Ps81-Ps88"),
    (12, "MK-168-2023-Ps88C", "88C", "UU-6-2023-Ps81-Ps88C"),
    (13, "MK-168-2023-Ps88D", "88D", "UU-6-2023-Ps81-Ps88D"),
    (14, "MK-168-2023-Ps88F", "88F", "UU-6-2023-Ps81-Ps88F"),
    (15, "MK-168-2023-Ps90A", "90A", "UU-6-2023-Ps81-Ps90A"),
    (16, "MK-168-2023-Ps92", "92", "UU-6-2023-Ps81-Ps92"),
    (17, "MK-168-2023-Ps95", "95", "UU-6-2023-Ps81-Ps95"),
    (18, "MK-168-2023-Ps98", "98", "UU-6-2023-Ps81-Ps98"),
    (19, "MK-168-2023-Ps151-Ayat3", "151", "UU-6-2023-Ps81-Ps151"),
    (20, "MK-168-2023-Ps151-Ayat4", "151", "UU-6-2023-Ps81-Ps151"),
    (21, "MK-168-2023-Ps157A", "157A", "UU-6-2023-Ps81-Ps157A"),
    (22, "MK-168-2023-Ps156", "156", "UU-6-2023-Ps81-Ps156"),
]


def _parse_mk_168_amar(amar_text: str) -> list[tuple[ClauseNode, str]]:
    """Extract the 21 substantive amar norms (Amar 2..22) from Putusan MK 168/PUU-XXI/2023."""
    start_m = re.search(r"Mengadili\s*:", amar_text, flags=re.IGNORECASE)
    body = amar_text[start_m.end() :] if start_m else amar_text
    item_matches = list(
        re.finditer(
            r"(?m)^\s*(\d{1,2})\.\s+(?=(?:Mengabulkan|Menyatakan|Memerintahkan|Menolak))",
            body,
        )
    )
    by_num: dict[int, str] = {}
    for idx, match in enumerate(item_matches):
        num = int(match.group(1))
        end = item_matches[idx + 1].start() if idx + 1 < len(item_matches) else len(body)
        chunk = " ".join(body[match.start() : end].split())
        by_num[num] = chunk

    results: list[tuple[ClauseNode, str]] = []
    source_doc = "Putusan MK No. 168/PUU-XXI/2023"
    for amar_num, cid, pnum, target_cid in _MK_AMAR_SPECS:
        if amar_num not in by_num:
            raise RuntimeError(f"Amar {amar_num} ({cid}) not found in Putusan MK PDF.")
        node = ClauseNode(
            clause_id=cid,
            source_doc=source_doc,
            pasal_number=pnum,
            norm_cluster_id=_assign_cluster(source_doc, pnum),
            status="aktif",
            effective_date=date(2024, 10, 31),
            text_body=(
                f"Amar Putusan MK No. 168/PUU-XXI/2023 Poin {amar_num} "
                f"(Pasal {pnum}):\n{by_num[amar_num]}"
            ),
            relations=ClauseRelations(),
        )
        results.append((node, target_cid))
    return results


def _split_oversized_node(node: ClauseNode, max_words: int = MAX_WORDS_PER_NODE) -> list[ClauseNode]:
    """Split any non-omnibus node exceeding max_words while preserving header and symmetry."""
    if len(node.text_body.split()) <= max_words:
        return [node]

    paragraphs = [p.strip() for p in node.text_body.split("\n") if p.strip()]
    header = f"Pasal {node.pasal_number} ({node.source_doc})"
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for para in paragraphs:
        pw = len(para.split())
        if current and current_words + pw > max_words:
            chunks.append("\n".join(current))
            current = [header, para]
            current_words = len(header.split()) + pw
        else:
            current.append(para)
            current_words += pw
    if current:
        chunks.append("\n".join(current))

    if len(chunks) <= 1:
        return [node]

    split_nodes: list[ClauseNode] = []
    for idx, text in enumerate(chunks, start=1):
        cid = node.clause_id if idx == 1 else f"{node.clause_id}-Bag{idx}"
        rels = (
            node.relations.model_copy(deep=True)
            if idx == 1
            else ClauseRelations(references=[node.clause_id])
        )
        split_nodes.append(
            node.model_copy(update={"clause_id": cid, "text_body": text, "relations": rels})
        )
    return split_nodes


def _populate_intra_doc_references(nodes: list[ClauseNode]) -> None:
    """Populate relations.references for explicit 'Pasal <N>' citations within the same doc."""
    by_doc_pasal: dict[tuple[str, str], str] = {
        (n.source_doc, n.pasal_number): n.clause_id
        for n in nodes
        if "-Bag" not in n.clause_id
    }
    for node in nodes:
        found: list[str] = []
        for m in re.finditer(r"\bPasal\s+(\d+[A-Z]?)\b", node.text_body):
            ref_pnum = m.group(1)
            target_cid = by_doc_pasal.get((node.source_doc, ref_pnum))
            if (
                target_cid
                and target_cid != node.clause_id
                and target_cid not in found
                and target_cid not in node.relations.amends
                and target_cid not in node.relations.amended_by
            ):
                found.append(target_cid)
        if found:
            existing = set(node.relations.references)
            node.relations.references.extend(cid for cid in found if cid not in existing)


def build_corpus() -> list[ClauseNode]:
    """Extract all 6 regulations, wire amendment relations, split oversized nodes, and validate."""
    # 1. UU No. 13 Tahun 2003
    uu13_pdf = RAW_DIR / "UU Nomor 13 Tahun 2003.pdf"
    uu13_body = _read_pages(uu13_pdf, 1, 79)
    uu13_penj = _parse_penjelasan_map(_read_pages(uu13_pdf, 80, 128))
    uu13_nodes = _split_standard_pasals(
        uu13_body, uu13_penj, "UU-13-2003", "UU No. 13 Tahun 2003", date(2003, 3, 25)
    )

    # 2. UU No. 6 Tahun 2023 (Bab IV Bagian Kedua Pasal 81)
    uu6_pdf = RAW_DIR / "UU Nomor 6 Tahun 2023.pdf"
    uu6_raw = _read_pages(uu6_pdf, 16, 46, fix_uu6=True)
    # Slice strictly inside Pasal 81 (after its intro, before Bagian Ketiga / Pasal 82 SJSN).
    uu6_start = re.search(r"diubah\s+sebagai\s+berikut\s*:", uu6_raw, flags=re.IGNORECASE)
    uu6_body = uu6_raw[uu6_start.end() :] if uu6_start else uu6_raw
    uu6_end = re.search(r"(?m)^\s*Bagian\s+Ketiga\b", uu6_body, flags=re.IGNORECASE)
    if uu6_end:
        uu6_body = uu6_body[: uu6_end.start()]
    uu6_penj = _parse_penjelasan_map(_read_pages(uu6_pdf, 65, 80, fix_uu6=True))
    uu6_nodes, uu6_target_status = _parse_amendment_doc(
        uu6_body,
        uu6_penj,
        prefix="UU-6-2023-Ps81",
        target_prefix="UU-13-2003",
        source_doc="UU No. 6 Tahun 2023 (Pasal 81)",
        effective_date=date(2023, 3, 31),
    )

    # 3. PP No. 35 Tahun 2021
    pp35_pdf = RAW_DIR / "PP Nomor 35 Tahun 2021.pdf"
    pp35_body = _read_pages(pp35_pdf, 1, 42)
    pp35_penj = _parse_penjelasan_map(_read_pages(pp35_pdf, 43, 56))
    pp35_nodes = _split_standard_pasals(
        pp35_body, pp35_penj, "PP-35-2021", "PP No. 35 Tahun 2021", date(2021, 2, 2)
    )

    # 4. PP No. 36 Tahun 2021
    pp36_pdf = RAW_DIR / "PP Nomor 36 Tahun 2021.pdf"
    pp36_body = _read_pages(pp36_pdf, 1, 57)
    pp36_penj = _parse_penjelasan_map(_read_pages(pp36_pdf, 58, 75))
    pp36_nodes = _split_standard_pasals(
        pp36_body, pp36_penj, "PP-36-2021", "PP No. 36 Tahun 2021", date(2021, 2, 2)
    )

    # 5. PP No. 51 Tahun 2023 (Perubahan PP 36/2021)
    pp51_pdf = RAW_DIR / "PP Nomor 51 Tahun 2023.pdf"
    pp51_body = _read_pages(pp51_pdf, 2, 15, fix_pp51=True)
    pp51_penj = _parse_penjelasan_map(_read_pages(pp51_pdf, 17, 27, fix_pp51=True))
    pp51_nodes, pp51_target_status = _parse_amendment_doc(
        pp51_body,
        pp51_penj,
        prefix="PP-51-2023",
        target_prefix="PP-36-2021",
        source_doc="PP No. 51 Tahun 2023",
        effective_date=date(2023, 11, 10),
    )

    # 6. Putusan MK No. 168/PUU-XXI/2023 (21 amar norma)
    mk_pdf = RAW_DIR / "Putusan MKRI 168 PUU-XXI 2023.pdf"
    mk_amar_text = _read_pages(mk_pdf, 679, 686)
    mk_pairs = _parse_mk_168_amar(mk_amar_text)
    mk_nodes = [pair[0] for pair in mk_pairs]

    all_nodes: list[ClauseNode] = (
        uu13_nodes + uu6_nodes + pp35_nodes + pp36_nodes + pp51_nodes + mk_nodes
    )
    index: dict[str, ClauseNode] = {n.clause_id: n for n in all_nodes}

    def _link_amendment(amending_cid: str, target_cid: str, new_target_status: str) -> None:
        if amending_cid not in index or target_cid not in index:
            return
        amending = index[amending_cid]
        target = index[target_cid]
        if target_cid not in amending.relations.amends:
            amending.relations.amends.append(target_cid)
        if amending_cid not in target.relations.amended_by:
            target.relations.amended_by.append(amending_cid)
        target.status = new_target_status  # type: ignore[assignment]

    for node in uu6_nodes:
        target_cid = f"UU-13-2003-Ps{node.pasal_number}"
        if target_cid in index:
            status = uu6_target_status.get(target_cid, "diubah")
            _link_amendment(node.clause_id, target_cid, status)

    for node in pp51_nodes:
        target_cid = f"PP-36-2021-Ps{node.pasal_number}"
        if target_cid in index:
            status = pp51_target_status.get(target_cid, "diubah")
            _link_amendment(node.clause_id, target_cid, status)

    for mk_node, target_cid in mk_pairs:
        if target_cid not in index:
            raise RuntimeError(
                f"MK node {mk_node.clause_id} target '{target_cid}' not found in UU 6/2023 nodes."
            )
        _link_amendment(mk_node.clause_id, target_cid, "inkonstitusional_bersyarat")

    final_nodes: list[ClauseNode] = []
    for node in all_nodes:
        final_nodes.extend(_split_oversized_node(node))

    _populate_intra_doc_references(final_nodes)
    return final_nodes


def main() -> None:
    nodes = build_corpus()
    report = validate_corpus_graph(nodes)
    if not report.is_valid:
        for err in report.errors[:25]:
            print(f"[ERROR] {err}")
        raise SystemExit(f"Corpus graph validation failed with {len(report.errors)} errors.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = [node.model_dump(mode="json") for node in nodes]
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    by_doc: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for n in nodes:
        by_doc[n.source_doc] = by_doc.get(n.source_doc, 0) + 1
        by_status[n.status] = by_status.get(n.status, 0) + 1

    print(f"Wrote {len(nodes)} valid nodes to {OUTPUT_PATH}")
    print("By document:")
    for doc, count in by_doc.items():
        print(f"  - {doc}: {count}")
    print("By status:")
    for st, count in by_status.items():
        print(f"  - {st}: {count}")


if __name__ == "__main__":
    main()
