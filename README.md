# VeRA-Naker

**Verifiable Regulatory Assistant** untuk Ketenagakerjaan Indonesia.

**Live Demo:** [vera-naker.streamlit.app](https://vera-naker.streamlit.app/)

Aplikasi tanya-jawab hukum ketenagakerjaan Indonesia berbasis **Lean Norm-Aware Hybrid RAG** (100% Pure Python) yang memitigasi sitasi pasal kedaluwarsa dengan menelusuri rantai perubahan pasal (`amended_by`) hingga Putusan MK terbaru dan memverifikasi status keberlakuan setiap sitasi secara deterministik.

## Cakupan 6 Regulasi Inti (458 Node · Cutoff: 30 Desember 2026)

1. `UU No. 13 Tahun 2003` (Ketenagakerjaan)
2. `UU No. 6 Tahun 2023` (Cipta Kerja — Bab IV Bagian Kedua Pasal 81)
3. `PP No. 35 Tahun 2021` (PKWT, Alih Daya, Waktu Kerja & Istirahat, PHK)
4. `PP No. 36 Tahun 2021` (Pengupahan)
5. `PP No. 51 Tahun 2023` (Perubahan PP No. 36 Tahun 2021)
6. `Putusan MK No. 168/PUU-XXI/2023` (21 norma pemaknaan ulang)

> Catatan: Informasi ini dihasilkan oleh sistem AI VeRA-Naker berdasarkan 6 dokumen regulasi ketenagakerjaan RI (cutoff 30 Des 2026) dan bukan merupakan nasihat hukum mengikat.

## Arsitektur & Desain Norm-Aware RAG (`v4.1`)

- **Retrieval & Norm Graph:** `BM25Okapi` (in-memory) + `NumPy` cosine similarity (`gemini-embedding-001`, `768` dim, L2-normalized) → *Reciprocal Rank Fusion* (RRF Top-5) → ekspansi rantai amandemen `collect_amendment_chain` & rujukan 1-hop (maks `8` pasal).
- **Generator:** `gemini-3.5-flash-lite` (Google AI Studio Free Tier, JSON terstruktur Pydantic `0–5` klaim).
- **Deterministic Verifier:** Validasi keberadaan `clause_id` di konteks dan pelabelan status rujukan (`ACTIVE_CITATION`, `OUTDATED_CITATION`, `UNVERIFIED_CITATION`).
- **Deployment:** Streamlit Community Cloud — [vera-naker.streamlit.app](https://vera-naker.streamlit.app/) (terhubung langsung ke GitHub, tanpa Docker).

```mermaid
flowchart TD
    Q["Pertanyaan Pengguna"] --> S["Sanitizer R-01 (NFKC, validasi, PII mask, SHA-256)"]
    S --> C{"Cache 5 menit (OK / OUT_OF_SCOPE)"}
    C -- Hit --> UI["UI Streamlit 2 Kolom"]
    C -- Miss --> R["Hybrid Retrieval (BM25Okapi + NumPy L2 cosine)"]
    R --> G{"Pra-LLM Gate (max_cos >= 0.35 / BM25 >= 9.5)"}
    G -- Di luar cakupan --> OOS["OUT_OF_SCOPE"]
    G -- Lolos --> E["RRF Top-5 + Ekspansi Graf Norma (P1-P3, maks 8 pasal)"]
    E --> L["Generator R-03 (gemini-3.5-flash-lite, JSON 0-5 klaim)"]
    L -- OK --> V["Deterministic Verifier R-04 (ACTIVE / OUTDATED / UNVERIFIED)"]
    L -- Error / 429 --> D["Fallback DEGRADED_RETRIEVAL_ONLY (tanpa cache)"]
    V --> UI
    D --> UI
    OOS --> UI
```

### Mengapa Norm-Aware RAG?

- Korpus memuat **458 node pasal**, termasuk **85 node tidak aktif** (`47` diubah, `22` dicabut, `16` inkonstitusional bersyarat) akibat perubahan berlapis UU 13/2003 → UU 6/2023 → Putusan MK 168/2023.
- RAG vektor biasa (*Naive Vector RAG*) sering berhenti pada pasal lama yang mirip secara semantik; `collect_amendment_chain()` menelusuri rantai `amended_by` hingga pasal `aktif` terbaru beserta pasal antaranya, lalu `verify_claims()` memberi label status keberlakuan setiap sitasi secara deterministik tanpa halusinasi ID.
- Safeguard produksi: cache 5 menit anti-poisoning (tidak pernah menyimpan status degradasi), pembatas laju `6` req/menit/sesi & `12` req/menit global, fallback `BM25`/`DEGRADED_RETRIEVAL_ONLY`, serta `MAINTENANCE_MODE`.

## Evaluasi *Before vs After* (36 Soal Golden QA)

Diukur pada [`data/eval/golden_qa.json`](data/eval/golden_qa.json) (`12` `single_clause`, `12` `cross_reference`, `12` `amendment_trap`; `0` soal degradasi) membandingkan **Baseline (`Naive Vector RAG`, Top-5 cosine saja)** vs **VeRA-Naker** dengan prompt dan model identik (`gemini-3.5-flash-lite`, `temperature=0.0`; embedding `gemini-embedding-001` 768-dim; judge `Key-Fact Coverage` oleh `gemini-3.5-flash-lite`). Laporan lengkap tersedia di [`data/eval/eval_report.json`](data/eval/eval_report.json).

| Metrik | Baseline (`Naive Vector RAG`) | **VeRA-Naker** | Delta | Target | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Active Clause Recall** | `86.11%` (`0.8611`) | **`97.22%` (`0.9722`)** | **`+11.11%`** | `>= 85%` & `>= +10%` | Lulus |
| **Outdated Citation Rate (OCR)** | `11.11%` (`4/36`) | **`2.78%` (`1/36`)** | **`-8.33%`** (4× lebih rendah) | `<= 5.6%` | Lulus |
| **Guardrail Outdated Tanpa Badge** | `0.00%` | **`0.00%`** | `0.00%` | `0.0%` | Lulus |
| **Unverified Citation Rate** *(diagnostik)* | `0.00%` (`0/36`) | **`0.00%` (`0/36`)** | `0.00%` | — | — |
| **Key-Fact Coverage (KFC)** | `73.15%` (`0.7315`) | **`77.31%` (`0.7731`)** | **`+4.16%`** | `>= 80%` | Meleset tipis (`-2.69%`) |
| **False Refusal Rate (FRR)** | `0.00%` (`0/36`) | **`0.00%` (`0/36`)** | `0.00%` | `<= 5.6%` | Lulus |
| **End-to-End Latency `p50`** (*cache miss*) | `3.49 s` (`3.4897 s`) | **`3.98 s` (`3.9760 s`)** | `+0.49 s` | `<= 3.5 s` | Meleset tipis (`+0.48 s`) |
| **End-to-End Latency `p95`** (*cache miss*) | `6.97 s` (`6.9742 s`) | **`5.45 s` (`5.4527 s`)** | **`-1.52 s`** | `<= 6.0 s` | Lulus |

### Breakdown per Kategori

| Kategori | Recall (VeRA vs Base) | OCR (VeRA vs Base) | KFC (VeRA vs Base) |
| :--- | :---: | :---: | :---: |
| **`single_clause`** (12) | `100.00%` vs `100.00%` | `0.00%` (`0/12`) vs `0.00%` (`0/12`) | **`76.39%`** vs `72.22%` |
| **`cross_reference`** (12) | **`91.67%`** vs `83.33%` | `8.33%` (`1/12`) vs `8.33%` (`1/12`) | `80.56%` vs `83.33%` |
| **`amendment_trap`** (12) | **`100.00%`** vs `75.00%` | **`0.00%` (`0/12`)** vs `25.00%` (`3/12`) | **`75.00%`** vs `63.89%` |

### Catatan Analisis Evaluasi

- `Key-Fact Coverage` (`77.31%` vs target `80%`) bukan disebabkan kegagalan retrieval (`Recall 97.22%`), melainkan gaya jawaban generator yang sangat ringkas (1–5 klaim atomik) sehingga beberapa syarat sekunder/pengecualian tidak selalu dieksplisitkan.
- `Latency p50` (`3.98 s` vs target `3.5 s`, rata-rata `3.52 s`, `p95 5.45 s`) dipengaruhi variabilitas waktu respons API Gemini selama run 36 soal (tercatat beberapa kali `HTTP 503` sementara pada endpoint API).

## Struktur Repositori

```text
vera-naker/
├── data/
│   ├── raw/                 # PDF sumber regulasi (diabaikan Git)
│   ├── processed/           # Korpus JSON 458 pasal & embeddings.npy (768-dim L2)
│   └── eval/                # golden_qa.json (36 soal uji) & hasil evaluasi
├── scripts/                 # Ekstraktor korpus, build_embeddings.py, & run_eval.py
├── src/
│   └── vera_naker/          # Paket inti (schema, graph_validator, sanitizer, retriever, engine)
├── tests/                   # Unit test offline (pytest)
├── pyproject.toml
├── requirements.txt         # 6 paket inti ringan
├── requirements-dev.txt
└── streamlit_app.py         # Entrypoint UI Streamlit
```

## Setup Lokal

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env
# Isi GEMINI_API_KEY di .env (https://aistudio.google.com/apikey)

python scripts/build_embeddings.py
streamlit run streamlit_app.py

# Unit test offline (tanpa kuota API):
pytest

# Evaluasi Before vs After (36 soal Golden QA, ber-checkpoint):
python scripts/run_eval.py --rpm-delay-sec 7.0
```

## Lisensi

Lihat [LICENSE](LICENSE).
