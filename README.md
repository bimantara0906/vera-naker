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

## Arsitektur Ringkas (`v4.1`)

- **Retrieval & Norm Graph:** `BM25Okapi` (in-memory) + `NumPy` cosine similarity (`gemini-embedding-001`, `768` dim, L2-normalized) → *Reciprocal Rank Fusion* (RRF Top-5) → ekspansi rantai amandemen `collect_amendment_chain` & rujukan 1-hop (maks `8` pasal).
- **Generator:** `gemini-3.5-flash-lite` (Google AI Studio Free Tier, JSON terstruktur Pydantic `0–5` klaim).
- **Deterministic Verifier:** Validasi keberadaan `clause_id` di konteks dan pelabelan status rujukan (`ACTIVE_CITATION`, `OUTDATED_CITATION`, `UNVERIFIED_CITATION`).
- **Deployment:** Streamlit Community Cloud — [vera-naker.streamlit.app](https://vera-naker.streamlit.app/) (terhubung langsung ke GitHub, tanpa Docker).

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
```

## Lisensi

Lihat [LICENSE](LICENSE).
