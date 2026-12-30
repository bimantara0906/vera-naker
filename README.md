# VeRA-Naker

**Verifiable Regulatory Assistant** untuk Ketenagakerjaan Indonesia.

Aplikasi tanya-jawab hukum ketenagakerjaan Indonesia yang memitigasi halusinasi normatif dan temporal melalui *Norm-Aware Hybrid RAG* dan model verifier hasil *fine-tuning* (`Qwen2.5-3B-Instruct` QLoRA `GGUF Q4_K_M`).

## Cakupan 6 Regulasi Inti (Cutoff: 30 Desember 2026)

1. `UU No. 13 Tahun 2003` (Ketenagakerjaan)
2. `UU No. 6 Tahun 2023` (Cipta Kerja — Bab IV Bagian Kedua Pasal 81)
3. `PP No. 35 Tahun 2021` (PKWT, Alih Daya, Waktu Kerja & Istirahat, PHK)
4. `PP No. 36 Tahun 2021` (Pengupahan)
5. `PP No. 51 Tahun 2023` (Perubahan PP No. 36 Tahun 2021)
6. `Putusan MK No. 168/PUU-XXI/2023` (21 norma pemaknaan ulang)

> Catatan: Informasi yang dihasilkan oleh VeRA-Naker bersifat informatif berdasarkan 6 regulasi di atas dan bukan merupakan nasihat hukum mengikat.

## Arsitektur Ringkas

- **Retrieval & Reranking:** `BM25Okapi` + `FAISS IndexFlatIP` (`BAAI/bge-m3` ONNX INT8) → RRF → `BAAI/bge-reranker-v2-m3` (ONNX INT8, Top-8 kandidat) → ekspansi graf norma (`amended_by` / `references`).
- **Generator:** `gemini-2.5-flash` (Google AI Studio Free Tier, JSON terstruktur `1–5` klaim).
- **Verifier:** `Qwen2.5-3B-Instruct` QLoRA (`GGUF Q4_K_M`, `llama-cpp-python`, *shared-prefix KV-cache reuse*) untuk klasifikasi `SUPPORTED`, `UNVERIFIED`, dan `CONTRADICTED_OR_OUTDATED`.
- **Deployment Target:** Hugging Face Spaces Free Tier (`CPU Basic`: `2 vCPU`, `16 GB` RAM, `sdk: docker`, port `7860`, non-root `uid=1000`).

## Struktur Repositori

```text
vera-naker/
├── data/
│   ├── raw/            # PDF sumber regulasi (diabaikan Git)
│   ├── processed/      # Korpus JSON per-norma & indeks lokal (biner diabaikan Git)
│   └── eval/           # Golden QA, klaim uji held-out, dan kueri kalibrasi
├── notebooks/          # Notebook Colab (data sintetis, QLoRA, ekspor GGUF)
├── scripts/            # Skrip ekstraksi, indexing, evaluasi, dan profiling
├── src/
│   └── vera_naker/     # Paket utama aplikasi & VeRAEngine
├── tests/              # Pengujian unit & konkurensi
├── Dockerfile          # Image Docker untuk Hugging Face Spaces (:7860)
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── streamlit_app.py    # Entrypoint UI Streamlit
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
streamlit run streamlit_app.py
```

## Lisensi

Lihat [LICENSE](LICENSE).
