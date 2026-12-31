"""Build L2-normalized NumPy embeddings (768-dim) via gemini-embedding-001."""

import argparse
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

from vera_naker.graph_validator import validate_corpus_graph
from vera_naker.retriever import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    format_clause_for_index,
    l2_normalize,
)
from vera_naker.schema import ClauseNode

SANITY_QUERY = "Berapa lama batas maksimal jangka waktu kontrak kerja PKWT?"


def _parse_retry_delay_sec(message: str) -> float:
    match = re.search(r"(?:retry in |retryDelay['\"]?:\s*['\"]?)(\d+(?:\.\d+)?)s", message)
    if match:
        return max(float(match.group(1)) + 2.0, 20.0)
    return 35.0


def _embed_with_retry(
    client: genai.Client,
    texts: list[str],
    *,
    task_type: str,
    output_dim: int,
    max_retries: int = 5,
) -> np.ndarray:
    """Call Gemini embed_content with Free-Tier 429 retry-delay handling and 5xx backoff."""
    for attempt in range(max_retries):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=output_dim,
                ),
            )
            vectors = [item.values for item in response.embeddings]
            return np.asarray(vectors, dtype=np.float32)
        except APIError as exc:
            status = getattr(exc, "code", None)
            is_retryable = status in (429, 500, 502, 503, 504)
            if not is_retryable or attempt == max_retries - 1:
                raise
            wait_sec = (
                _parse_retry_delay_sec(str(exc))
                if status == 429
                else 2.0 ** (attempt + 1)
            )
            print(
                f"Transient API error ({status}), retrying in {wait_sec:.0f}s "
                f"(attempt {attempt + 1}/{max_retries})...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_sec)
    raise RuntimeError("Unreachable retry loop exit.")


def build_corpus_embeddings(
    nodes: list[ClauseNode],
    embed_batch_fn: Callable[[list[str]], np.ndarray],
    *,
    batch_size: int = 50,
    delay_sec: float = 1.0,
    expected_dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Embed corpus nodes in batches, L2-normalize each row, and validate invariants."""
    if not nodes:
        raise ValueError("Cannot build embeddings for an empty corpus.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    texts = [format_clause_for_index(node) for node in nodes]
    chunks: list[np.ndarray] = []

    total_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_num, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        raw_vecs = np.asarray(embed_batch_fn(batch), dtype=np.float32)
        if raw_vecs.ndim != 2 or raw_vecs.shape != (len(batch), expected_dim):
            raise ValueError(
                f"Expected batch shape {(len(batch), expected_dim)}, got {raw_vecs.shape}"
            )
        chunks.append(raw_vecs)
        if delay_sec > 0:
            done = min(start + batch_size, len(texts))
            print(f"Batch {batch_num}/{total_batches} ({done}/{len(texts)})", flush=True)
            if start + batch_size < len(texts):
                time.sleep(delay_sec)

    matrix = l2_normalize(np.vstack(chunks))
    if matrix.shape != (len(nodes), expected_dim):
        raise ValueError(
            f"Expected matrix shape {(len(nodes), expected_dim)}, got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Embeddings contain non-finite values (NaN or Inf).")

    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings failed unit L2-norm check.")
    return matrix


def _run_sanity_query(
    client: genai.Client,
    nodes: list[ClauseNode],
    matrix: np.ndarray,
    *,
    output_dim: int,
) -> None:
    q_raw = _embed_with_retry(
        client,
        [SANITY_QUERY],
        task_type="RETRIEVAL_QUERY",
        output_dim=output_dim,
    )
    q_vec = l2_normalize(q_raw[0])
    scores = matrix @ q_vec
    top_idx = np.argsort(-scores)[:5]
    max_score = float(np.max(scores))
    top_summary = [(nodes[int(i)].clause_id, round(float(scores[int(i)]), 4)) for i in top_idx]
    print(f"[Sanity] Query='{SANITY_QUERY}' | max_cos={max_score:.4f} | top5={top_summary}")
    if max_score < 0.35:
        raise RuntimeError(f"Sanity check failed: max_cosine={max_score:.4f} < 0.35")
    if not any(nodes[int(i)].norm_cluster_id == "pkwt" for i in top_idx):
        raise RuntimeError(f"Sanity check failed: no 'pkwt' node in Top-5: {top_summary}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build L2-normalized NumPy corpus embeddings.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_EMBEDDINGS_PATH)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--delay-sec", type=float, default=32.0)
    parser.add_argument("--skip-sanity-query", action="store_true")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = _parse_args()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY is not set. Add it to .env "
            "(get a free key at https://aistudio.google.com/apikey).",
            file=sys.stderr,
        )
        return 2

    raw_nodes = args.corpus.read_text(encoding="utf-8")
    import json

    nodes = [ClauseNode.model_validate(item) for item in json.loads(raw_nodes)]
    report = validate_corpus_graph(nodes)
    if not report.is_valid:
        print(f"ERROR: Corpus graph validation failed: {report.errors[:5]}", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    print(f"Embedding {len(nodes)} nodes with {EMBEDDING_MODEL} ({EMBEDDING_DIM}-dim)...")

    t0 = time.perf_counter()
    matrix = build_corpus_embeddings(
        nodes,
        lambda batch: _embed_with_retry(
            client,
            batch,
            task_type="RETRIEVAL_DOCUMENT",
            output_dim=EMBEDDING_DIM,
        ),
        batch_size=args.batch_size,
        delay_sec=args.delay_sec,
        expected_dim=EMBEDDING_DIM,
    )
    elapsed = time.perf_counter() - t0

    if not args.skip_sanity_query:
        _run_sanity_query(client, nodes, matrix, output_dim=EMBEDDING_DIM)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, matrix)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output} shape={matrix.shape} dtype={matrix.dtype} ({size_mb:.2f} MB) in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
