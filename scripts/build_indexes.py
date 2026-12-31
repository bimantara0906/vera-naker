"""Build BM25Okapi and FAISS IndexFlatIP (BGE-M3 ONNX INT8) indexes for the corpus."""

import json
import pickle
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from vera_naker.graph_validator import validate_corpus_graph
from vera_naker.onnx_models import OnnxBgeM3Embedder
from vera_naker.retriever import (
    DEFAULT_BM25_PATH,
    DEFAULT_CORPUS_PATH,
    DEFAULT_FAISS_PATH,
    format_clause_for_index,
    tokenize_bm25,
)
from vera_naker.schema import ClauseNode


def _sanity_check_cls_pooling(embedder: OnnxBgeM3Embedder) -> None:
    """Verify CLS pooling + L2 norm produces higher similarity for related labor-law texts."""
    sentences = [
        "Batas maksimal jangka waktu kontrak kerja PKWT adalah 5 tahun.",
        "Berapa lama perjanjian kerja waktu tertentu termasuk perpanjangannya?",
        "Resep rendang daging sapi khas Padang dengan santan kental.",
    ]
    vecs = embedder.encode(sentences, max_length=128, batch_size=3)
    sim_related = float(np.dot(vecs[0], vecs[1]))
    sim_unrelated = float(np.dot(vecs[0], vecs[2]))
    print(
        f"[Sanity] CLS cosine sim: related={sim_related:.4f}, unrelated={sim_unrelated:.4f}"
    )
    if sim_related <= sim_unrelated + 0.10:
        raise RuntimeError(
            "Embedding sanity check failed: related similarity is not clearly above unrelated."
        )


def main() -> int:
    t0 = time.perf_counter()
    raw_nodes = json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    nodes = [ClauseNode.model_validate(item) for item in raw_nodes]
    print(f"Loaded {len(nodes)} corpus nodes from {DEFAULT_CORPUS_PATH}")

    print("Loading OnnxBgeM3Embedder (num_threads=4)...")
    embedder = OnnxBgeM3Embedder.from_hub(num_threads=4)

    # Validate corpus graph with exact BGE-M3 subword token counter (PRD §8.1 max 1200 tokens).
    token_counts = [(node.clause_id, embedder.count_tokens(node.text_body)) for node in nodes]
    max_cid, max_tok = max(token_counts, key=lambda item: item[1])
    print(f"Max BGE-M3 text_body token count: {max_tok} ({max_cid})")

    report = validate_corpus_graph(
        nodes,
        token_counter=embedder.count_tokens,
        max_tokens=1200,
    )
    if not report.is_valid:
        print("ERROR: Corpus graph validation failed:", file=sys.stderr)
        for err in report.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"Graph validation passed ({report.node_count} nodes, 0 errors).")

    _sanity_check_cls_pooling(embedder)

    formatted_texts = [format_clause_for_index(node) for node in nodes]
    clause_ids = [node.clause_id for node in nodes]

    # Build BM25Okapi index.
    t_bm25 = time.perf_counter()
    tokenized_corpus = [tokenize_bm25(text) for text in formatted_texts]
    bm25 = BM25Okapi(tokenized_corpus, k1=1.5, b=0.75)
    Path(DEFAULT_BM25_PATH).parent.mkdir(parents=True, exist_ok=True)
    with Path(DEFAULT_BM25_PATH).open("wb") as fh:
        pickle.dump(
            {"clause_ids": clause_ids, "bm25": bm25, "k1": 1.5, "b": 0.75},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"Saved BM25 index to {DEFAULT_BM25_PATH} in {time.perf_counter() - t_bm25:.2f}s")

    # Build FAISS IndexFlatIP index.
    t_emb = time.perf_counter()
    print(f"Encoding {len(formatted_texts)} clauses (max_length=1200, batch_size=8, length-sorted)...", flush=True)
    # Sort globally by text length so short clauses never pad to 1200-token outliers on CPU.
    order = sorted(range(len(formatted_texts)), key=lambda idx: len(formatted_texts[idx]))
    vectors: np.ndarray | None = None
    step = 8
    for start in range(0, len(order), step):
        batch_idx = order[start : start + step]
        batch_texts = [formatted_texts[i] for i in batch_idx]
        batch_vecs = embedder.encode(batch_texts, max_length=1200, batch_size=step)
        if vectors is None:
            vectors = np.empty((len(formatted_texts), batch_vecs.shape[1]), dtype=np.float32)
        vectors[batch_idx] = batch_vecs
        done = min(start + step, len(order))
        if done % 64 == 0 or done == len(order):
            print(f"  Encoded {done}/{len(order)} ({time.perf_counter() - t_emb:.1f}s)", flush=True)
    assert vectors is not None
    dim = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    if index.ntotal != len(nodes):
        raise RuntimeError(f"FAISS ntotal mismatch: {index.ntotal} != {len(nodes)}")
    faiss.write_index(index, str(DEFAULT_FAISS_PATH))
    print(
        f"Saved FAISS IndexFlatIP (ntotal={index.ntotal}, dim={dim}) to {DEFAULT_FAISS_PATH} "
        f"in {time.perf_counter() - t_emb:.2f}s"
    )
    print(f"Total build time: {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
