"""Pure-Python helpers for Lean Norm-Aware Hybrid Retrieval (PRD v4.1 R-02)."""

import re
from collections import deque
from pathlib import Path

import numpy as np

from vera_naker.graph_validator import resolve_active_amendments
from vera_naker.schema import ClauseNode

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_CORPUS_PATH = Path("data/processed/corpus_ketenagakerjaan_6docs_v1.json")
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D (D,) or 2D (N, D) array into contiguous float32."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    normalized = arr / np.maximum(norms, 1e-12)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def format_clause_for_index(node: ClauseNode) -> str:
    """Format a clause node consistently for BM25 and embedding indexing."""
    return f"{node.source_doc} Pasal {node.pasal_number} ({node.clause_id})\n{node.text_body}"


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by BM25 indexing and querying."""
    return _BM25_TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """Fuse ranked clause_id lists via Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        seen: set[str] = set()
        for rank, clause_id in enumerate(ranked, start=1):
            if clause_id in seen:
                continue
            seen.add(clause_id)
            scores[clause_id] = scores.get(clause_id, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:top_n]


def collect_amendment_chain(
    clause_id: str,
    corpus_index: dict[str, ClauseNode],
) -> list[ClauseNode]:
    """Return active amended_by nodes first, then intermediate amended_by nodes via BFS."""
    if clause_id not in corpus_index:
        return []

    active_nodes = resolve_active_amendments(clause_id, corpus_index)
    result: list[ClauseNode] = list(active_nodes)
    seen: set[str] = {clause_id, *(node.clause_id for node in active_nodes)}

    queue: deque[str] = deque(corpus_index[clause_id].relations.amended_by)
    while queue:
        current_id = queue.popleft()
        if current_id not in corpus_index:
            continue
        node = corpus_index[current_id]
        if current_id not in seen:
            seen.add(current_id)
            result.append(node)
        for next_id in node.relations.amended_by:
            if next_id != clause_id and next_id in corpus_index:
                queue.append(next_id)

    return result


def expand_and_pack_context(
    top_ids: list[str],
    corpus_index: dict[str, ClauseNode],
    *,
    max_nodes: int = 8,
) -> tuple[list[ClauseNode], bool]:
    """Pack context nodes strictly in P1 (amendment chain) -> P2 (Top-5) -> P3 (1-hop refs)."""
    selected: list[ClauseNode] = []
    selected_ids: set[str] = set()
    top_set = set(top_ids)

    def _try_add(node: ClauseNode) -> None:
        if node.clause_id in selected_ids or len(selected) >= max_nodes:
            return
        selected.append(node)
        selected_ids.add(node.clause_id)

    # P1: Active (and intermediate) amended_by nodes for any non-aktif candidate.
    for cid in top_ids:
        node = corpus_index.get(cid)
        if node is not None and node.status != "aktif":
            for chain_node in collect_amendment_chain(cid, corpus_index):
                _try_add(chain_node)

    # P2: Original top reranked/fused candidates in order.
    for cid in top_ids:
        node = corpus_index.get(cid)
        if node is not None:
            _try_add(node)

    # P3: Direct 1-hop references from top candidates.
    for cid in top_ids:
        node = corpus_index.get(cid)
        if node is None:
            continue
        for ref_id in node.relations.references:
            ref_node = corpus_index.get(ref_id)
            if ref_node is not None:
                _try_add(ref_node)

    norm_expanded = any(node.clause_id not in top_set for node in selected)
    return selected, norm_expanded
