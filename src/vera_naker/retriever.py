"""Lean Norm-Aware Hybrid Retriever (PRD v4.1 R-02): BM25 + NumPy L2 + Norm Graph."""

import json
import re
from collections import deque
from pathlib import Path
from typing import Protocol

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from vera_naker.graph_validator import resolve_active_amendments
from vera_naker.schema import ClauseNode

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_CORPUS_PATH = Path("data/processed/corpus_ketenagakerjaan_6docs_v1.json")
DEFAULT_EMBEDDINGS_PATH = Path("data/processed/embeddings.npy")
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
DEFAULT_COSINE_THRESHOLD = 0.35
DEFAULT_BM25_FALLBACK_THRESHOLD = 9.5
EMBED_TIMEOUT_MS = 4000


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

    # P2: Original top fused candidates in rank order.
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


class RetrievalResult(BaseModel):
    """Output of LeanHybridRetriever.retrieve() matching PRD v4.1 R-02 and R-05."""

    out_of_scope: bool
    selected_clauses: list[ClauseNode] = Field(default_factory=list)
    norm_expanded: bool = False
    used_bm25_fallback: bool = False
    max_cosine: float | None = None
    max_bm25: float = 0.0


class QueryEmbedder(Protocol):
    """Protocol implemented by GeminiQueryEmbedder and offline test fakes."""

    def embed_query(self, text: str) -> np.ndarray: ...


class GeminiQueryEmbedder:
    """Embed single queries using gemini-embedding-001 (768-dim, timeout 4s)."""

    def __init__(
        self,
        client: genai.Client,
        *,
        model: str = EMBEDDING_MODEL,
        output_dim: int = EMBEDDING_DIM,
        timeout_ms: int = EMBED_TIMEOUT_MS,
    ) -> None:
        self.client = client
        self.model = model
        self.output_dim = output_dim
        self.timeout_ms = timeout_ms

    def embed_query(self, text: str) -> np.ndarray:
        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.output_dim,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            ),
        )
        return np.asarray(response.embeddings[0].values, dtype=np.float32)


class LeanHybridRetriever:
    """BM25Okapi + NumPy L2 cosine similarity -> RRF Top-5 -> P1-P3 Norm Graph Expansion."""

    def __init__(
        self,
        nodes: list[ClauseNode],
        embeddings: np.ndarray,
        query_embedder: QueryEmbedder | None = None,
        *,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        bm25_fallback_threshold: float = DEFAULT_BM25_FALLBACK_THRESHOLD,
    ) -> None:
        if not nodes:
            raise ValueError("Corpus nodes must not be empty.")
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(nodes) or emb.shape[1] < 1:
            raise ValueError(
                f"Embeddings shape mismatch: expected ({len(nodes)}, D), got {emb.shape}"
            )

        self.nodes = nodes
        self.clause_ids = [node.clause_id for node in nodes]
        self.corpus_index: dict[str, ClauseNode] = {node.clause_id: node for node in nodes}
        self.embeddings = l2_normalize(emb)
        self.query_embedder = query_embedder
        self.cosine_threshold = cosine_threshold
        self.bm25_fallback_threshold = bm25_fallback_threshold

        tokenized = [tokenize_bm25(format_clause_for_index(node)) for node in nodes]
        self.bm25 = BM25Okapi(tokenized, k1=1.5, b=0.75)

    @classmethod
    def from_artifacts(
        cls,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
        *,
        query_embedder: QueryEmbedder | None = None,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        bm25_fallback_threshold: float = DEFAULT_BM25_FALLBACK_THRESHOLD,
    ) -> "LeanHybridRetriever":
        """Load corpus JSON and L2-normalized embeddings.npy from disk."""
        raw_nodes = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        nodes = [ClauseNode.model_validate(item) for item in raw_nodes]
        embeddings = np.load(Path(embeddings_path))
        if embeddings.shape != (len(nodes), EMBEDDING_DIM):
            raise ValueError(
                f"Expected embeddings shape {(len(nodes), EMBEDDING_DIM)}, got {embeddings.shape}"
            )
        return cls(
            nodes=nodes,
            embeddings=embeddings,
            query_embedder=query_embedder,
            cosine_threshold=cosine_threshold,
            bm25_fallback_threshold=bm25_fallback_threshold,
        )

    def _bm25_search(self, query: str, top_k: int) -> tuple[list[str], float]:
        tokens = tokenize_bm25(query)
        if not tokens:
            return [], 0.0
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        max_score = float(np.max(scores)) if scores.size else 0.0
        positive_idx = np.flatnonzero(scores > 0.0)
        if positive_idx.size == 0:
            return [], max_score
        ranked_idx = positive_idx[np.argsort(-scores[positive_idx])][:top_k]
        return [self.clause_ids[int(i)] for i in ranked_idx], max_score

    def _vector_search(self, query: str, top_k: int) -> tuple[list[str], float]:
        if self.query_embedder is None:
            raise RuntimeError("No query_embedder configured.")
        raw_vec = self.query_embedder.embed_query(query)
        q_vec = l2_normalize(np.asarray(raw_vec, dtype=np.float32).reshape(-1))
        if q_vec.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dim mismatch: expected {self.embeddings.shape[1]}, got {q_vec.shape[0]}"
            )
        scores = self.embeddings @ q_vec
        max_score = float(np.max(scores)) if scores.size else 0.0
        ranked_idx = np.argsort(-scores)[:top_k]
        return [self.clause_ids[int(i)] for i in ranked_idx], max_score

    def vector_only_retrieve(self, query: str, *, top_k: int = 5) -> list[ClauseNode]:
        """Naive Vector RAG baseline: Top-k cosine similarity only (no BM25, gate, or graph)."""
        ids, _ = self._vector_search(query, top_k)
        return [self.corpus_index[cid] for cid in ids if cid in self.corpus_index]

    def retrieve(
        self,
        query: str,
        *,
        force_bm25_only: bool = False,
        top_k_per_source: int = 15,
        rrf_top_n: int = 5,
        max_nodes: int = 8,
    ) -> RetrievalResult:
        """Run hybrid retrieval, pre-LLM scope gate, and P1-P3 norm graph expansion."""
        bm25_ids, max_bm25 = self._bm25_search(query, top_k_per_source)
        used_bm25_fallback = force_bm25_only or self.query_embedder is None
        vec_ids: list[str] = []
        max_cosine: float | None = None

        if not used_bm25_fallback:
            try:
                vec_ids, max_cosine = self._vector_search(query, top_k_per_source)
            except Exception:  # noqa: BLE001 - intentional R-05 fallback to BM25 on embed failures
                used_bm25_fallback = True

        if not used_bm25_fallback:
            if max_cosine is None or max_cosine < self.cosine_threshold:
                return RetrievalResult(
                    out_of_scope=True,
                    max_cosine=max_cosine,
                    max_bm25=max_bm25,
                )
            top_ids = [
                cid
                for cid, _ in reciprocal_rank_fusion([bm25_ids, vec_ids], k=60, top_n=rrf_top_n)
            ]
        else:
            if max_bm25 < self.bm25_fallback_threshold or not bm25_ids:
                return RetrievalResult(
                    out_of_scope=True,
                    used_bm25_fallback=True,
                    max_cosine=None,
                    max_bm25=max_bm25,
                )
            top_ids = bm25_ids[:rrf_top_n]

        selected, norm_expanded = expand_and_pack_context(
            top_ids,
            self.corpus_index,
            max_nodes=max_nodes,
        )
        return RetrievalResult(
            out_of_scope=False,
            selected_clauses=selected,
            norm_expanded=norm_expanded,
            used_bm25_fallback=used_bm25_fallback,
            max_cosine=max_cosine,
            max_bm25=max_bm25,
        )
