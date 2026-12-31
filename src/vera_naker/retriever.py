"""Norm-Aware Hybrid Retriever (PRD v3.1 R-02) and Out-of-Scope Gate (R-03)."""

import json
import os
import pickle
import re
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from vera_naker.graph_validator import resolve_active_amendments
from vera_naker.onnx_models import OnnxBgeM3Embedder, OnnxBgeReranker
from vera_naker.schema import ClauseNode

_BM25_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_CORPUS_PATH = Path("data/processed/corpus_ketenagakerjaan_6docs_v1.json")
DEFAULT_FAISS_PATH = Path("data/processed/faiss_bge_m3.index")
DEFAULT_BM25_PATH = Path("data/processed/bm25_corpus.pkl")
DEFAULT_THRESHOLD = 0.40


def format_clause_for_index(node: ClauseNode) -> str:
    """Format a clause node consistently for BM25, FAISS embedding, and reranking."""
    return f"{node.source_doc} Pasal {node.pasal_number} ({node.clause_id})\n{node.text_body}"


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by BM25 indexing and querying."""
    return _BM25_TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
    top_n: int = 8,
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
    top5_ids: list[str],
    corpus_index: dict[str, ClauseNode],
    token_counter: Callable[[str], int],
    *,
    max_nodes: int = 7,
    max_tokens: int = 3500,
) -> tuple[list[ClauseNode], int, bool]:
    """Pack context nodes strictly in P1 (amendment chain) -> P2 (Top-5) -> P3 (1-hop refs)."""
    selected: list[ClauseNode] = []
    selected_ids: set[str] = set()
    total_tokens = 0
    top5_set = set(top5_ids)

    def _try_add(node: ClauseNode) -> None:
        nonlocal total_tokens
        if node.clause_id in selected_ids or len(selected) >= max_nodes:
            return
        node_tokens = token_counter(node.text_body)
        if total_tokens + node_tokens > max_tokens:
            return
        selected.append(node)
        selected_ids.add(node.clause_id)
        total_tokens += node_tokens

    # P1: Active (and intermediate) amended_by nodes for any non-aktif Top-5 candidate.
    for cid in top5_ids:
        node = corpus_index.get(cid)
        if node is not None and node.status != "aktif":
            for chain_node in collect_amendment_chain(cid, corpus_index):
                _try_add(chain_node)

    # P2: Original Top-5 reranked candidates in sigmoid score order.
    for cid in top5_ids:
        node = corpus_index.get(cid)
        if node is not None:
            _try_add(node)

    # P3: Direct 1-hop references from Top-5 candidates.
    for cid in top5_ids:
        node = corpus_index.get(cid)
        if node is None:
            continue
        for ref_id in node.relations.references:
            ref_node = corpus_index.get(ref_id)
            if ref_node is not None:
                _try_add(ref_node)

    norm_expanded = any(node.clause_id not in top5_set for node in selected)
    return selected, total_tokens, norm_expanded


class ScoredClause(BaseModel):
    """Reranked candidate score breakdown."""

    clause_id: str
    raw_logit: float
    sigmoid_score: float
    rrf_score: float


class RetrievalTimings(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    bm25_ms: float
    embed_ms: float
    faiss_ms: float
    rerank_ms: float
    expand_ms: float
    total_ms: float


class RetrievalResult(BaseModel):
    """Output of HybridNormRetriever.retrieve() matching R-02 and R-03."""

    out_of_scope: bool
    max_reranker_sigmoid: float
    threshold: float
    selected_clauses: list[ClauseNode] = Field(default_factory=list)
    reranked_candidates: list[ScoredClause] = Field(default_factory=list)
    context_token_count: int = 0
    norm_expanded: bool = False
    retrieval_ms: float = 0.0
    timings: RetrievalTimings


class QueryEmbedder(Protocol):
    """Protocol implemented by OnnxBgeM3Embedder and test fakes."""

    def encode(
        self,
        texts: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> np.ndarray: ...

    def count_tokens(self, text: str) -> int: ...


class PairReranker(Protocol):
    """Protocol implemented by OnnxBgeReranker and test fakes."""

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 4,
    ) -> list[tuple[float, float]]: ...


def _load_threshold_from_env() -> float:
    raw = os.getenv("RERANKER_SIGMOID_THRESHOLD")
    if raw is None or not raw.strip():
        return DEFAULT_THRESHOLD
    return float(raw)


class HybridNormRetriever:
    """BM25 + FAISS (BGE-M3 ONNX INT8) -> RRF Top-8 -> Reranker -> R-03 gate -> P1-P3 pack."""

    def __init__(
        self,
        nodes: list[ClauseNode],
        bm25: BM25Okapi,
        bm25_clause_ids: list[str],
        faiss_index: faiss.Index,
        embedder: QueryEmbedder,
        reranker: PairReranker,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        rerank_batch_size: int = 1,
        rerank_max_length: int = 512,
    ) -> None:
        self.nodes = nodes
        self.corpus_index: dict[str, ClauseNode] = {node.clause_id: node for node in nodes}
        self.clause_ids: list[str] = [node.clause_id for node in nodes]
        self.formatted_texts: dict[str, str] = {
            node.clause_id: format_clause_for_index(node) for node in nodes
        }
        self.bm25 = bm25
        self.bm25_clause_ids = bm25_clause_ids
        self.faiss_index = faiss_index
        self.embedder = embedder
        self.reranker = reranker
        self.threshold = threshold
        self.rerank_batch_size = rerank_batch_size
        self.rerank_max_length = rerank_max_length

    @classmethod
    def from_artifacts(
        cls,
        corpus_path: Path = DEFAULT_CORPUS_PATH,
        faiss_path: Path = DEFAULT_FAISS_PATH,
        bm25_path: Path = DEFAULT_BM25_PATH,
        *,
        num_threads: int = 2,
        threshold: float | None = None,
        rerank_batch_size: int = 1,
        rerank_max_length: int = 512,
        reranker_repo: str | None = None,
        reranker_onnx: str | None = None,
    ) -> "HybridNormRetriever":
        """Load corpus, FAISS/BM25 indexes, and ONNX INT8 models from disk/HF cache."""
        raw_nodes = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        nodes = [ClauseNode.model_validate(item) for item in raw_nodes]
        faiss_index = faiss.read_index(str(faiss_path))
        with Path(bm25_path).open("rb") as fh:
            bm25_payload = pickle.load(fh)

        embedder = OnnxBgeM3Embedder.from_hub(num_threads=num_threads)
        reranker_kwargs: dict[str, object] = {"num_threads": num_threads}
        if reranker_repo is not None:
            reranker_kwargs["repo_id"] = reranker_repo
        if reranker_onnx is not None:
            reranker_kwargs["onnx_filename"] = reranker_onnx
        reranker = OnnxBgeReranker.from_hub(**reranker_kwargs)
        effective_threshold = _load_threshold_from_env() if threshold is None else threshold
        return cls(
            nodes=nodes,
            bm25=bm25_payload["bm25"],
            bm25_clause_ids=bm25_payload["clause_ids"],
            faiss_index=faiss_index,
            embedder=embedder,
            reranker=reranker,
            threshold=effective_threshold,
            rerank_batch_size=rerank_batch_size,
            rerank_max_length=rerank_max_length,
        )

    def _bm25_search(self, query: str, top_k: int) -> list[str]:
        tokens = tokenize_bm25(query)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        positive_idx = np.flatnonzero(scores > 0.0)
        if positive_idx.size == 0:
            ranked_idx = np.argsort(-scores)[:top_k]
        else:
            sorted_pos = positive_idx[np.argsort(-scores[positive_idx])]
            ranked_idx = sorted_pos[:top_k]
        return [self.bm25_clause_ids[int(i)] for i in ranked_idx]

    def _dense_search(self, query: str, top_k: int) -> tuple[list[str], float, float]:
        t0 = time.perf_counter()
        q_vec = self.embedder.encode([query], max_length=512, batch_size=1)
        t1 = time.perf_counter()
        k = min(top_k, self.faiss_index.ntotal)
        _, indices = self.faiss_index.search(np.ascontiguousarray(q_vec, dtype=np.float32), k)
        t2 = time.perf_counter()
        ids = [self.clause_ids[int(i)] for i in indices[0] if i >= 0]
        return ids, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def dense_only_retrieve(self, query: str, *, top_k: int = 5) -> list[ClauseNode]:
        """Naive Dense RAG helper (FAISS Top-k only, no BM25/reranker/norm expansion)."""
        ids, _, _ = self._dense_search(query, top_k)
        return [self.corpus_index[cid] for cid in ids if cid in self.corpus_index]

    def retrieve(
        self,
        query: str,
        *,
        threshold: float | None = None,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_top_k: int = 8,
        rerank_top_k: int = 5,
        rerank_max_length: int | None = None,
    ) -> RetrievalResult:
        """Run hybrid retrieval, RRF Top-8 reranking, R-03 sigmoid gate, and P1-P3 packing."""
        effective_threshold = self.threshold if threshold is None else threshold
        effective_max_len = (
            self.rerank_max_length if rerank_max_length is None else rerank_max_length
        )
        t_start = time.perf_counter()

        t_bm25 = time.perf_counter()
        bm25_ids = self._bm25_search(query, bm25_top_k)
        bm25_ms = (time.perf_counter() - t_bm25) * 1000.0

        dense_ids, embed_ms, faiss_ms = self._dense_search(query, dense_top_k)

        fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=60, top_n=rrf_top_k)
        rrf_map = dict(fused)
        candidate_ids = [cid for cid, _ in fused if cid in self.corpus_index]
        passages = [self.formatted_texts[cid] for cid in candidate_ids]

        t_rerank = time.perf_counter()
        pair_scores = self.reranker.score(
            query,
            passages,
            max_length=effective_max_len,
            batch_size=self.rerank_batch_size,
        )
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        scored = [
            ScoredClause(
                clause_id=cid,
                raw_logit=raw_logit,
                sigmoid_score=sig_score,
                rrf_score=rrf_map[cid],
            )
            for cid, (raw_logit, sig_score) in zip(candidate_ids, pair_scores, strict=True)
        ]
        scored.sort(key=lambda item: (-item.sigmoid_score, -item.rrf_score, item.clause_id))

        max_sigmoid = scored[0].sigmoid_score if scored else 0.0
        if not scored or max_sigmoid < effective_threshold:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RetrievalResult(
                out_of_scope=True,
                max_reranker_sigmoid=max_sigmoid,
                threshold=effective_threshold,
                selected_clauses=[],
                reranked_candidates=scored,
                context_token_count=0,
                norm_expanded=False,
                retrieval_ms=total_ms,
                timings=RetrievalTimings(
                    bm25_ms=bm25_ms,
                    embed_ms=embed_ms,
                    faiss_ms=faiss_ms,
                    rerank_ms=rerank_ms,
                    expand_ms=0.0,
                    total_ms=total_ms,
                ),
            )

        t_expand = time.perf_counter()
        top_ids = [item.clause_id for item in scored[:rerank_top_k]]
        selected, token_count, norm_expanded = expand_and_pack_context(
            top_ids,
            self.corpus_index,
            self.embedder.count_tokens,
            max_nodes=7,
            max_tokens=3500,
        )
        expand_ms = (time.perf_counter() - t_expand) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RetrievalResult(
            out_of_scope=False,
            max_reranker_sigmoid=max_sigmoid,
            threshold=effective_threshold,
            selected_clauses=selected,
            reranked_candidates=scored,
            context_token_count=token_count,
            norm_expanded=norm_expanded,
            retrieval_ms=total_ms,
            timings=RetrievalTimings(
                bm25_ms=bm25_ms,
                embed_ms=embed_ms,
                faiss_ms=faiss_ms,
                rerank_ms=rerank_ms,
                expand_ms=expand_ms,
                total_ms=total_ms,
            ),
        )
