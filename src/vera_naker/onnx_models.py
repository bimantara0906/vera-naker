"""Lightweight ONNX Runtime CPU wrappers for BGE-M3 embeddings and reranking."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Padding, Tokenizer, Truncation

DEFAULT_EMBEDDER_REPO = "onnx-community/bge-m3-ONNX"
DEFAULT_EMBEDDER_ONNX = "onnx/model_int8.onnx"
DEFAULT_RERANKER_REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_RERANKER_ONNX = "onnx/model_quint8_avx2.onnx"
DEFAULT_TOKENIZER_FILE = "tokenizer.json"


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def download_onnx_artifact(
    repo_id: str,
    onnx_filename: str,
    tokenizer_filename: str = DEFAULT_TOKENIZER_FILE,
) -> tuple[Path, Path]:
    """Download an ONNX model file and its tokenizer.json from Hugging Face Hub."""
    onnx_path = Path(hf_hub_download(repo_id=repo_id, filename=onnx_filename))
    tokenizer_path = Path(hf_hub_download(repo_id=repo_id, filename=tokenizer_filename))
    return onnx_path, tokenizer_path


def _create_cpu_session(onnx_path: Path, num_threads: int = 2) -> ort.InferenceSession:
    """Create a thread-bounded CPUExecutionProvider ONNX Runtime session."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max(1, int(num_threads))
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _load_compiled_tokenizer(tokenizer_path: Path) -> tuple[object, int]:
    """Load and compile a thread-safe tokenizer without default truncation or padding."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.truncation = None
    tok.padding = None
    compiled = tok.compile()
    pad_id = compiled.token_to_id("<pad>")
    return compiled, (1 if pad_id is None else int(pad_id))


class OnnxBgeM3Embedder:
    """ONNX INT8 dense embedder for BAAI/bge-m3 using CLS pooling and L2 normalization."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, *, num_threads: int = 2) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.session = _create_cpu_session(self.onnx_path, num_threads=num_threads)
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._output_names = [out.name for out in self.session.get_outputs()]
        self._tokenizer, self._pad_id = _load_compiled_tokenizer(self.tokenizer_path)

    @classmethod
    def from_hub(
        cls,
        repo_id: str = DEFAULT_EMBEDDER_REPO,
        onnx_filename: str = DEFAULT_EMBEDDER_ONNX,
        *,
        num_threads: int = 2,
    ) -> "OnnxBgeM3Embedder":
        """Download (or load from HF cache) and initialize the ONNX BGE-M3 embedder."""
        onnx_path, tokenizer_path = download_onnx_artifact(repo_id, onnx_filename)
        return cls(onnx_path, tokenizer_path, num_threads=num_threads)

    def count_tokens(self, text: str) -> int:
        """Count raw subword tokens without special tokens or truncation."""
        enc = self._tokenizer.encode(
            text,
            add_special_tokens=False,
            padding=None,
            truncation=None,
        )
        return len(enc.ids)

    def encode(
        self,
        texts: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings (N, D)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        truncation = Truncation(max_length=max_length)
        padding = Padding(pad_id=self._pad_id, pad_token="<pad>")

        # Sort by text length to avoid padding short clauses to 1200-token outliers on CPU.
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        result: np.ndarray | None = None
        step = max(1, int(batch_size))

        for start in range(0, len(order), step):
            batch_indices = order[start : start + step]
            chunk = [texts[idx] for idx in batch_indices]
            encodings = self._tokenizer.encode_batch(
                chunk,
                padding=padding,
                truncation=truncation,
            )
            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)

            ort_inputs: dict[str, np.ndarray] = {}
            for name in self._input_names:
                if name == "input_ids":
                    ort_inputs[name] = input_ids
                elif name == "attention_mask":
                    ort_inputs[name] = attention_mask
                elif name == "token_type_ids":
                    ort_inputs[name] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self.session.run(None, ort_inputs)
            output_map = dict(zip(self._output_names, outputs, strict=True))

            if "sentence_embedding" in output_map and output_map["sentence_embedding"].ndim == 2:
                pooled = np.asarray(output_map["sentence_embedding"], dtype=np.float32)
            else:
                hidden = next((np.asarray(out) for out in outputs if np.asarray(out).ndim == 3), None)
                if hidden is None:
                    raise RuntimeError(
                        f"Unexpected embedder outputs: {[(n, np.asarray(o).shape) for n, o in output_map.items()]}"
                    )
                # BAAI/bge-m3 1_Pooling/config.json uses CLS token pooling.
                pooled = hidden[:, 0, :].astype(np.float32)

            normed = _l2_normalize(pooled)
            if result is None:
                result = np.empty((len(texts), normed.shape[1]), dtype=np.float32)
            result[batch_indices] = normed

        assert result is not None
        return np.ascontiguousarray(result, dtype=np.float32)


class OnnxBgeReranker:
    """ONNX INT8 multilingual cross-encoder reranker (default: mmarco-mMiniLMv2)."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, *, num_threads: int = 2) -> None:
        self.onnx_path = Path(onnx_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.session = _create_cpu_session(self.onnx_path, num_threads=num_threads)
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self._tokenizer, self._pad_id = _load_compiled_tokenizer(self.tokenizer_path)

    @classmethod
    def from_hub(
        cls,
        repo_id: str = DEFAULT_RERANKER_REPO,
        onnx_filename: str = DEFAULT_RERANKER_ONNX,
        *,
        num_threads: int = 2,
    ) -> "OnnxBgeReranker":
        """Download (or load from HF cache) and initialize the ONNX BGE reranker."""
        onnx_path, tokenizer_path = download_onnx_artifact(repo_id, onnx_filename)
        return cls(onnx_path, tokenizer_path, num_threads=num_threads)

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        max_length: int = 512,
        batch_size: int = 1,
    ) -> list[tuple[float, float]]:
        """Score (query, passage) pairs and return (raw_logit, sigmoid_score) in input order."""
        if not passages:
            return []

        truncation = Truncation(max_length=max_length, strategy="only_second")
        padding = Padding(pad_id=self._pad_id, pad_token="<pad>")

        # Sort by passage length so short passages are not padded to a long outlier in CPU batches.
        order = sorted(range(len(passages)), key=lambda idx: len(passages[idx]))
        results: list[tuple[float, float]] = [(0.0, 0.0)] * len(passages)

        step = max(1, int(batch_size))
        for start in range(0, len(order), step):
            batch_indices = order[start : start + step]
            pairs = [(query, passages[idx]) for idx in batch_indices]
            encodings = self._tokenizer.encode_batch(
                pairs,
                padding=padding,
                truncation=truncation,
            )

            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)

            ort_inputs: dict[str, np.ndarray] = {}
            for name in self._input_names:
                if name == "input_ids":
                    ort_inputs[name] = input_ids
                elif name == "attention_mask":
                    ort_inputs[name] = attention_mask
                elif name == "token_type_ids":
                    ort_inputs[name] = np.zeros_like(input_ids, dtype=np.int64)

            raw = np.asarray(self.session.run(None, ort_inputs)[0], dtype=np.float64)
            if raw.ndim == 2 and raw.shape[1] != 1:
                raise RuntimeError(
                    f"Expected single-logit reranker output (N, 1), got shape {raw.shape}"
                )
            logits = raw.reshape(-1)
            probs = sigmoid(logits)
            for idx, logit, prob in zip(batch_indices, logits, probs, strict=True):
                results[idx] = (float(logit), float(prob))

        return results


OnnxCrossEncoderReranker = OnnxBgeReranker
