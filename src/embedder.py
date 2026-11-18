# src/embedder.py
from dataclasses import dataclass
import gc
import importlib
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

import numpy as np
import torch

from src.config import DEFAULT_MODEL_NAME, EMBEDDINGS_DIR, get_logger
from src.db import (
    get_db_stats,
    get_embedding_records,
    get_papers_without_embeddings,
    save_embeddings_metadata,
    utc_now_iso,
)

logger = get_logger(__name__)


@dataclass
class EmbeddingStats:
    newly_encoded: int
    total_embeddings: int
    dimension: int
    duration_seconds: float
    vectors_path: Path


def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-mask-aware mean pooling across sequence tokens (Appendix D)."""
    weights = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    summed = (hidden_states * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SciBERTEmbedder:
    """Wrapper around allenai/scibert_scivocab_uncased for 768-d document vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        max_length: int = 256,
        device: Optional[str] = None,
        tokenizer: Any = None,
        encoder: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = resolve_device(device)

        if tokenizer is not None and encoder is not None:
            self.tokenizer = tokenizer
            self.encoder = encoder
        else:
            try:
                transformers = importlib.import_module("transformers")
                auto_tokenizer = transformers.AutoTokenizer
                auto_model = transformers.AutoModel
                logger.info("Loading model '%s' on device '%s'...", model_name, self.device)
                self.tokenizer = auto_tokenizer.from_pretrained(model_name)
                self.encoder = auto_model.from_pretrained(model_name)
                self.encoder.to(self.device)
                self.encoder.eval()
            except Exception as exc:
                msg = (
                    f"Failed to load transformer model '{model_name}'. "
                    "Verify internet access for first-time download, HuggingFace cache integrity, "
                    f"or local model path. Original error: {exc}"
                )
                logger.error(msg)
                raise RuntimeError(msg) from exc

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        encoded_inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=self.max_length,
        )
        encoded_inputs = {k: v.to(self.device) for k, v in encoded_inputs.items()}

        with torch.inference_mode():
            outputs = self.encoder(**encoded_inputs)
            pooled = mean_pool(outputs.last_hidden_state, encoded_inputs["attention_mask"])

        return pooled.detach().cpu().numpy().astype(np.float32)


def get_vectors_file_path(model_name: str = DEFAULT_MODEL_NAME) -> Path:
    safe_name = model_name.replace("/", "__")
    return EMBEDDINGS_DIR / f"{safe_name}_vectors.npy"


def _save_matrix_atomic(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".npy.tmp")
    with open(tmp_path, "wb") as f:
        np.save(f, matrix)
    os.replace(tmp_path, path)


def generate_embeddings(
    conn: sqlite3.Connection,
    batch_size: int = 4,
    max_length: int = 256,
    model_name: str = DEFAULT_MODEL_NAME,
    include_title: bool = False,
    embedder: Optional[SciBERTEmbedder] = None,
) -> EmbeddingStats:
    """Encode unembedded papers in mini-batches, persisting each batch incrementally."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if not (32 <= max_length <= 512):
        raise ValueError("max_length must be between 32 and 512.")

    pending = get_papers_without_embeddings(conn, model_name)
    vectors_path = get_vectors_file_path(model_name)
    existing_records = get_embedding_records(conn, model_name)

    if not pending:
        dim = int(existing_records[0]["dimension"]) if existing_records else 768
        logger.info("All papers already have embeddings for model '%s'.", model_name)
        return EmbeddingStats(
            newly_encoded=0,
            total_embeddings=len(existing_records),
            dimension=dim,
            duration_seconds=0.0,
            vectors_path=vectors_path,
        )

    full_matrix: Optional[np.ndarray] = None
    start_row = len(existing_records)
    if start_row > 0:
        existing_file = Path(existing_records[0]["file_path"])
        if not existing_file.exists():
            raise FileNotFoundError(
                f"Expected existing embedding matrix at '{existing_file}', but file is missing."
            )
        full_matrix = np.load(existing_file)
        if full_matrix.shape[0] != start_row:
            raise RuntimeError(
                f"Vector count mismatch: SQLite has {start_row} records, matrix has {full_matrix.shape[0]}."
            )

    active_embedder = embedder or SciBERTEmbedder(
        model_name=model_name, max_length=max_length
    )
    start_time = time.perf_counter()
    newly_encoded = 0

    for idx in range(0, len(pending), batch_size):
        batch_rows = pending[idx : idx + batch_size]
        batch_texts = [
            f"{row['title']}. {row['abstract']}" if include_title else row["abstract"]
            for row in batch_rows
        ]
        batch_vecs = active_embedder.encode_batch(batch_texts).astype(np.float32)
        dimension = int(batch_vecs.shape[1])

        full_matrix = (
            np.vstack([full_matrix, batch_vecs]).astype(np.float32)
            if full_matrix is not None
            else batch_vecs
        )
        _save_matrix_atomic(vectors_path, full_matrix)

        now = utc_now_iso()
        metadata_rows = [
            (
                int(row["id"]),
                model_name,
                dimension,
                str(vectors_path),
                start_row + offset,
                now,
            )
            for offset, row in enumerate(batch_rows)
        ]
        save_embeddings_metadata(conn, metadata_rows)

        start_row += len(batch_rows)
        newly_encoded += len(batch_rows)
        del batch_vecs
        gc.collect()

        logger.info(
            "Saved batch %d-%d / %d (total stored=%d)",
            idx + 1,
            min(idx + batch_size, len(pending)),
            len(pending),
            start_row,
        )

    duration = time.perf_counter() - start_time
    final_dim = int(full_matrix.shape[1]) if full_matrix is not None else 768
    logger.info(
        "Generated %d new %d-d embeddings in %.2fs (total=%d).",
        newly_encoded,
        final_dim,
        duration,
        start_row,
    )
    return EmbeddingStats(
        newly_encoded=newly_encoded,
        total_embeddings=start_row,
        dimension=final_dim,
        duration_seconds=duration,
        vectors_path=vectors_path,
    )


def load_embedding_matrix(
    conn: sqlite3.Connection, model_name: str = DEFAULT_MODEL_NAME
) -> tuple[np.ndarray, list[sqlite3.Row], int]:
    """Load embeddings aligned with paper metadata and report any unembedded papers (5.6)."""
    stats = get_db_stats(conn, model_name)
    missing_count = stats["papers"] - stats["embeddings"]
    if missing_count > 0:
        logger.warning(
            "%d papers in SQLite do not have embeddings yet for model '%s'.",
            missing_count,
            model_name,
        )

    records = get_embedding_records(conn, model_name)
    if not records:
        raise RuntimeError(
            "No embeddings available. Run 'python cli.py embed' after ingesting papers."
        )

    vectors_path = Path(records[0]["file_path"])
    if not vectors_path.exists():
        raise FileNotFoundError(
            f"Missing embedding vector file '{vectors_path}'. Re-run embedding generation."
        )

    matrix = np.load(vectors_path)
    indices = [int(r["row_index"]) for r in records]
    aligned_matrix = matrix[indices]
    return aligned_matrix, records, missing_count