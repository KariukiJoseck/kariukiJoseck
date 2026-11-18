# src/search.py
from dataclasses import dataclass
import sqlite3
import time
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics.pairwise import cosine_similarity  # pyright: ignore[reportMissingModuleSource]

from src.config import DEFAULT_MODEL_NAME, get_logger
from src.db import get_latest_run_id, log_query
from src.embedder import SciBERTEmbedder, load_embedding_matrix
from src.preprocessing import clean_text

logger = get_logger(__name__)


@dataclass
class SearchResult:
    rank: int
    paper_id: int
    arxiv_id: str
    title: str
    abstract_preview: str
    published_date: str
    categories: str
    paper_url: str
    similarity_score: float
    cluster_id: Optional[int]


def validate_query(query: str) -> str:
    cleaned = clean_text(query)
    if not cleaned:
        raise ValueError("Search query cannot be empty. Enter a natural-language research query.")
    return cleaned


class SemanticSearcher:
    """Cosine-similarity search engine over SciBERT document embeddings."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        model_name: str = DEFAULT_MODEL_NAME,
        run_id: Optional[int] = None,
        embedder: Optional[SciBERTEmbedder] = None,
    ) -> None:
        self.conn = conn
        self.model_name = model_name
        self.matrix, self.records, self.missing_vectors = load_embedding_matrix(
            conn, model_name
        )
        self.run_id = run_id if run_id is not None else get_latest_run_id(conn, model_name)
        self.embedder = embedder or SciBERTEmbedder(model_name=model_name)

        self.cluster_map: dict[int, int] = {}
        if self.run_id is not None:
            rows = conn.execute(
                "SELECT paper_id, cluster_id FROM cluster_assignments WHERE run_id = ?",
                (self.run_id,),
            ).fetchall()
            self.cluster_map = {int(r["paper_id"]): int(r["cluster_id"]) for r in rows}

    def search(
        self,
        query: str,
        top_k: int = 5,
        exclude_paper_id: Optional[int] = None,
        record_log: bool = True,
    ) -> tuple[list[SearchResult], float]:
        cleaned_query = validate_query(query)
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        t0 = time.perf_counter()
        query_vec = self.embedder.encode_batch([cleaned_query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        ranked_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for idx in ranked_indices:
            rec = self.records[int(idx)]
            pid = int(rec["paper_id"])
            if exclude_paper_id is not None and pid == exclude_paper_id:
                continue

            abstract = rec["abstract"]
            preview = abstract[:240] + ("..." if len(abstract) > 240 else "")
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    paper_id=pid,
                    arxiv_id=rec["arxiv_id"],
                    title=rec["title"],
                    abstract_preview=preview,
                    published_date=rec["published_date"] or "",
                    categories=rec["categories"] or "",
                    paper_url=rec["paper_url"] or "",
                    similarity_score=float(scores[int(idx)]),
                    cluster_id=self.cluster_map.get(pid),
                )
            )
            if len(results) >= top_k:
                break

        duration_ms = (time.perf_counter() - t0) * 1000.0
        if record_log:
            log_query(self.conn, cleaned_query, len(results), duration_ms)

        return results, duration_ms


class TFIDFBaselineSearcher:
    """Lexical TF-IDF + cosine similarity baseline for Objective 6 comparison."""

    def __init__(self, conn: sqlite3.Connection, model_name: str = DEFAULT_MODEL_NAME) -> None:
        _, self.records, _ = load_embedding_matrix(conn, model_name)
        corpus = [r["abstract"] for r in self.records]
        t0 = time.perf_counter()
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_features=20000, ngram_range=(1, 2)
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.fit_seconds = time.perf_counter() - t0

    def search(
        self,
        query: str,
        top_k: int = 5,
        exclude_paper_id: Optional[int] = None,
    ) -> tuple[list[SearchResult], float]:
        cleaned_query = validate_query(query)
        t0 = time.perf_counter()
        q_vec = self.vectorizer.transform([cleaned_query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        ranked_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for idx in ranked_indices:
            rec = self.records[int(idx)]
            pid = int(rec["paper_id"])
            if exclude_paper_id is not None and pid == exclude_paper_id:
                continue

            abstract = rec["abstract"]
            preview = abstract[:240] + ("..." if len(abstract) > 240 else "")
            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    paper_id=pid,
                    arxiv_id=rec["arxiv_id"],
                    title=rec["title"],
                    abstract_preview=preview,
                    published_date=rec["published_date"] or "",
                    categories=rec["categories"] or "",
                    paper_url=rec["paper_url"] or "",
                    similarity_score=float(scores[int(idx)]),
                    cluster_id=None,
                )
            )
            if len(results) >= top_k:
                break

        duration_ms = (time.perf_counter() - t0) * 1000.0
        return results, duration_ms