# src/clustering.py
from dataclasses import dataclass
import sqlite3
import time

import numpy as np
from sklearn.cluster import KMeans  # type: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore[reportMissingModuleSource]
from sklearn.metrics import silhouette_score  # type: ignore[reportMissingModuleSource]
from sklearn.preprocessing import normalize  # type: ignore[reportMissingModuleSource]

from src.config import DEFAULT_MODEL_NAME, DEFAULT_RANDOM_SEED, get_logger
from src.db import get_latest_run_id, save_cluster_run
from src.embedder import load_embedding_matrix

logger = get_logger(__name__)


@dataclass
class ClusterRunSummary:
    """Summary of a single clustering run."""
    run_id: int
    k: int
    silhouette_score: float
    inertia: float
    sample_size: int
    duration_seconds: float


def run_clustering_sweep(
    conn: sqlite3.Connection,
    k_values: list[int],
    random_seed: int = DEFAULT_RANDOM_SEED,
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[ClusterRunSummary]:
    """Run K-Means for each candidate k and store silhouette scores & assignments."""
    if not k_values:
        raise ValueError("Provide at least one cluster count k (e.g. --k-values 4 6 8).")

    matrix, records, missing_count = load_embedding_matrix(conn, model_name)
    n_samples = matrix.shape[0]
    if missing_count > 0:
        logger.warning(
            "Proceeding with %d embedded papers (%d papers missing vectors).",
            n_samples,
            missing_count,
        )

    for k in k_values:
        if k < 2 or k >= n_samples:
            raise ValueError(
                f"Unsupported cluster count k={k} for {n_samples} samples. "
                f"Require 2 <= k < {n_samples}."
            )

    norm_vectors = normalize(matrix, norm="l2")
    paper_ids = [int(r["paper_id"]) for r in records]

    summaries: list[ClusterRunSummary] = []
    for k in k_values:
        t0 = time.perf_counter()
        kmeans = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
        labels = kmeans.fit_predict(norm_vectors)
        score = float(silhouette_score(norm_vectors, labels))

        all_distances = kmeans.transform(norm_vectors)
        assignments = [
            (paper_ids[i], int(labels[i]), float(all_distances[i, labels[i]]))
            for i in range(n_samples)
        ]

        run_id = save_cluster_run(
            conn=conn,
            algorithm="KMeans",
            k=k,
            random_seed=random_seed,
            silhouette_score=score,
            sample_size=n_samples,
            model_name=model_name,
            assignments=assignments,
        )
        elapsed = time.perf_counter() - t0
        summaries.append(
            ClusterRunSummary(
                run_id=run_id,
                k=k,
                silhouette_score=score,
                inertia=float(kmeans.inertia_),
                sample_size=n_samples,
                duration_seconds=elapsed,
            )
        )
        logger.info(
            "ClusterRun #%d | k=%d | silhouette=%.4f | inertia=%.2f | time=%.3fs",
            run_id,
            k,
            score,
            kmeans.inertia_,
            elapsed,
        )

    return summaries


def inspect_cluster(
    conn: sqlite3.Connection,
    cluster_id: int,
    run_id: int | None = None,
    top_n: int = 8,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict:
    """Return representative papers and descriptive keywords for a cluster (Use Case 6)."""
    target_run = run_id or get_latest_run_id(conn, model_name)
    if target_run is None:
        raise RuntimeError("No cluster runs found. Run 'python cli.py cluster' first.")

    rows = conn.execute(
        """
        SELECT p.id, p.arxiv_id, p.title, p.abstract, p.categories,
               p.published_date, p.paper_url, ca.distance_to_centroid
        FROM cluster_assignments ca
        JOIN papers p ON p.id = ca.paper_id
        WHERE ca.run_id = ? AND ca.cluster_id = ?
        ORDER BY ca.distance_to_centroid ASC
        """,
        (target_run, cluster_id),
    ).fetchall()

    if not rows:
        raise ValueError(f"Cluster {cluster_id} has no papers in run_id={target_run}.")

    texts = [f"{r['title']} {r['abstract']}" for r in rows]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500, ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts)
    mean_weights = np.asarray(tfidf.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    top_term_indices = mean_weights.argsort()[::-1][:8]
    top_terms = [str(terms[i]) for i in top_term_indices]

    return {
        "run_id": target_run,
        "cluster_id": cluster_id,
        "size": len(rows),
        "top_terms": top_terms,
        "papers": [dict(r) for r in rows[:top_n]],
    }