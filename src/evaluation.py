# src/evaluation.py
import json
from pathlib import Path
import random
import sqlite3
import tracemalloc
from typing import Any

import numpy as np
from sklearn.decomposition import PCA  # pyright: ignore[reportMissingModuleSource]
from sklearn.preprocessing import normalize  # pyright: ignore[reportMissingModuleSource]

from src.clustering import inspect_cluster, run_clustering_sweep
from src.config import DEFAULT_MODEL_NAME, DEFAULT_RANDOM_SEED, REPORTS_DIR, get_logger
from src.db import get_db_stats
from src.embedder import get_vectors_file_path, load_embedding_matrix
from src.search import SemanticSearcher, TFIDFBaselineSearcher

logger = get_logger(__name__)

try:
    import psutil
except ImportError:
    psutil = None

try:
    import matplotlib  # pyright: ignore[reportMissingModuleSource]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
except ImportError:
    plt = None


def _get_memory_mb() -> float:
    if psutil is not None:
        return psutil.Process().memory_info().rss / (1024 * 1024)
    _, peak = tracemalloc.get_traced_memory()
    return peak / (1024 * 1024)


def _primary_category(categories_str: str) -> str:
    tokens = (categories_str or "").split()
    return tokens[0] if tokens else "unknown"


def run_full_evaluation(
    conn: sqlite3.Connection,
    k_values: list[int],
    sample_queries_count: int = 25,
    top_k: int = 5,
    random_seed: int = DEFAULT_RANDOM_SEED,
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Execute end-to-end validation for Section 6.5 and save reports/plots."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tracemalloc.start()

    db_stats = get_db_stats(conn, model_name)
    matrix, records, missing = load_embedding_matrix(conn, model_name)
    n_samples = len(records)

    valid_ks = [k for k in k_values if 2 <= k < n_samples]
    if not valid_ks:
        raise ValueError(f"No valid k values in {k_values} for n_samples={n_samples}.")

    # 1. Clustering sweep
    cluster_summaries = run_clustering_sweep(
        conn, valid_ks, random_seed=random_seed, model_name=model_name
    )
    best_run = max(cluster_summaries, key=lambda s: s.silhouette_score)

    # Inspect each cluster in the best run
    cluster_profiles = [
        inspect_cluster(conn, cid, run_id=best_run.run_id, top_n=3, model_name=model_name)
        for cid in range(best_run.k)
    ]

    # 2. Initialize searchers (SciBERT vs TF-IDF baseline)
    semantic_searcher = SemanticSearcher(conn, model_name=model_name, run_id=best_run.run_id)
    tfidf_searcher = TFIDFBaselineSearcher(conn, model_name=model_name)

    # 3. Automated Title-to-Category Precision@k & MRR@k benchmark
    rng = random.Random(random_seed)
    cat_counts: dict[str, int] = {}
    for rec in records:
        c = _primary_category(rec["categories"])
        cat_counts[c] = cat_counts.get(c, 0) + 1

    eligible = [r for r in records if cat_counts[_primary_category(r["categories"])] >= 5]
    eval_pool = rng.sample(eligible, min(sample_queries_count, len(eligible)))

    sci_precisions, sci_mrrs, sci_times = [], [], []
    tfidf_precisions, tfidf_mrrs, tfidf_times = [], [], []

    for rec in eval_pool:
        target_cat = _primary_category(rec["categories"])
        q_text = rec["title"]
        pid = int(rec["paper_id"])

        sci_hits, sci_ms = semantic_searcher.search(
            q_text, top_k=top_k, exclude_paper_id=pid, record_log=False
        )
        tf_hits, tf_ms = tfidf_searcher.search(
            q_text, top_k=top_k, exclude_paper_id=pid
        )

        sci_times.append(sci_ms)
        tfidf_times.append(tf_ms)

        sci_rel = [1 if _primary_category(h.categories) == target_cat else 0 for h in sci_hits]
        tf_rel = [1 if _primary_category(h.categories) == target_cat else 0 for h in tf_hits]

        sci_precisions.append(sum(sci_rel) / max(1, len(sci_rel)))
        tfidf_precisions.append(sum(tf_rel) / max(1, len(tf_rel)))

        sci_mrrs.append(next((1.0 / (i + 1) for i, r in enumerate(sci_rel) if r), 0.0))
        tfidf_mrrs.append(next((1.0 / (i + 1) for i, r in enumerate(tf_rel) if r), 0.0))

    # 4. Qualitative conceptual queries (lexical-gap test)
    conceptual_queries = [
        "reducing GPU memory usage when training deep neural architectures",
        "learning effective representations without human labeled training examples",
        "convergence guarantees for iterative mathematical optimization methods",
    ]
    qualitative_samples = []
    for q in conceptual_queries:
        s_res, _ = semantic_searcher.search(q, top_k=3, record_log=False)
        t_res, _ = tfidf_searcher.search(q, top_k=3)
        qualitative_samples.append(
            {
                "query": q,
                "scibert_top3": [
                    {"title": r.title, "score": round(r.similarity_score, 4), "cluster": r.cluster_id}
                    for r in s_res
                ],
                "tfidf_top3": [
                    {"title": r.title, "score": round(r.similarity_score, 4)}
                    for r in t_res
                ],
            }
        )

    # 5. Storage and memory measurements
    vec_file = get_vectors_file_path(model_name)
    vec_mb = vec_file.stat().st_size / (1024 * 1024) if vec_file.exists() else 0.0
    mem_mb = _get_memory_mb()
    tracemalloc.stop()

    report = {
        "dataset": {
            "total_papers": db_stats["papers"],
            "valid_embeddings": db_stats["embeddings"],
            "missing_vectors": missing,
            "embedding_dimension": int(matrix.shape[1]),
            "vectors_file_mb": round(vec_mb, 2),
        },
        "clustering": {
            "tested_k": [
                {
                    "k": s.k,
                    "run_id": s.run_id,
                    "silhouette_score": round(s.silhouette_score, 4),
                    "inertia": round(s.inertia, 2),
                    "duration_s": round(s.duration_seconds, 3),
                }
                for s in cluster_summaries
            ],
            "selected_k": best_run.k,
            "best_silhouette_score": round(best_run.silhouette_score, 4),
            "cluster_profiles": [
                {
                    "cluster_id": p["cluster_id"],
                    "size": p["size"],
                    "top_terms": p["top_terms"][:6],
                    "representative_title": p["papers"][0]["title"],
                }
                for p in cluster_profiles
            ],
        },
        "retrieval_benchmark": {
            "evaluated_queries": len(eval_pool),
            "top_k": top_k,
            "scibert": {
                "precision_at_k": round(float(np.mean(sci_precisions)) if sci_precisions else 0.0, 4),
                "mrr_at_k": round(float(np.mean(sci_mrrs)) if sci_mrrs else 0.0, 4),
                "avg_query_ms": round(float(np.mean(sci_times)) if sci_times else 0.0, 2),
            },
            "tfidf": {
                "precision_at_k": round(float(np.mean(tfidf_precisions)) if tfidf_precisions else 0.0, 4),
                "mrr_at_k": round(float(np.mean(tfidf_mrrs)) if tfidf_mrrs else 0.0, 4),
                "avg_query_ms": round(float(np.mean(tfidf_times)) if tfidf_times else 0.0, 2),
                "fit_seconds": round(tfidf_searcher.fit_seconds, 3),
            },
        },
        "process_memory_mb": round(mem_mb, 2),
        "qualitative_samples": qualitative_samples,
    }

    report_path = REPORTS_DIR / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 6. Generate evaluation plots for Section 6.5
    if plt is not None:
        _generate_plots(conn, best_run.run_id, matrix, records, cluster_summaries, report)

    return report


def _generate_plots(
    conn: sqlite3.Connection,
    best_run_id: int,
    matrix: np.ndarray,
    records: list[sqlite3.Row],
    cluster_summaries: list,
    report: dict[str, Any],
) -> None:
    # Plot 1: Silhouette Score vs k
    ks = [s.k for s in cluster_summaries]
    scores = [s.silhouette_score for s in cluster_summaries]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, scores, marker="o", linewidth=2, color="#1f77b4")
    ax.set_title("K-Means Silhouette Score Across Candidate Cluster Counts (k)")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "silhouette_scores.png", dpi=150)
    plt.close(fig)

    # Plot 2: 2D PCA Semantic Map colored by cluster
    rows = conn.execute(
        "SELECT paper_id, cluster_id FROM cluster_assignments WHERE run_id = ?",
        (best_run_id,),
    ).fetchall()
    cluster_lookup = {int(r["paper_id"]): int(r["cluster_id"]) for r in rows}
    labels = np.array([cluster_lookup.get(int(r["paper_id"]), -1) for r in records])

    coords = PCA(n_components=2, random_state=DEFAULT_RANDOM_SEED).fit_transform(
        normalize(matrix, norm="l2")
    )
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1], c=labels, cmap="tab10", alpha=0.75, s=22
    )
    ax.set_title(f"2D PCA Semantic Map of Abstracts (K-Means, k={report['clustering']['selected_k']})")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    fig.colorbar(scatter, ax=ax, label="Cluster ID")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cluster_projection_pca.png", dpi=150)
    plt.close(fig)

    # Plot 3: SciBERT vs TF-IDF Precision@k and MRR@k
    sci = report["retrieval_benchmark"]["scibert"]
    tf = report["retrieval_benchmark"]["tfidf"]
    metrics = ["Precision@k", "MRR@k"]
    sci_vals = [sci["precision_at_k"], sci["mrr_at_k"]]
    tf_vals = [tf["precision_at_k"], tf["mrr_at_k"]]

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(x - width / 2, sci_vals, width, label="SciBERT Semantic", color="#2ca02c")
    ax.bar(x + width / 2, tf_vals, width, label="TF-IDF Lexical Baseline", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Quality: SciBERT vs. TF-IDF Baseline")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "scibert_vs_tfidf.png", dpi=150)
    plt.close(fig)