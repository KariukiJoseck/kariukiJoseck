# cli.py
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import sys

from src.clustering import inspect_cluster, run_clustering_sweep
from src.config import DEFAULT_CATEGORIES, DEFAULT_MODEL_NAME, DEFAULT_RANDOM_SEED
from src.db import get_connection, get_db_stats, init_db
from src.embedder import generate_embeddings
from src.evaluation import run_full_evaluation
from src.ingest import run_ingestion
from src.search import SemanticSearcher


def _print_search_results(results, duration_ms: float, missing_vectors: int) -> None:
    if missing_vectors > 0:
        print(
            f"[Notice] {missing_vectors} papers lack embeddings. Run 'embed' to index all records."
        )
    print(f"\nFound {len(results)} ranked papers in {duration_ms:.2f} ms:\n" + "-" * 72)
    for res in results:
        cluster_label = (
            f"Cluster {res.cluster_id}" if res.cluster_id is not None else "Unclustered"
        )
        print(
            f"[{res.rank}] Score: {res.similarity_score:.4f} | {cluster_label} | {res.arxiv_id}"
        )
        print(f"    Title:      {res.title}")
        print(f"    Date/Cats:  {res.published_date[:10]} | {res.categories}")
        print(f"    URL:        {res.paper_url}")
        print(f"    Abstract:   {res.abstract_preview}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Semantic Mapping and Clustering of Academic Literature (NLP Pipeline)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize the SQLite database schema.")

    p_ingest = sub.add_parser(
        "ingest", help="Harvest metadata and abstracts from arXiv API."
    )
    p_ingest.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    p_ingest.add_argument("--date-from", default=None, help="Start date YYYY-MM-DD")
    p_ingest.add_argument("--date-to", default=None, help="End date YYYY-MM-DD")
    p_ingest.add_argument("--page-size", type=int, default=100)
    p_ingest.add_argument("--max-results", type=int, default=200)
    p_ingest.add_argument(
        "--resume", action="store_true", help="Resume from last checkpoint."
    )

    p_embed = sub.add_parser("embed", help="Generate SciBERT document embeddings.")
    p_embed.add_argument("--batch-size", type=int, default=4)
    p_embed.add_argument("--max-length", type=int, default=256)
    p_embed.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    p_embed.add_argument("--include-title", action="store_true")

    p_cluster = sub.add_parser(
        "cluster", help="Run K-Means and evaluate silhouette scores."
    )
    p_cluster.add_argument("--k-values", nargs="+", type=int, default=[4, 6, 8, 10])
    p_cluster.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    p_cluster.add_argument("--model-name", default=DEFAULT_MODEL_NAME)

    p_inspect = sub.add_parser(
        "inspect-cluster", help="Inspect papers & terms in a cluster."
    )
    p_inspect.add_argument("--cluster-id", type=int, required=True)
    p_inspect.add_argument("--run-id", type=int, default=None)
    p_inspect.add_argument("--top-n", type=int, default=8)

    p_search = sub.add_parser("search", help="Run a single semantic similarity query.")
    p_search.add_argument("query", help="Natural-language query string")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--run-id", type=int, default=None)

    p_inter = sub.add_parser(
        "interactive", help="Start interactive natural-language search loop."
    )
    p_inter.add_argument("--top-k", type=int, default=5)

    p_eval = sub.add_parser(
        "evaluate", help="Run full benchmark, TF-IDF comparison & plots."
    )
    p_eval.add_argument("--k-values", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    p_eval.add_argument("--sample-queries", type=int, default=25)
    p_eval.add_argument("--top-k", type=int, default=5)

    sub.add_parser("status", help="Show database counts.")

    args = parser.parse_args(argv)

    try:
        if args.command == "init-db":
            init_db()
            print("Database initialized successfully.")
            return 0

        with get_connection() as conn:
            if args.command == "status":
                print(get_db_stats(conn, DEFAULT_MODEL_NAME))
                return 0

            if args.command == "ingest":
                stats = run_ingestion(
                    conn=conn,
                    categories=args.categories,
                    date_from=args.date_from,
                    date_to=args.date_to,
                    page_size=args.page_size,
                    max_records=args.max_results,
                    resume=args.resume,
                )
                print(f"Ingestion finished: {stats}")
                return 0

            if args.command == "embed":
                stats = generate_embeddings(
                    conn=conn,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    model_name=args.model_name,
                    include_title=args.include_title,
                )
                print(f"Embedding finished: {stats}")
                return 0

            if args.command == "cluster":
                summaries = run_clustering_sweep(
                    conn=conn,
                    k_values=args.k_values,
                    random_seed=args.seed,
                    model_name=args.model_name,
                )
                print("\nK-Means Evaluation Summary:")
                for s in summaries:
                    print(
                        f"  run_id={s.run_id:<3} | k={s.k:<3} | "
                        f"silhouette={s.silhouette_score:.4f} | time={s.duration_seconds:.3f}s"
                    )
                best = max(summaries, key=lambda x: x.silhouette_score)
                print(
                    f"\nBest k={best.k} (run_id={best.run_id}, silhouette={best.silhouette_score:.4f})"
                )
                return 0

            if args.command == "inspect-cluster":
                info = inspect_cluster(
                    conn,
                    cluster_id=args.cluster_id,
                    run_id=args.run_id,
                    top_n=args.top_n,
                )
                print(
                    f"\nCluster {info['cluster_id']} (run_id={info['run_id']}, size={info['size']})"
                )
                print("Descriptive Terms:", ", ".join(info["top_terms"]))
                print("-" * 72)
                for idx, paper in enumerate(info["papers"], 1):
                    print(
                        f"[{idx}] dist={paper['distance_to_centroid']:.4f} | "
                        f"{paper['arxiv_id']} | {paper['categories']}\n"
                        f"    {paper['title']}"
                    )
                return 0

            if args.command == "search":
                searcher = SemanticSearcher(conn, run_id=args.run_id)
                results, ms = searcher.search(args.query, top_k=args.top_k)
                _print_search_results(results, ms, searcher.missing_vectors)
                return 0

            if args.command == "interactive":
                searcher = SemanticSearcher(conn)
                print("Interactive Semantic Literature Search (type 'exit' to quit)")
                while True:
                    try:
                        query = input("\nQuery> ")
                    except EOFError:
                        break
                    if query.strip().lower() in {"exit", "quit"}:
                        break
                    try:
                        results, ms = searcher.search(query, top_k=args.top_k)
                        _print_search_results(results, ms, searcher.missing_vectors)
                    except ValueError as err:
                        print(f"[Validation Error] {err}")
                return 0

            if args.command == "evaluate":
                report = run_full_evaluation(
                    conn=conn,
                    k_values=args.k_values,
                    sample_queries_count=args.sample_queries,
                    top_k=args.top_k,
                )
                print(json.dumps(report, indent=2))
                print("\nPlots and full JSON saved inside data/reports/.")
                return 0

    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())