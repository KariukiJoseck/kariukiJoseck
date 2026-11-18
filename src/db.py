# src/db.py
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Optional

from src.config import DB_PATH, ensure_directories


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    ensure_directories()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                arxiv_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                abstract TEXT NOT NULL,
                authors TEXT,
                categories TEXT,
                published_date TEXT,
                paper_url TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_papers_date
                ON papers(published_date);

            CREATE TABLE IF NOT EXISTS embeddings (
                embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(paper_id, model_name),
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cluster_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                algorithm TEXT NOT NULL,
                k INTEGER NOT NULL,
                random_seed INTEGER NOT NULL,
                silhouette_score REAL NOT NULL,
                sample_size INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS cluster_assignments (
                run_id INTEGER NOT NULL,
                paper_id INTEGER NOT NULL,
                cluster_id INTEGER NOT NULL,
                distance_to_centroid REAL NOT NULL,
                PRIMARY KEY (run_id, paper_id),
                FOREIGN KEY (run_id) REFERENCES cluster_runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_assignments_run_cluster
                ON cluster_assignments(run_id, cluster_id);

            CREATE TABLE IF NOT EXISTS query_logs (
                query_id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                result_count INTEGER NOT NULL,
                duration_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def insert_paper(conn: sqlite3.Connection, paper: dict[str, Any]) -> bool:
    """Insert a paper record. Returns True if inserted, False if duplicate."""
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO papers (
            arxiv_id, title, abstract, authors, categories,
            published_date, paper_url, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper["arxiv_id"],
            paper["title"],
            paper["abstract"],
            paper.get("authors", ""),
            paper.get("categories", ""),
            paper.get("published_date", ""),
            paper.get("paper_url", ""),
            paper.get("created_at", utc_now_iso()),
        ),
    )
    conn.commit()
    return cursor.rowcount == 1


def get_papers_without_embeddings(
    conn: sqlite3.Connection, model_name: str
) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT p.*
        FROM papers p
        LEFT JOIN embeddings e
            ON p.id = e.paper_id AND e.model_name = ?
        WHERE e.embedding_id IS NULL
        ORDER BY p.id ASC
        """,
        (model_name,),
    ).fetchall()
    return list(rows)


def get_embedding_records(
    conn: sqlite3.Connection, model_name: str
) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT e.*, p.arxiv_id, p.title, p.abstract, p.authors,
               p.categories, p.published_date, p.paper_url
        FROM embeddings e
        JOIN papers p ON p.id = e.paper_id
        WHERE e.model_name = ?
        ORDER BY e.row_index ASC
        """,
        (model_name,),
    ).fetchall()
    return list(rows)


def save_embeddings_metadata(
    conn: sqlite3.Connection,
    rows: Iterable[tuple[int, str, int, str, int, str]],
) -> None:
    with conn:
        conn.executemany(
            """
            INSERT INTO embeddings (
                paper_id, model_name, dimension, file_path, row_index, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def save_cluster_run(
    conn: sqlite3.Connection,
    algorithm: str,
    k: int,
    random_seed: int,
    silhouette_score: float,
    sample_size: int,
    model_name: str,
    assignments: list[tuple[int, int, float]],
) -> int:
    """Save cluster run and (paper_id, cluster_id, distance) rows atomically."""
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO cluster_runs (
                algorithm, k, random_seed, silhouette_score,
                sample_size, model_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                algorithm,
                k,
                random_seed,
                silhouette_score,
                sample_size,
                model_name,
                utc_now_iso(),
            ),
        )
        run_id = int(cursor.lastrowid)
        conn.executemany(
            """
            INSERT INTO cluster_assignments (
                run_id, paper_id, cluster_id, distance_to_centroid
            )
            VALUES (?, ?, ?, ?)
            """,
            [(run_id, pid, cid, dist) for pid, cid, dist in assignments],
        )
    return run_id


def get_latest_run_id(
    conn: sqlite3.Connection, model_name: Optional[str] = None
) -> Optional[int]:
    if model_name:
        row = conn.execute(
            """
            SELECT run_id FROM cluster_runs
            WHERE model_name = ?
            ORDER BY silhouette_score DESC, run_id DESC
            LIMIT 1
            """,
            (model_name,),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT run_id FROM cluster_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    return int(row["run_id"]) if row else None


def get_cluster_runs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT * FROM cluster_runs ORDER BY run_id DESC"
        ).fetchall()
    )


def log_query(
    conn: sqlite3.Connection, query_text: str, result_count: int, duration_ms: float
) -> None:
    with conn:
        conn.execute(
            """
            INSERT INTO query_logs (query_text, result_count, duration_ms, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (query_text, result_count, duration_ms, utc_now_iso()),
        )


def get_db_stats(conn: sqlite3.Connection, model_name: str) -> dict[str, int]:
    total_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    total_embeddings = conn.execute(
        "SELECT COUNT(*) FROM embeddings WHERE model_name = ?", (model_name,)
    ).fetchone()[0]
    total_runs = conn.execute("SELECT COUNT(*) FROM cluster_runs").fetchone()[0]
    total_queries = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
    return {
        "papers": int(total_papers),
        "embeddings": int(total_embeddings),
        "cluster_runs": int(total_runs),
        "queries": int(total_queries),
    }