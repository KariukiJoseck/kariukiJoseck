# dashboard.py
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.clustering import inspect_cluster
from src.config import DEFAULT_MODEL_NAME, REPORTS_DIR
from src.db import get_cluster_runs, get_connection, get_db_stats, log_query
from src.search import SemanticSearcher, TFIDFBaselineSearcher

ALLOWED_IMAGES = {
    "cluster_projection_pca.png",
    "silhouette_scores.png",
    "scibert_vs_tfidf.png",
}

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!et al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<=[.!?])\s+(?=[A-Z])"
)


def summarize_abstract(abstract: str, max_sentences: int = 3) -> dict:
    """Fast extractive TL;DR, role highlights, and keywords using TF-IDF centrality."""
    text = (abstract or "").strip()
    if not text:
        return {
            "tldr": "",
            "highlights": {},
            "keywords": [],
            "word_count": 0,
            "sentence_count": 0,
        }

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if len(s.strip()) > 15]
    if not sentences:
        sentences = [text]

    word_count = len(text.split())
    keywords: list[str] = []
    selected_indices: list[int] = []

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=300)
        tfidf_matrix = vec.fit_transform(sentences + [text])
        feature_names = vec.get_feature_names_out()

        doc_weights = tfidf_matrix[-1].toarray()[0]
        top_kw_idx = np.argsort(doc_weights)[::-1][:6]
        keywords = [str(feature_names[i]) for i in top_kw_idx if doc_weights[i] > 0]

        if len(sentences) <= max_sentences:
            selected_indices = list(range(len(sentences)))
        else:
            sent_sims = cosine_similarity(tfidf_matrix[:-1], tfidf_matrix[-1:]).flatten()
            sent_sims[0] += 0.08  # Slight lead-sentence bonus for context
            top_sent_idx = np.argsort(sent_sims)[::-1][:max_sentences]
            selected_indices = sorted(int(i) for i in top_sent_idx)
    except ValueError:
        selected_indices = list(range(min(max_sentences, len(sentences))))

    tldr = " ".join(sentences[i] for i in selected_indices)

    highlights: dict[str, str] = {}
    for s in sentences:
        low = s.lower()
        if "method" not in highlights and any(
            p in low
            for p in (
                "we propose",
                "we introduce",
                "we present",
                "our framework",
                "we develop",
            )
        ):
            highlights["method"] = s
        elif "finding" not in highlights and any(
            p in low
            for p in (
                "results show",
                "outperforms",
                "we demonstrate",
                "we prove",
                "experiments show",
                "we establish",
            )
        ):
            highlights["finding"] = s

    return {
        "tldr": tldr,
        "highlights": highlights,
        "keywords": keywords,
        "word_count": word_count,
        "sentence_count": len(sentences),
    }


def build_bibtex(paper: dict) -> str:
    """Format an arXiv paper dictionary into a clean BibTeX entry."""
    arxiv_id = paper.get("arxiv_id") or "unknown"
    authors_raw = paper.get("authors") or "Unknown"
    author_list = [a.strip() for a in authors_raw.split(",") if a.strip()]
    first_surname = author_list[0].split()[-1].lower() if author_list else "arxiv"
    first_surname = re.sub(r"[^a-z0-9]", "", first_surname) or "arxiv"
    year = (paper.get("published_date") or "2026")[:4]
    cite_key = f"{first_surname}{year}_{arxiv_id.replace('.', '_')}"
    bibtex_authors = " and ".join(author_list) if author_list else "Unknown"
    title = (paper.get("title") or "").replace("{", "").replace("}", "")
    cat_tokens = (paper.get("categories") or "cs.LG").split()
    primary_cat = cat_tokens[0] if cat_tokens else "cs.LG"
    url = paper.get("paper_url") or f"https://arxiv.org/abs/{arxiv_id}"

    return (
        f"@article{{{cite_key},\n"
        f"  title        = {{{title}}},\n"
        f"  author       = {{{bibtex_authors}}},\n"
        f"  journal      = {{arXiv preprint arXiv:{arxiv_id}}},\n"
        f"  year         = {{{year}}},\n"
        f"  primaryClass = {{{primary_cat}}},\n"
        f"  url          = {{{url}}}\n"
        f"}}"
    )


def get_paper_detail(
    conn,
    paper_id: int | None,
    arxiv_id: str | None,
    run_id: int | None,
) -> dict | None:
    """Fetch full paper metadata, cluster info, extractive summary, and BibTeX."""
    row = None
    if paper_id is not None and paper_id > 0:
        row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
    elif arxiv_id:
        row = conn.execute(
            "SELECT * FROM papers WHERE arxiv_id = ?", (arxiv_id,)
        ).fetchone()

    if row is None:
        return None

    paper = dict(row)
    pid = int(paper["id"])
    cluster_id = None
    distance_to_centroid = None
    if run_id is not None:
        crow = conn.execute(
            "SELECT cluster_id, distance_to_centroid FROM cluster_assignments WHERE run_id = ? AND paper_id = ?",
            (run_id, pid),
        ).fetchone()
        if crow is not None:
            cluster_id = int(crow["cluster_id"])
            distance_to_centroid = round(float(crow["distance_to_centroid"]), 4)

    aid = paper["arxiv_id"]
    paper["paper_id"] = pid
    paper["pdf_url"] = f"https://arxiv.org/pdf/{aid}"
    paper["cluster_id"] = cluster_id
    paper["distance_to_centroid"] = distance_to_centroid
    paper["summary"] = summarize_abstract(paper["abstract"])
    paper["bibtex"] = build_bibtex(paper)
    return paper


def find_similar_papers(
    searcher: SemanticSearcher,
    paper_id: int | None,
    arxiv_id: str | None,
    top_k: int = 5,
) -> dict:
    """Instant (<5ms) nearest-neighbor search using pre-computed SciBERT vectors."""
    t0 = time.perf_counter()
    target_idx = None
    for idx, rec in enumerate(searcher.records):
        if paper_id is not None and paper_id > 0 and int(rec["paper_id"]) == paper_id:
            target_idx = idx
            break
        if arxiv_id and rec["arxiv_id"] == arxiv_id:
            target_idx = idx
            break

    if target_idx is None:
        return {"results": [], "duration_ms": 0.0}

    target_pid = int(searcher.records[target_idx]["paper_id"])
    target_vec = searcher.matrix[target_idx : target_idx + 1]
    scores = cosine_similarity(target_vec, searcher.matrix)[0]
    ranked_indices = np.argsort(scores)[::-1]

    results = []
    for idx in ranked_indices:
        rec = searcher.records[int(idx)]
        pid = int(rec["paper_id"])
        if pid == target_pid:
            continue
        abstract = rec["abstract"] or ""
        results.append(
            {
                "rank": len(results) + 1,
                "paper_id": pid,
                "arxiv_id": rec["arxiv_id"],
                "title": rec["title"],
                "abstract_preview": abstract[:220]
                + ("..." if len(abstract) > 220 else ""),
                "published_date": rec["published_date"] or "",
                "categories": rec["categories"] or "",
                "paper_url": rec["paper_url"] or "",
                "similarity_score": round(float(scores[int(idx)]), 4),
                "cluster_id": searcher.cluster_map.get(pid),
            }
        )
        if len(results) >= top_k:
            break

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"results": results, "duration_ms": duration_ms}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Semantic Literature Explorer (SciBERT + K-Means)</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --ink: #1e293b;
    --title-ink: #0f172a;
    --abstract-ink: #334155;
    --muted: #64748b;
    --primary: #1d4ed8;
    --primary-hover: #1e40af;
    --accent: #0f766e;
    --border: #e2e8f0;
    --header-bg: #0f172a;
    --input-bg: #ffffff;
    --input-border: #cbd5e1;
    --chip-bg: #e2e8f0;
    --chip-hover: #cbd5e1;
    --mini-bg: #f1f5f9;
    --mini-hover: #e2e8f0;
    --mini-primary-bg: #eff6ff;
    --mini-primary-border: #bfdbfe;
    --mini-primary-ink: #1d4ed8;
    --mini-primary-hover: #dbeafe;
    --badge-bg: #dbeafe;
    --badge-ink: #1e40af;
    --badge-green-bg: #dcfce7;
    --badge-green-ink: #166534;
    --badge-amber-bg: #fef3c7;
    --badge-amber-ink: #92400e;
    --summary-bg: #f0fdf4;
    --summary-border: #bbf7d0;
    --summary-head: #166534;
    --bib-bg: #0f172a;
    --bib-ink: #e2e8f0;
  }

  html[data-theme="dark"] {
    --bg: #0b1120;
    --card: #111827;
    --ink: #e2e8f0;
    --title-ink: #f8fafc;
    --abstract-ink: #cbd5e1;
    --muted: #94a3b8;
    --primary: #3b82f6;
    --primary-hover: #2563eb;
    --accent: #14b8a6;
    --border: #1e293b;
    --header-bg: #020617;
    --input-bg: #0f172a;
    --input-border: #334155;
    --chip-bg: #1e293b;
    --chip-hover: #334155;
    --mini-bg: #1e293b;
    --mini-hover: #334155;
    --mini-primary-bg: #172554;
    --mini-primary-border: #1e40af;
    --mini-primary-ink: #93c5fd;
    --mini-primary-hover: #1e3a8a;
    --badge-bg: #1e3a8a;
    --badge-ink: #bfdbfe;
    --badge-green-bg: #064e3b;
    --badge-green-ink: #a7f3d0;
    --badge-amber-bg: #451a03;
    --badge-amber-ink: #fcd34d;
    --summary-bg: #052e16;
    --summary-border: #166534;
    --summary-head: #86efac;
    --bib-bg: #020617;
    --bib-ink: #e2e8f0;
  }

  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--ink); transition: background 0.15s ease, color 0.15s ease; }
  a { color: var(--primary); }
  header { background: var(--header-bg); color: #fff; padding: 18px 28px; display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }
  header h1 { margin: 0; font-size: 1.25rem; }
  header span { font-size: 0.85rem; color: #94a3b8; }
  .header-right { display: flex; align-items: center; gap: 12px; }
  .theme-btn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 7px 12px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
  .theme-btn:hover { background: #334155; }

  main { max-width: 1220px; margin: 22px auto; padding: 0 18px; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .stat { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .stat .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--title-ink); }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 2px solid var(--border); padding-bottom: 8px; flex-wrap: wrap; }
  .tab { border: none; background: transparent; padding: 8px 16px; font-weight: 600; cursor: pointer; border-radius: 6px; color: var(--muted); }
  .tab:hover { background: var(--chip-bg); color: var(--ink); }
  .tab.active { background: var(--primary); color: #fff; }
  .panel { display: none; }
  .panel.active { display: block; }
  .search-box { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  input[type="text"] { flex: 1; min-width: 260px; padding: 10px 12px; border: 1px solid var(--input-border); background: var(--input-bg); color: var(--ink); border-radius: 6px; font-size: 0.95rem; }
  select, button.btn { padding: 10px 16px; border-radius: 6px; font-size: 0.92rem; cursor: pointer; border: 1px solid var(--input-border); background: var(--input-bg); color: var(--ink); }
  button.btn { background: var(--primary); color: #fff; border: none; font-weight: 600; }
  button.btn:hover { background: var(--primary-hover); }
  .chips { margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 0.82rem; color: var(--muted); }
  .chip { background: var(--chip-bg); border: none; border-radius: 999px; padding: 4px 10px; cursor: pointer; color: var(--ink); font-size: 0.8rem; }
  .chip:hover { background: var(--chip-hover); }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 880px) { .cols { grid-template-columns: 1fr; } }
  .col-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .col-card h2 { margin-top: 0; font-size: 1.05rem; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .paper { border-top: 1px solid var(--border); padding: 12px 0; }
  .paper:first-of-type { border-top: none; }
  .paper-title { font-weight: 600; color: var(--title-ink); margin-bottom: 4px; cursor: pointer; }
  .paper-title:hover { color: var(--primary); text-decoration: underline; }
  .meta { font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .badge { background: var(--badge-bg); color: var(--badge-ink); padding: 2px 7px; border-radius: 5px; font-weight: 600; }
  .badge.green { background: var(--badge-green-bg); color: var(--badge-green-ink); }
  .abstract { font-size: 0.86rem; color: var(--abstract-ink); line-height: 1.45; }
  .paper-actions { margin-top: 8px; display: flex; gap: 8px; flex-wrap: wrap; }
  .mini-btn { background: var(--mini-bg); border: 1px solid var(--input-border); color: var(--ink); padding: 4px 10px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; cursor: pointer; text-decoration: none; display: inline-block; }
  .mini-btn:hover { background: var(--mini-hover); }
  .mini-btn.primary { background: var(--mini-primary-bg); border-color: var(--mini-primary-border); color: var(--mini-primary-ink); }
  .mini-btn.primary:hover { background: var(--mini-primary-hover); }
  .mini-btn.saved { background: var(--badge-amber-bg); border-color: #f59e0b; color: var(--badge-amber-ink); }
  .mini-btn.speaking { background: var(--badge-green-bg); border-color: #16a34a; color: var(--badge-green-ink); }
  .plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
  .plot-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
  .plot-card img { max-width: 100%; border-radius: 6px; background: #ffffff; padding: 6px; }
  .err { color: #ef4444; font-weight: 600; margin-top: 8px; }

  /* Paper Detail & Similar Papers Modal */
  .modal-backdrop { display: none; position: fixed; inset: 0; background: rgba(2, 6, 23, 0.65); z-index: 999; align-items: center; justify-content: center; padding: 18px; }
  .modal-backdrop.open { display: flex; }
  .modal-box { background: var(--card); color: var(--ink); border: 1px solid var(--border); border-radius: 12px; max-width: 840px; width: 100%; max-height: 88vh; overflow-y: auto; padding: 22px 26px; box-shadow: 0 20px 45px rgba(0,0,0,0.3); }
  .modal-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
  .modal-close { border: 1px solid var(--input-border); background: var(--mini-bg); color: var(--ink); border-radius: 6px; padding: 6px 11px; cursor: pointer; font-weight: 700; font-size: 0.95rem; }
  .modal-close:hover { background: var(--mini-hover); }
  .summary-box { background: var(--summary-bg); border: 1px solid var(--summary-border); border-radius: 8px; padding: 12px 14px; margin: 14px 0; }
  .summary-box h4 { margin: 0 0 6px 0; color: var(--summary-head); font-size: 0.9rem; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .kw-pill { display: inline-block; background: var(--chip-bg); color: var(--ink); padding: 2px 8px; border-radius: 999px; font-size: 0.76rem; margin: 4px 4px 0 0; font-weight: 600; }
  .bib-box { background: var(--bib-bg); color: var(--bib-ink); border: 1px solid var(--border); padding: 12px; border-radius: 8px; font-family: Consolas, monospace; font-size: 0.78rem; white-space: pre-wrap; margin-top: 8px; }
  .sim-item { border-top: 1px solid var(--border); padding: 10px 0; }
  .sim-item:first-child { border-top: none; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Semantic Literature Mapping &amp; Clustering Dashboard</h1>
    <span>SciBERT (allenai/scibert_scivocab_uncased) + K-Means + TF-IDF Baseline</span>
  </div>
  <div class="header-right">
    <span id="statusBadge">Loading...</span>
    <button id="themeToggleBtn" class="theme-btn" onclick="toggleTheme()">Dark Mode</button>
  </div>
</header>

<main>
  <div class="stats" id="statsBar"></div>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('search', this)">Semantic Search &amp; Baseline</button>
    <button class="tab" onclick="switchTab('clusters', this)">Cluster Explorer</button>
    <button class="tab" onclick="switchTab('saved', this)">Reading List (<span id="savedCountBadge">0</span>)</button>
    <button class="tab" onclick="switchTab('reports', this)">Evaluation Plots &amp; Metrics</button>
  </div>

  <section id="tab-search" class="panel active">
    <div class="search-box">
      <div class="row">
        <input id="queryInput" type="text" placeholder="Enter a natural-language research query..." />
        <select id="topK">
          <option value="5" selected>Top 5</option>
          <option value="8">Top 8</option>
          <option value="10">Top 10</option>
        </select>
        <button class="btn" onclick="runSearch()">Search</button>
      </div>
      <div class="chips">
        <span>Try:</span>
        <button class="chip" onclick="useQuery(this.innerText)">reducing memory footprint of large language models</button>
        <button class="chip" onclick="useQuery(this.innerText)">convergence guarantees for iterative mathematical optimization methods</button>
        <button class="chip" onclick="useQuery(this.innerText)">learning effective representations without human labeled training examples</button>
      </div>
      <div id="searchErr" class="err"></div>
    </div>
    <div class="cols">
      <div class="col-card">
        <h2><span>SciBERT Semantic Results</span><span id="sciTime" style="font-size:0.82rem;color:var(--muted);"></span></h2>
        <div id="sciResults"><p style="color:var(--muted);">Submit a query to view ranked semantic results.</p></div>
      </div>
      <div class="col-card">
        <h2><span>TF-IDF Lexical Baseline</span><span id="tfidfTime" style="font-size:0.82rem;color:var(--muted);"></span></h2>
        <div id="tfidfResults"><p style="color:var(--muted);">Side-by-side lexical comparison appears here.</p></div>
      </div>
    </div>
  </section>

  <section id="tab-clusters" class="panel">
    <div class="search-box">
      <div class="row" id="clusterButtons"></div>
    </div>
    <div class="col-card" id="clusterDetail">Select a cluster above to inspect its themes and centroid-nearest papers.</div>
  </section>

  <section id="tab-saved" class="panel">
    <div class="col-card">
      <h2>
        <span>Saved Reading List</span>
        <span style="display:flex; gap:8px; flex-wrap:wrap;">
          <button class="mini-btn primary" onclick="exportBookmarksCsv()">Export CSV</button>
          <button class="mini-btn" onclick="clearBookmarks()">Clear All</button>
        </span>
      </h2>
      <div id="savedList"><p style="color:var(--muted);">No papers bookmarked yet. Click "Save" on any paper to build your reading list.</p></div>
    </div>
  </section>

  <section id="tab-reports" class="panel">
    <div class="plots">
      <div class="plot-card"><h3>2D PCA Semantic Map</h3><img src="/reports/cluster_projection_pca.png" alt="PCA Map" /></div>
      <div class="plot-card"><h3>Silhouette Score vs. k</h3><img src="/reports/silhouette_scores.png" alt="Silhouette" /></div>
      <div class="plot-card"><h3>SciBERT vs. TF-IDF Benchmark</h3><img src="/reports/scibert_vs_tfidf.png" alt="Benchmark" /></div>
    </div>
  </section>
</main>

<div id="paperModal" class="modal-backdrop" onclick="if(event.target===this) closePaperModal()">
  <div class="modal-box">
    <div class="modal-head">
      <div>
        <h2 id="mTitle" style="margin:0 0 6px 0; font-size:1.15rem; color:var(--title-ink);">Loading...</h2>
        <div id="mMeta" class="meta"></div>
      </div>
      <button class="modal-close" onclick="closePaperModal()" title="Close (Esc)">X</button>
    </div>

    <div id="mAuthors" style="font-size:0.84rem; color:var(--muted); margin-top:10px;"></div>

    <div class="summary-box">
      <h4>
        <span>Auto Extractive Summary (TL;DR) <span id="mStats" style="font-weight:400; font-size:0.78rem;"></span></span>
        <button id="mListenBtn" class="mini-btn primary" onclick="toggleSummarySpeech()">Listen to Summary</button>
      </h4>
      <div id="mTldr" style="font-size:0.88rem; line-height:1.5; color:var(--ink);"></div>
      <div id="mHighlights" style="font-size:0.82rem; color:var(--abstract-ink); margin-top:8px;"></div>
      <div id="mKeywords" style="margin-top:6px;"></div>
    </div>

    <div style="margin:12px 0;">
      <strong style="font-size:0.88rem;">Full Abstract</strong>
      <p id="mAbstract" class="abstract" style="margin:6px 0;"></p>
    </div>

    <div class="paper-actions" style="margin:14px 0;">
      <a id="mArxivLink" href="#" target="_blank" rel="noopener" class="mini-btn primary">Open arXiv</a>
      <a id="mPdfLink" href="#" target="_blank" rel="noopener" class="mini-btn">Open PDF</a>
      <button id="mSaveBtn" class="mini-btn" onclick="toggleModalBookmark()">Save to Reading List</button>
      <button class="mini-btn" onclick="copyBibtex()">Copy BibTeX</button>
      <button class="mini-btn primary" onclick="loadSimilarInModal()">Find Similar Papers</button>
      <span id="mCopyMsg" style="font-size:0.78rem; color:var(--summary-head); align-self:center; font-weight:600;"></span>
    </div>

    <pre id="mBibtex" class="bib-box" style="display:none;"></pre>

    <div id="mSimilarSection" style="margin-top:16px; display:none;">
      <h4 style="margin:0 0 8px 0; font-size:0.95rem;">
        Conceptually Similar Papers
        <span id="mSimTime" style="font-weight:400; color:var(--muted); font-size:0.8rem;"></span>
      </h4>
      <div id="mSimilarList"></div>
    </div>
  </div>
</div>

<script>
const THEME_KEY = 'slm_theme';
const BOOKMARKS_KEY = 'slm_bookmarks';

let activePaper = { paperId: null, arxivId: null };
let activePaperDetail = null;
let activeBibtex = "";
let activeSummarySpeechText = "";
let isSpeaking = false;
const paperCache = {};

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function paperKey(p) {
  if (p && p.arxiv_id) return String(p.arxiv_id);
  if (p && (p.paper_id || p.id)) return 'id_' + String(p.paper_id || p.id);
  return '';
}

function cachePaper(p, extraClusterId = null) {
  const key = paperKey(p);
  if (!key) return '';
  const abstractText = p.abstract_preview || (p.abstract ? String(p.abstract).slice(0, 240) + (p.abstract.length > 240 ? '...' : '') : '');
  paperCache[key] = {
    paper_id: p.paper_id || p.id || 0,
    arxiv_id: p.arxiv_id || '',
    title: p.title || '',
    categories: p.categories || '',
    published_date: p.published_date || '',
    paper_url: p.paper_url || (p.arxiv_id ? `https://arxiv.org/abs/${p.arxiv_id}` : ''),
    abstract_preview: abstractText,
    cluster_id: p.cluster_id !== undefined ? p.cluster_id : extraClusterId
  };
  return key;
}

/* ---------- Dark Mode ---------- */
function applyTheme(theme) {
  const dark = theme === 'dark';
  if (dark) {
    document.documentElement.setAttribute('data-theme', 'dark');
  } else {
    document.documentElement.removeAttribute('data-theme');
  }
  const btn = document.getElementById('themeToggleBtn');
  if (btn) btn.innerText = dark ? 'Light Mode' : 'Dark Mode';
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  const next = current === 'dark' ? 'light' : 'dark';
  localStorage.setItem(THEME_KEY, next);
  applyTheme(next);
}

/* ---------- Bookmarks / Reading List ---------- */
function getBookmarks() {
  try {
    const raw = localStorage.getItem(BOOKMARKS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveBookmarks(list) {
  localStorage.setItem(BOOKMARKS_KEY, JSON.stringify(list));
  updateBookmarkUI();
}

function isBookmarked(key) {
  if (!key) return false;
  return getBookmarks().some(item => paperKey(item) === key);
}

function toggleBookmarkByKey(key) {
  const p = paperCache[key];
  if (!p) return;
  let list = getBookmarks();
  const idx = list.findIndex(item => paperKey(item) === key);
  if (idx >= 0) {
    list.splice(idx, 1);
  } else {
    list.unshift({ ...p, saved_at: new Date().toISOString() });
  }
  saveBookmarks(list);
}

function toggleModalBookmark() {
  if (!activePaperDetail) return;
  const key = cachePaper(activePaperDetail);
  toggleBookmarkByKey(key);
}

function clearBookmarks() {
  saveBookmarks([]);
}

function updateBookmarkUI() {
  const list = getBookmarks();
  const badge = document.getElementById('savedCountBadge');
  if (badge) badge.innerText = String(list.length);

  document.querySelectorAll('[data-save-key]').forEach(btn => {
    const k = btn.getAttribute('data-save-key');
    const saved = isBookmarked(k);
    btn.classList.toggle('saved', saved);
    btn.innerText = saved ? '★ Saved' : '☆ Save';
  });

  const modalSaveBtn = document.getElementById('mSaveBtn');
  if (modalSaveBtn && activePaperDetail) {
    const saved = isBookmarked(paperKey(activePaperDetail));
    modalSaveBtn.classList.toggle('saved', saved);
    modalSaveBtn.innerText = saved ? '★ Saved in Reading List' : '☆ Save to Reading List';
  }

  renderBookmarks();
}

function renderBookmarks() {
  const container = document.getElementById('savedList');
  if (!container) return;
  const list = getBookmarks();
  if (!list.length) {
    container.innerHTML = '<p style="color:var(--muted);">No papers bookmarked yet. Click "☆ Save" on any paper to build your reading list.</p>';
    return;
  }

  container.innerHTML = list.map((p, idx) => {
    const key = cachePaper(p);
    const pid = p.paper_id || 0;
    const aid = esc(p.arxiv_id);
    return `
      <div class="paper">
        <div class="paper-title" onclick="openPaperModal(${pid}, '${aid}', false)">#${idx + 1} ${esc(p.title)}</div>
        <div class="meta">
          ${p.cluster_id !== null && p.cluster_id !== undefined ? `<span class="badge">Cluster ${p.cluster_id}</span>` : ''}
          <span>${aid}</span>
          <span>${esc(p.categories)}</span>
          <span>${esc((p.published_date || '').slice(0, 10))}</span>
          <a href="${esc(p.paper_url)}" target="_blank" rel="noopener">arXiv</a>
        </div>
        <div class="abstract">${esc(p.abstract_preview)}</div>
        <div class="paper-actions">
          <button class="mini-btn primary" onclick="openPaperModal(${pid}, '${aid}', false)">Summary &amp; BibTeX</button>
          <button class="mini-btn" onclick="openPaperModal(${pid}, '${aid}', true)">Find Similar</button>
          <button class="mini-btn" onclick="toggleBookmarkByKey('${esc(key)}')">Remove</button>
        </div>
      </div>
    `;
  }).join('');
}

function exportBookmarksCsv() {
  const list = getBookmarks();
  if (!list.length) {
    alert('Your Reading List is empty.');
    return;
  }
  const csvCell = v => '"' + String(v || '').replaceAll('"', '""') + '"';
  const rows = [['Title', 'arXiv ID', 'Categories', 'Published Date', 'Cluster', 'URL']];
  for (const p of list) {
    rows.push([
      p.title || '',
      p.arxiv_id || '',
      p.categories || '',
      (p.published_date || '').slice(0, 10),
      p.cluster_id !== null && p.cluster_id !== undefined ? `Cluster ${p.cluster_id}` : '',
      p.paper_url || ''
    ]);
  }
  const csv = rows.map(r => r.map(csvCell).join(',')).join('\\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'reading_list.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

/* ---------- Listen to Summary (Web Speech API) ---------- */
function stopSummarySpeech() {
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
  isSpeaking = false;
  const btn = document.getElementById('mListenBtn');
  if (btn) {
    btn.classList.remove('speaking');
    btn.innerText = 'Listen to Summary';
  }
}

function toggleSummarySpeech() {
  if (!('speechSynthesis' in window)) {
    alert('Text-to-speech is not supported in this browser.');
    return;
  }
  if (isSpeaking) {
    stopSummarySpeech();
    return;
  }
  if (!activeSummarySpeechText) return;

  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(activeSummarySpeechText);
  utter.rate = 1.0;
  utter.onend = () => stopSummarySpeech();
  utter.onerror = () => stopSummarySpeech();

  isSpeaking = true;
  const btn = document.getElementById('mListenBtn');
  if (btn) {
    btn.classList.add('speaking');
    btn.innerText = 'Stop Audio';
  }
  window.speechSynthesis.speak(utter);
}

/* ---------- Navigation & Existing Endpoints ---------- */
function paperRefParams(paperId, arxivId) {
  if (paperId) return `paper_id=${encodeURIComponent(paperId)}`;
  return `arxiv_id=${encodeURIComponent(arxivId || '')}`;
}

function switchTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}

function useQuery(q) {
  document.getElementById('queryInput').value = q;
  runSearch();
}

async function loadOverview() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  const s = data.db_stats;
  const r = data.validation_report || {};
  const cl = r.clustering || {};
  const bm = r.retrieval_benchmark || {};
  document.getElementById('statusBadge').innerText = `${s.papers} Papers Indexed | Local Mode`;

  const cards = [
    ['Stored Papers', s.papers],
    ['768-d Embeddings', s.embeddings],
    ['Optimal Clusters (k)', cl.selected_k || '-'],
    ['Best Silhouette', cl.best_silhouette_score || '-'],
    ['SciBERT MRR@5', bm.scibert ? bm.scibert.mrr_at_k : '-'],
    ['TF-IDF MRR@5', bm.tfidf ? bm.tfidf.mrr_at_k : '-']
  ];
  document.getElementById('statsBar').innerHTML = cards.map(
    ([l, v]) => `<div class="stat"><div class="label">${esc(l)}</div><div class="val">${esc(v)}</div></div>`
  ).join('');

  const k = cl.selected_k || 4;
  const btns = [];
  for (let i = 0; i < k; i++) {
    btns.push(`<button class="btn" onclick="loadCluster(${i})">Cluster ${i}</button>`);
  }
  document.getElementById('clusterButtons').innerHTML = btns.join('');
  loadCluster(0);
}

function renderPapers(list, showCluster) {
  if (!list.length) return '<p>No matches found.</p>';
  return list.map(p => {
    const key = cachePaper(p);
    const pid = p.paper_id || p.id || 0;
    const aid = esc(p.arxiv_id);
    const saved = isBookmarked(key);
    return `
      <div class="paper">
        <div class="paper-title" onclick="openPaperModal(${pid}, '${aid}', false)">#${p.rank} ${esc(p.title)}</div>
        <div class="meta">
          <span class="badge green">Score: ${Number(p.similarity_score).toFixed(4)}</span>
          ${showCluster && p.cluster_id !== null ? `<span class="badge">Cluster ${p.cluster_id}</span>` : ''}
          <span>${aid}</span>
          <span>${esc(p.categories)}</span>
          <span>${esc((p.published_date || '').slice(0, 10))}</span>
          <a href="${esc(p.paper_url)}" target="_blank" rel="noopener">arXiv</a>
        </div>
        <div class="abstract">${esc(p.abstract_preview)}</div>
        <div class="paper-actions">
          <button class="mini-btn primary" onclick="openPaperModal(${pid}, '${aid}', false)">Summary &amp; BibTeX</button>
          <button class="mini-btn" onclick="openPaperModal(${pid}, '${aid}', true)">Find Similar</button>
          <button class="mini-btn ${saved ? 'saved' : ''}" data-save-key="${esc(key)}" onclick="toggleBookmarkByKey('${esc(key)}')">${saved ? '★ Saved' : '☆ Save'}</button>
        </div>
      </div>
    `;
  }).join('');
}

async function runSearch() {
  const q = document.getElementById('queryInput').value.trim();
  const topK = document.getElementById('topK').value;
  const errEl = document.getElementById('searchErr');
  errEl.innerText = '';
  if (!q) {
    errEl.innerText = 'Please enter a non-empty natural-language query.';
    return;
  }
  document.getElementById('sciResults').innerHTML = '<p>Encoding query with SciBERT...</p>';
  const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&top_k=${encodeURIComponent(topK)}`);
  const data = await res.json();
  if (!res.ok) {
    errEl.innerText = data.error || 'Search failed.';
    return;
  }
  document.getElementById('sciTime').innerText = `${data.scibert.latency_ms.toFixed(1)} ms`;
  document.getElementById('tfidfTime').innerText = `${data.tfidf.latency_ms.toFixed(1)} ms`;
  document.getElementById('sciResults').innerHTML = renderPapers(data.scibert.results, true);
  document.getElementById('tfidfResults').innerHTML = renderPapers(data.tfidf.results, false);
}

async function loadCluster(cid) {
  const res = await fetch(`/api/cluster?cluster_id=${cid}`);
  const data = await res.json();
  if (!res.ok) {
    document.getElementById('clusterDetail').innerHTML = `<p class="err">${esc(data.error)}</p>`;
    return;
  }
  const items = data.papers.map((p, idx) => {
    const key = cachePaper(p, data.cluster_id);
    const pid = p.paper_id || p.id || 0;
    const aid = esc(p.arxiv_id);
    const saved = isBookmarked(key);
    return `
      <div class="paper">
        <div class="paper-title" onclick="openPaperModal(${pid}, '${aid}', false)">[${idx + 1}] ${esc(p.title)}</div>
        <div class="meta">
          <span class="badge">Centroid Dist: ${Number(p.distance_to_centroid).toFixed(4)}</span>
          <span>${aid}</span>
          <span>${esc(p.categories)}</span>
          <a href="${esc(p.paper_url)}" target="_blank" rel="noopener">arXiv</a>
        </div>
        <div class="abstract">${esc((p.abstract || '').slice(0, 240))}...</div>
        <div class="paper-actions">
          <button class="mini-btn primary" onclick="openPaperModal(${pid}, '${aid}', false)">Summary &amp; BibTeX</button>
          <button class="mini-btn" onclick="openPaperModal(${pid}, '${aid}', true)">Find Similar</button>
          <button class="mini-btn ${saved ? 'saved' : ''}" data-save-key="${esc(key)}" onclick="toggleBookmarkByKey('${esc(key)}')">${saved ? '★ Saved' : '☆ Save'}</button>
        </div>
      </div>
    `;
  }).join('');

  document.getElementById('clusterDetail').innerHTML = `
    <h2>Cluster ${data.cluster_id} (${data.size} papers | run_id=${data.run_id})</h2>
    <p><strong>Top Terms:</strong> ${esc(data.top_terms.join(', '))}</p>
    ${items}
  `;
}

async function openPaperModal(paperId, arxivId, autoSimilar = false) {
  stopSummarySpeech();
  activePaper = { paperId: paperId || null, arxivId: arxivId || null };
  activePaperDetail = null;
  activeSummarySpeechText = "";

  document.getElementById('paperModal').classList.add('open');
  document.getElementById('mTitle').innerText = 'Loading paper details...';
  document.getElementById('mMeta').innerHTML = '';
  document.getElementById('mAuthors').innerText = '';
  document.getElementById('mTldr').innerText = '';
  document.getElementById('mStats').innerText = '';
  document.getElementById('mHighlights').innerHTML = '';
  document.getElementById('mKeywords').innerHTML = '';
  document.getElementById('mAbstract').innerText = '';
  document.getElementById('mCopyMsg').innerText = '';
  document.getElementById('mBibtex').style.display = 'none';
  document.getElementById('mSimilarSection').style.display = 'none';

  const res = await fetch(`/api/paper?${paperRefParams(paperId, arxivId)}`);
  const p = await res.json();
  if (!res.ok) {
    document.getElementById('mTitle').innerText = p.error || 'Failed to load paper.';
    return;
  }

  activePaper = { paperId: p.paper_id, arxivId: p.arxiv_id };
  activePaperDetail = p;
  cachePaper(p);
  activeBibtex = p.bibtex || '';

  document.getElementById('mTitle').innerText = p.title;
  document.getElementById('mMeta').innerHTML =
    `<span class="badge">${esc(p.arxiv_id)}</span>` +
    (p.cluster_id !== null ? `<span class="badge green">Cluster ${p.cluster_id} (Dist: ${p.distance_to_centroid})</span>` : '') +
    `<span>${esc(p.categories)}</span>` +
    `<span>${esc((p.published_date || '').slice(0, 10))}</span>`;

  document.getElementById('mAuthors').innerHTML = `<strong>Authors:</strong> ${esc(p.authors || 'N/A')}`;

  const sum = p.summary || {};
  const tldrText = sum.tldr || p.abstract;
  document.getElementById('mTldr').innerText = tldrText;
  activeSummarySpeechText = `${p.title}. Summary: ${tldrText}`;

  if (sum.word_count) {
    document.getElementById('mStats').innerText = `(${sum.word_count} words | ${sum.sentence_count} sentences)`;
  }

  let hlHtml = '';
  if (sum.highlights && sum.highlights.method) {
    hlHtml += `<div><strong>Method:</strong> ${esc(sum.highlights.method)}</div>`;
  }
  if (sum.highlights && sum.highlights.finding) {
    hlHtml += `<div style="margin-top:4px;"><strong>Findings:</strong> ${esc(sum.highlights.finding)}</div>`;
  }
  document.getElementById('mHighlights').innerHTML = hlHtml;

  const kws = sum.keywords || [];
  document.getElementById('mKeywords').innerHTML = kws.map(k => `<span class="kw-pill">${esc(k)}</span>`).join('');

  document.getElementById('mAbstract').innerText = p.abstract;
  document.getElementById('mArxivLink').href = p.paper_url || `https://arxiv.org/abs/${p.arxiv_id}`;
  document.getElementById('mPdfLink').href = p.pdf_url;
  document.getElementById('mBibtex').innerText = activeBibtex;
  updateBookmarkUI();

  if (autoSimilar) {
    await loadSimilarInModal();
  }
}

function closePaperModal() {
  stopSummarySpeech();
  document.getElementById('paperModal').classList.remove('open');
}

async function copyBibtex() {
  const bibEl = document.getElementById('mBibtex');
  bibEl.style.display = bibEl.style.display === 'none' ? 'block' : 'none';
  try {
    await navigator.clipboard.writeText(activeBibtex);
    document.getElementById('mCopyMsg').innerText = 'BibTeX copied to clipboard!';
  } catch {
    document.getElementById('mCopyMsg').innerText = 'BibTeX displayed below.';
  }
}

async function loadSimilarInModal() {
  const sec = document.getElementById('mSimilarSection');
  const list = document.getElementById('mSimilarList');
  sec.style.display = 'block';
  list.innerHTML = '<p style="color:var(--muted);">Finding nearest semantic neighbors...</p>';

  const res = await fetch(`/api/similar?${paperRefParams(activePaper.paperId, activePaper.arxivId)}&top_k=5`);
  const data = await res.json();
  if (!res.ok) {
    list.innerHTML = `<p class="err">${esc(data.error || 'Could not compute similar papers.')}</p>`;
    return;
  }

  document.getElementById('mSimTime').innerText = `(${data.duration_ms} ms)`;
  list.innerHTML = (data.results || []).map(r => {
    const key = cachePaper(r);
    const saved = isBookmarked(key);
    return `
      <div class="sim-item">
        <div class="paper-title" onclick="openPaperModal(${r.paper_id}, '${esc(r.arxiv_id)}', false)">
          #${r.rank} ${esc(r.title)}
        </div>
        <div class="meta">
          <span class="badge green">Similarity: ${Number(r.similarity_score).toFixed(4)}</span>
          ${r.cluster_id !== null ? `<span class="badge">Cluster ${r.cluster_id}</span>` : ''}
          <span>${esc(r.arxiv_id)}</span>
          <span>${esc(r.categories)}</span>
        </div>
        <div class="abstract">${esc(r.abstract_preview)}</div>
        <div class="paper-actions">
          <button class="mini-btn ${saved ? 'saved' : ''}" data-save-key="${esc(key)}" onclick="toggleBookmarkByKey('${esc(key)}')">${saved ? '★ Saved' : '☆ Save'}</button>
        </div>
      </div>
    `;
  }).join('') || '<p>No similar papers found.</p>';
}

document.getElementById('queryInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch();
});

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closePaperModal();
});

applyTheme(localStorage.getItem(THEME_KEY) || 'light');
updateBookmarkUI();
loadOverview();
</script>
</body>
</html>
"""


class DashboardApp:
    def __init__(self) -> None:
        with get_connection() as conn:
            self.semantic_searcher = SemanticSearcher(conn, model_name=DEFAULT_MODEL_NAME)
            self.tfidf_searcher = TFIDFBaselineSearcher(conn, model_name=DEFAULT_MODEL_NAME)
        self.lock = threading.Lock()


def make_handler(app: DashboardApp):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/overview":
                with get_connection() as conn:
                    stats = get_db_stats(conn, DEFAULT_MODEL_NAME)
                    runs = [dict(r) for r in get_cluster_runs(conn)]
                rep_file = REPORTS_DIR / "validation_report.json"
                rep = json.loads(rep_file.read_text(encoding="utf-8")) if rep_file.exists() else {}
                self._send_json({"db_stats": stats, "cluster_runs": runs, "validation_report": rep})
                return

            if path == "/api/search":
                qs = parse_qs(parsed.query)
                query = qs.get("q", [""])[0]
                try:
                    top_k = int(qs.get("top_k", ["5"])[0])
                    with app.lock:
                        sci_res, sci_ms = app.semantic_searcher.search(
                            query, top_k=top_k, record_log=False
                        )
                        tf_res, tf_ms = app.tfidf_searcher.search(query, top_k=top_k)
                    with get_connection() as conn:
                        log_query(conn, query.strip(), len(sci_res), sci_ms)
                    self._send_json(
                        {
                            "query": query,
                            "scibert": {"latency_ms": sci_ms, "results": [asdict(r) for r in sci_res]},
                            "tfidf": {"latency_ms": tf_ms, "results": [asdict(r) for r in tf_res]},
                        }
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/cluster":
                qs = parse_qs(parsed.query)
                try:
                    cid = int(qs.get("cluster_id", ["0"])[0])
                    with get_connection() as conn:
                        info = inspect_cluster(conn, cluster_id=cid, top_n=10)
                    self._send_json(info)
                except (ValueError, RuntimeError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            if path == "/api/paper":
                qs = parse_qs(parsed.query)
                raw_pid = qs.get("paper_id", [None])[0]
                arxiv_id = qs.get("arxiv_id", [None])[0]
                try:
                    paper_id = int(raw_pid) if raw_pid not in (None, "", "0") else None
                except ValueError:
                    self._send_json({"error": "Invalid paper_id"}, status=400)
                    return

                if paper_id is None and not arxiv_id:
                    self._send_json({"error": "Provide paper_id or arxiv_id"}, status=400)
                    return

                with get_connection() as conn:
                    detail = get_paper_detail(
                        conn,
                        paper_id=paper_id,
                        arxiv_id=arxiv_id,
                        run_id=app.semantic_searcher.run_id,
                    )
                if detail is None:
                    self._send_json({"error": "Paper not found"}, status=404)
                    return
                self._send_json(detail)
                return

            if path == "/api/similar":
                qs = parse_qs(parsed.query)
                raw_pid = qs.get("paper_id", [None])[0]
                arxiv_id = qs.get("arxiv_id", [None])[0]
                try:
                    paper_id = int(raw_pid) if raw_pid not in (None, "", "0") else None
                    top_k = max(1, min(10, int(qs.get("top_k", ["5"])[0])))
                except ValueError:
                    self._send_json({"error": "Invalid parameters"}, status=400)
                    return

                if paper_id is None and not arxiv_id:
                    self._send_json({"error": "Provide paper_id or arxiv_id"}, status=400)
                    return

                with app.lock:
                    payload = find_similar_papers(
                        app.semantic_searcher,
                        paper_id=paper_id,
                        arxiv_id=arxiv_id,
                        top_k=top_k,
                    )
                self._send_json(payload)
                return

            if path.startswith("/reports/"):
                fname = Path(path).name
                img_path = REPORTS_DIR / fname
                if fname in ALLOWED_IMAGES and img_path.exists():
                    data = img_path.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return Handler


def main() -> None:
    print("Loading SciBERT and TF-IDF models for web dashboard...")
    app = DashboardApp()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), make_handler(app))
    print("Dashboard running at http://127.0.0.1:8000 (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard.")
        server.server_close()


if __name__ == "__main__":
    main()