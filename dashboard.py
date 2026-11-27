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
import threading
from urllib.parse import parse_qs, urlparse

from src.clustering import inspect_cluster
from src.config import DEFAULT_MODEL_NAME, REPORTS_DIR
from src.db import get_cluster_runs, get_connection, get_db_stats, log_query
from src.search import SemanticSearcher, TFIDFBaselineSearcher

ALLOWED_IMAGES = {
    "cluster_projection_pca.png",
    "silhouette_scores.png",
    "scibert_vs_tfidf.png",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Semantic Literature Explorer (SciBERT + K-Means)</title>
<style>
  :root {
    --bg: #f4f6f9; --card: #ffffff; --ink: #1e293b; --muted: #64748b;
    --primary: #1d4ed8; --accent: #0f766e; --border: #e2e8f0;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--ink); }
  header { background: #0f172a; color: #fff; padding: 18px 28px; display: flex; justify-content: space-between; align-items: center; }
  header h1 { margin: 0; font-size: 1.25rem; }
  header span { font-size: 0.85rem; color: #94a3b8; }
  main { max-width: 1220px; margin: 22px auto; padding: 0 18px; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .stat { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .stat .label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: #0f172a; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 2px solid var(--border); padding-bottom: 8px; }
  .tab { border: none; background: transparent; padding: 8px 16px; font-weight: 600; cursor: pointer; border-radius: 6px; color: var(--muted); }
  .tab.active { background: var(--primary); color: #fff; }
  .panel { display: none; }
  .panel.active { display: block; }
  .search-box { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 18px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; }
  input[type="text"] { flex: 1; min-width: 260px; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.95rem; }
  select, button.btn { padding: 10px 16px; border-radius: 6px; font-size: 0.92rem; cursor: pointer; border: 1px solid #cbd5e1; }
  button.btn { background: var(--primary); color: #fff; border: none; font-weight: 600; }
  button.btn:hover { background: #1e40af; }
  .chips { margin-top: 10px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; font-size: 0.82rem; color: var(--muted); }
  .chip { background: #e2e8f0; border: none; border-radius: 999px; padding: 4px 10px; cursor: pointer; color: #1e293b; font-size: 0.8rem; }
  .chip:hover { background: #cbd5e1; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 880px) { .cols { grid-template-columns: 1fr; } }
  .col-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .col-card h2 { margin-top: 0; font-size: 1.05rem; display: flex; justify-content: space-between; }
  .paper { border-top: 1px solid var(--border); padding: 12px 0; }
  .paper:first-of-type { border-top: none; }
  .paper-title { font-weight: 600; color: #0f172a; margin-bottom: 4px; }
  .meta { font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; display: flex; gap: 8px; flex-wrap: wrap; }
  .badge { background: #dbeafe; color: #1e40af; padding: 2px 7px; border-radius: 5px; font-weight: 600; }
  .badge.green { background: #dcfce7; color: #166534; }
  .abstract { font-size: 0.86rem; color: #334155; line-height: 1.45; }
  .plots { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
  .plot-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center; }
  .plot-card img { max-width: 100%; border-radius: 6px; }
  .err { color: #b91c1c; font-weight: 600; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Semantic Literature Mapping &amp; Clustering Dashboard</h1>
    <span>SciBERT (allenai/scibert_scivocab_uncased) + K-Means + TF-IDF Baseline</span>
  </div>
  <span id="statusBadge">Loading...</span>
</header>

<main>
  <div class="stats" id="statsBar"></div>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('search', this)">Semantic Search &amp; Baseline</button>
    <button class="tab" onclick="switchTab('clusters', this)">Cluster Explorer</button>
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
        <h2><span>SciBERT Semantic Results</span><span id="sciTime" style="font-size:0.82rem;color:#64748b;"></span></h2>
        <div id="sciResults"><p style="color:#64748b;">Submit a query to view ranked semantic results.</p></div>
      </div>
      <div class="col-card">
        <h2><span>TF-IDF Lexical Baseline</span><span id="tfidfTime" style="font-size:0.82rem;color:#64748b;"></span></h2>
        <div id="tfidfResults"><p style="color:#64748b;">Side-by-side lexical comparison appears here.</p></div>
      </div>
    </div>
  </section>

  <section id="tab-clusters" class="panel">
    <div class="search-box">
      <div class="row" id="clusterButtons"></div>
    </div>
    <div class="col-card" id="clusterDetail">Select a cluster above to inspect its themes and centroid-nearest papers.</div>
  </section>

  <section id="tab-reports" class="panel">
    <div class="plots">
      <div class="plot-card"><h3>2D PCA Semantic Map</h3><img src="/reports/cluster_projection_pca.png" alt="PCA Map" /></div>
      <div class="plot-card"><h3>Silhouette Score vs. k</h3><img src="/reports/silhouette_scores.png" alt="Silhouette" /></div>
      <div class="plot-card"><h3>SciBERT vs. TF-IDF Benchmark</h3><img src="/reports/scibert_vs_tfidf.png" alt="Benchmark" /></div>
    </div>
  </section>
</main>

<script>
function esc(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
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
  return list.map(p => `
    <div class="paper">
      <div class="paper-title">#${p.rank} ${esc(p.title)}</div>
      <div class="meta">
        <span class="badge green">Score: ${Number(p.similarity_score).toFixed(4)}</span>
        ${showCluster && p.cluster_id !== null ? `<span class="badge">Cluster ${p.cluster_id}</span>` : ''}
        <span>${esc(p.arxiv_id)}</span>
        <span>${esc(p.categories)}</span>
        <span>${esc((p.published_date || '').slice(0, 10))}</span>
        <a href="${esc(p.paper_url)}" target="_blank" rel="noopener">arXiv</a>
      </div>
      <div class="abstract">${esc(p.abstract_preview)}</div>
    </div>
  `).join('');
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
  const items = data.papers.map((p, idx) => `
    <div class="paper">
      <div class="paper-title">[${idx + 1}] ${esc(p.title)}</div>
      <div class="meta">
        <span class="badge">Centroid Dist: ${Number(p.distance_to_centroid).toFixed(4)}</span>
        <span>${esc(p.arxiv_id)}</span>
        <span>${esc(p.categories)}</span>
        <a href="${esc(p.paper_url)}" target="_blank" rel="noopener">arXiv</a>
      </div>
      <div class="abstract">${esc((p.abstract || '').slice(0, 240))}...</div>
    </div>
  `).join('');

  document.getElementById('clusterDetail').innerHTML = `
    <h2>Cluster ${data.cluster_id} (${data.size} papers | run_id=${data.run_id})</h2>
    <p><strong>Top Terms:</strong> ${esc(data.top_terms.join(', '))}</p>
    ${items}
  `;
}

document.getElementById('queryInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') runSearch();
});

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