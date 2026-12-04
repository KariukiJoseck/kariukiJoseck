# build_pdf.py
import html
import json
from pathlib import Path
import sqlite3
import textwrap
from typing import Any

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "literature.db"
REPORTS_DIR = DATA_DIR / "reports"
REPORT_JSON = REPORTS_DIR / "validation_report.json"
OUTPUT_PDF = REPORTS_DIR / "Kariuki_Joseck_Final_Project_Paper.pdf"


# ---------------------------------------------------------------------------
# Helpers: safe text sanitization, data loading, and image scaling
# ---------------------------------------------------------------------------
def clean_pdf_text(text: Any) -> str:
    s = str(text or "")
    replacements = {
        "\u2192": "->",
        "\u2190": "<-",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2208": "in",
        "\u211d": "R",
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s.encode("cp1252", errors="replace").decode("cp1252")


def esc(text: Any) -> str:
    return html.escape(clean_pdf_text(text))


def load_validation_data() -> dict[str, Any]:
    if REPORT_JSON.exists():
        return json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    return {}


def load_db_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {"categories": [], "cluster_runs": [], "query_logs": []}
    if not DB_PATH.exists():
        return snapshot
    try:
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        cat_rows = conn.execute("SELECT categories FROM papers").fetchall()
        counts: dict[str, int] = {}
        for row in cat_rows:
            cats = (row["categories"] or "").split()
            primary = cats[0] if cats else "unknown"
            counts[primary] = counts.get(primary, 0) + 1
        snapshot["categories"] = sorted(
            counts.items(), key=lambda x: x[1], reverse=True
        )[:10]
        snapshot["cluster_runs"] = [
            dict(r)
            for r in conn.execute(
                "SELECT run_id, algorithm, k, random_seed, round(silhouette_score, 4) AS sil, sample_size, created_at "
                "FROM cluster_runs ORDER BY run_id ASC"
            ).fetchall()
        ]
        snapshot["query_logs"] = [
            dict(r)
            for r in conn.execute(
                "SELECT query_id, query_text, result_count, round(duration_ms, 2) AS ms, created_at "
                "FROM query_logs ORDER BY query_id DESC LIMIT 10"
            ).fetchall()
        ]
        conn.close()
    except sqlite3.Error as exc:
        print(f"[Notice] Could not inspect SQLite DB snapshot: {exc}")
    return snapshot


def scaled_image(
    path: Path, max_w: float = 13.8 * cm, max_h: float = 10.5 * cm
) -> Image:
    iw, ih = ImageReader(str(path)).getSize()
    scale = min(max_w / iw, max_h / ih)
    img = Image(str(path), width=iw * scale, height=ih * scale)
    img.hAlign = "CENTER"
    return img


def read_code_excerpt(rel_path: str, max_lines: int = 95, width: int = 80) -> str:
    target = BASE_DIR / rel_path
    if not target.exists():
        return f"# File not found: {rel_path}"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = lines[:max_lines]
    wrapped: list[str] = []
    for line in selected:
        safe_line = clean_pdf_text(line).replace("\t", "    ")
        if len(safe_line) <= width:
            wrapped.append(safe_line)
        else:
            wrapped.extend(
                textwrap.wrap(
                    safe_line,
                    width=width,
                    subsequent_indent="    ",
                    break_long_words=True,
                    break_on_hyphens=False,
                )
            )
    if len(lines) > max_lines:
        wrapped.append(f"# ... ({len(lines) - max_lines} additional lines omitted for brevity)")
    return "\n".join(wrapped)


# ---------------------------------------------------------------------------
# Programmatic Vector Diagrams (ReportLab Shapes)
# ---------------------------------------------------------------------------
def _arrow(d: Drawing, x1: float, y1: float, x2: float, y2: float) -> None:
    d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#334155"), strokeWidth=1.1))
    # Horizontal/Vertical clean arrowhead
    if abs(x2 - x1) >= abs(y2 - y1):
        dir_x = 1 if x2 > x1 else -1
        d.add(
            Polygon(
                [x2, y2, x2 - 6 * dir_x, y2 + 3, x2 - 6 * dir_x, y2 - 3],
                fillColor=colors.HexColor("#334155"),
                strokeColor=colors.HexColor("#334155"),
            )
        )
    else:
        dir_y = 1 if y2 > y1 else -1
        d.add(
            Polygon(
                [x2, y2, x2 - 3, y2 - 6 * dir_y, x2 + 3, y2 - 6 * dir_y],
                fillColor=colors.HexColor("#334155"),
                strokeColor=colors.HexColor("#334155"),
            )
        )


def _box(
    d: Drawing,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[str],
    fill: str = "#EFF6FF",
    stroke: str = "#1D4ED8",
    font_size: float = 8.0,
) -> None:
    d.add(
        Rect(
            x,
            y,
            w,
            h,
            rx=4,
            ry=4,
            fillColor=colors.HexColor(fill),
            strokeColor=colors.HexColor(stroke),
            strokeWidth=1.0,
        )
    )
    total_h = len(lines) * (font_size + 2)
    start_y = y + h / 2 + total_h / 2 - font_size
    for idx, txt in enumerate(lines):
        d.add(
            String(
                x + w / 2,
                start_y - idx * (font_size + 2),
                txt,
                textAnchor="middle",
                fontName="Times-Bold" if idx == 0 else "Times-Roman",
                fontSize=font_size,
                fillColor=colors.HexColor("#0F172A"),
            )
        )


def draw_conceptual_framework() -> Drawing:
    d = Drawing(405, 130)
    _box(d, 5, 32, 90, 64, ["Input Corpus", "arXiv API XML", "Titles, Abstracts,", "Dates & Categories"], "#EFF6FF", "#2563EB")
    _arrow(d, 95, 64, 118, 64)
    _box(d, 118, 22, 135, 84, ["Intervening NLP Pipeline", "1. Markup & LaTeX Cleaning", "2. SciBERT (768-d Mean Pool)", "3. L2-Norm K-Means (k=4)", "4. Cosine Similarity Ranking"], "#F0FDF4", "#15803D")
    _arrow(d, 253, 64, 276, 64)
    _box(d, 276, 32, 122, 64, ["Dependent Outputs", "Semantic Clusters (k=4)", "Ranked Literature Hits", "TF-IDF Benchmark Metrics"], "#FEF3C7", "#B45309")
    d.hAlign = "CENTER"
    return d


def draw_gantt_chart() -> Drawing:
    d = Drawing(405, 195)
    tasks = [
        ("1. Proposal & Requirements*", 1, 2, True),
        ("2. Literature Review*", 2, 4, True),
        ("3. Ingestion & SQLite*", 4, 6, True),
        ("4. SciBERT Embeddings*", 6, 8, True),
        ("5. K-Means & Search*", 8, 9, True),
        ("6. Testing & Evaluation*", 9, 11, True),
        ("7. Dashboard & Paper*", 10, 12, True),
    ]
    left_w = 132
    chart_w = 264
    col_w = chart_w / 12.0
    d.add(Rect(left_w, 165, chart_w, 20, fillColor=colors.HexColor("#1E293B"), strokeColor=colors.HexColor("#1E293B")))
    d.add(String(6, 171, "Project Stage (*Critical Path)", fontName="Times-Bold", fontSize=8.5, fillColor=colors.black))
    for wk in range(1, 13):
        x = left_w + (wk - 1) * col_w
        d.add(Line(x, 22, x, 185, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.5))
        d.add(String(x + col_w / 2, 171, f"W{wk}", textAnchor="middle", fontName="Times-Bold", fontSize=7.5, fillColor=colors.white))
    d.add(Line(left_w + chart_w, 22, left_w + chart_w, 185, strokeColor=colors.HexColor("#CBD5E1"), strokeWidth=0.5))

    for i, (label, start_wk, end_wk, critical) in enumerate(tasks):
        y = 143 - i * 20
        d.add(Line(0, y - 3, 396, y - 3, strokeColor=colors.HexColor("#E2E8F0"), strokeWidth=0.5))
        d.add(String(4, y + 3, label, fontName="Times-Roman", fontSize=8.0, fillColor=colors.HexColor("#0F172A")))
        bx = left_w + (start_wk - 1) * col_w + 2
        bw = (end_wk - start_wk + 1) * col_w - 4
        fill = "#DC2626" if critical else "#2563EB"
        d.add(Rect(bx, y + 1, bw, 12, rx=2, ry=2, fillColor=colors.HexColor(fill), strokeColor=colors.HexColor(fill)))
    d.add(String(left_w, 6, "Red bars indicate the 12-week Critical Path across sequential pipeline dependencies.", fontName="Times-Italic", fontSize=7.5, fillColor=colors.HexColor("#475569")))
    d.hAlign = "CENTER"
    return d


def draw_context_diagram() -> Drawing:
    d = Drawing(405, 165)
    _box(d, 138, 52, 130, 60, ["0.0", "Semantic Literature", "Mapping & Clustering", "System (Local)"], "#DBEAFE", "#1D4ED8", 8.5)
    _box(d, 8, 98, 92, 42, ["Researcher", "(End User)"], "#F8FAFC", "#475569", 8.0)
    _box(d, 8, 22, 92, 42, ["Administrator /", "Developer"], "#F8FAFC", "#475569", 8.0)
    _box(d, 305, 98, 92, 42, ["arXiv Atom", "XML API"], "#FEF3C7", "#B45309", 8.0)
    _box(d, 305, 22, 92, 42, ["Local File System", "(.db, .npy, .png)"], "#DCFCE7", "#15803D", 8.0)

    _arrow(d, 100, 122, 138, 95)
    d.add(String(114, 121, "Query", fontName="Times-Italic", fontSize=7, fillColor=colors.black))
    _arrow(d, 138, 82, 100, 108)
    d.add(String(104, 78, "Ranked Hits", fontName="Times-Italic", fontSize=7, fillColor=colors.black))

    _arrow(d, 100, 44, 138, 66)
    d.add(String(102, 40, "Config / k", fontName="Times-Italic", fontSize=7, fillColor=colors.black))

    _arrow(d, 305, 118, 268, 94)
    d.add(String(274, 118, "XML Feed", fontName="Times-Italic", fontSize=7, fillColor=colors.black))
    _arrow(d, 268, 72, 305, 44)
    d.add(String(268, 66, "Persist", fontName="Times-Italic", fontSize=7, fillColor=colors.black))
    d.hAlign = "CENTER"
    return d


def draw_dfd_level1() -> Drawing:
    d = Drawing(405, 155)
    _box(d, 5, 96, 86, 44, ["1.0 Ingestion", "arXiv Client &", "Text Cleaning"], "#EFF6FF", "#1D4ED8", 7.8)
    _arrow(d, 91, 118, 112, 118)
    _box(d, 112, 96, 84, 44, ["D1: SQLite DB", "papers, logs,", "cluster_runs"], "#DCFCE7", "#15803D", 7.8)
    _arrow(d, 196, 118, 218, 118)
    _box(d, 218, 96, 84, 44, ["2.0 Embedder", "SciBERT Batch", "Mean Pooling"], "#EFF6FF", "#1D4ED8", 7.8)
    _arrow(d, 302, 118, 322, 118)
    _box(d, 322, 96, 78, 44, ["D2: .npy Store", "400 x 768", "Float32 Matrix"], "#FEF3C7", "#B45309", 7.8)

    _arrow(d, 361, 96, 361, 66)
    _box(d, 270, 20, 128, 46, ["3.0 K-Means Clustering", "L2-Norm, k=4..12", "Silhouette Evaluation"], "#EFF6FF", "#1D4ED8", 7.8)
    _arrow(d, 270, 43, 210, 43)
    _box(d, 76, 20, 134, 46, ["4.0 Query & Dashboard", "Cosine Similarity + TF-IDF", "Ranked Metadata + Clusters"], "#F3E8FF", "#6B21A8", 7.8)
    _arrow(d, 154, 96, 154, 66)
    d.hAlign = "CENTER"
    return d


def draw_use_case_diagram() -> Drawing:
    d = Drawing(405, 195)
    # System boundary
    d.add(Rect(95, 10, 215, 175, fillColor=colors.HexColor("#F8FAFC"), strokeColor=colors.HexColor("#475569"), strokeWidth=1.0))
    d.add(String(202, 172, "Semantic Literature System", textAnchor="middle", fontName="Times-Bold", fontSize=8.5, fillColor=colors.black))

    use_cases = [
        (165, "UC1: Collect arXiv Records"),
        (138, "UC2: Clean & Validate Metadata"),
        (111, "UC3: Generate SciBERT Vectors"),
        (84, "UC4: Build & Evaluate Clusters"),
        (57, "UC5: Natural-Language Search"),
        (30, "UC6: Inspect Semantic Cluster"),
    ]
    for cy, label in use_cases:
        _box(d, 122, cy - 11, 160, 22, [label], "#DBEAFE", "#1D4ED8", 7.5)

    # Actors
    _box(d, 6, 108, 72, 38, ["Admin /", "Developer"], "#FEF3C7", "#B45309", 8.0)
    _box(d, 326, 40, 72, 38, ["Researcher"], "#DCFCE7", "#15803D", 8.0)

    for cy in (165, 138, 111, 84):
        d.add(Line(78, 127, 122, cy, strokeColor=colors.HexColor("#64748B"), strokeWidth=0.9))
    for cy in (84, 57, 30):
        d.add(Line(326, 59, 282, cy, strokeColor=colors.HexColor("#64748B"), strokeWidth=0.9))
    d.hAlign = "CENTER"
    return d


def draw_architecture_diagram() -> Drawing:
    d = Drawing(405, 135)
    layers = [
        (10, 76, 118, 46, ["Presentation Layer", "CLI (cli.py) & Local", "Web UI (dashboard.py)"], "#F3E8FF", "#6B21A8"),
        (144, 76, 118, 46, ["Application Services", "search.py, clustering.py", "evaluation.py"], "#EFF6FF", "#1D4ED8"),
        (278, 76, 118, 46, ["NLP & ML Engine", "SciBERT (PyTorch)", "Scikit-Learn KMeans/TF-IDF"], "#FEF3C7", "#B45309"),
        (76, 12, 118, 44, ["Ingestion & Cleaning", "ingest.py (arXiv API)", "preprocessing.py"], "#E0F2FE", "#0369A1"),
        (212, 12, 118, 44, ["Persistence Layer", "SQLite (literature.db)", "NumPy (.npy Vectors)"], "#DCFCE7", "#15803D"),
    ]
    for x, y, w, h, lines, fill, stroke in layers:
        _box(d, x, y, w, h, lines, fill, stroke, 7.6)
    _arrow(d, 128, 99, 144, 99)
    _arrow(d, 262, 99, 278, 99)
    _arrow(d, 194, 34, 212, 34)
    d.add(Line(203, 76, 203, 56, strokeColor=colors.HexColor("#334155"), strokeWidth=1.0))
    d.hAlign = "CENTER"
    return d


def draw_erd_diagram() -> Drawing:
    d = Drawing(405, 190)
    _box(d, 8, 95, 115, 82, ["Paper (papers)", "PK id | UQ arxiv_id", "title, abstract, authors", "categories, published_date", "paper_url, created_at"], "#DBEAFE", "#1D4ED8", 7.3)
    _box(d, 150, 115, 115, 62, ["Embedding (embeddings)", "PK embedding_id", "FK paper_id | model_name", "dimension, file_path", "row_index, created_at"], "#DCFCE7", "#15803D", 7.3)
    _box(d, 150, 18, 120, 68, ["ClusterAssignment", "PK,FK run_id", "PK,FK paper_id", "cluster_id", "distance_to_centroid"], "#FEF3C7", "#B45309", 7.3)
    _box(d, 290, 18, 108, 68, ["ClusterRun", "PK run_id | algorithm", "k | random_seed", "silhouette_score", "sample_size, model_name"], "#F3E8FF", "#6B21A8", 7.3)
    _box(d, 8, 18, 115, 52, ["QueryLog (query_logs)", "PK query_id", "query_text, result_count", "duration_ms, created_at"], "#F1F5F9", "#475569", 7.3)

    d.add(Line(123, 146, 150, 146, strokeColor=colors.HexColor("#334155"), strokeWidth=1.1))
    d.add(String(126, 150, "1..N", fontName="Times-Bold", fontSize=7, fillColor=colors.black))
    d.add(Line(123, 112, 150, 62, strokeColor=colors.HexColor("#334155"), strokeWidth=1.1))
    d.add(Line(270, 52, 290, 52, strokeColor=colors.HexColor("#334155"), strokeWidth=1.1))
    d.hAlign = "CENTER"
    return d


# ---------------------------------------------------------------------------
# Multi-Pass Document Template with TOC / LOT / LOF & Header/Footer
# ---------------------------------------------------------------------------
class CustomIndex(TableOfContents):
    def __init__(self, entry_kind: str = "TOCEntry", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._entry_kind = entry_kind

    def notify(self, kind: str, stuff: tuple[int, str, int]) -> None:
        if kind == self._entry_kind:
            self.addEntry(*stuff)


class MKUDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs: Any) -> None:
        super().__init__(filename, **kwargs)
        frame = Frame(
            4.0 * cm,
            2.5 * cm,
            A4[0] - 6.5 * cm,
            A4[1] - 5.0 * cm,
            id="main_frame",
            topPadding=0,
            bottomPadding=0,
            leftPadding=0,
            rightPadding=0,
        )
        template = PageTemplate(
            id="MKUPage", frames=[frame], onPage=self._draw_chrome
        )
        self.addPageTemplates([template])

    @staticmethod
    def _draw_chrome(canvas: Any, doc: BaseDocTemplate) -> None:
        page_num = canvas.getPageNumber()
        if page_num == 1:
            return
        canvas.saveState()
        canvas.setFont("Times-Italic", 8.5)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawRightString(
            A4[0] - 2.5 * cm,
            A4[1] - 1.6 * cm,
            "SEMANTIC MAPPING AND CLUSTERING OF ACADEMIC LITERATURE",
        )
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(4.0 * cm, A4[1] - 1.85 * cm, A4[0] - 2.5 * cm, A4[1] - 1.85 * cm)
        canvas.setFont("Times-Roman", 10)
        canvas.setFillColor(colors.black)
        canvas.drawCentredString((4.0 * cm + (A4[0] - 2.5 * cm)) / 2, 1.5 * cm, f"{page_num}")
        canvas.restoreState()

    def afterFlowable(self, flowable: Any) -> None:
        if isinstance(flowable, Paragraph):
            sname = flowable.style.name
            plain = esc(flowable.getPlainText().strip())
            if sname in ("ChapterHeading", "FrontHeading"):
                self.notify("TOCEntry", (0, plain, self.page))
            elif sname == "SubHeading1":
                self.notify("TOCEntry", (1, plain, self.page))
            elif sname == "SubHeading2":
                self.notify("TOCEntry", (2, plain, self.page))
            elif sname == "TableCaption":
                self.notify("LOTEntry", (0, plain, self.page))
            elif sname == "FigureCaption":
                self.notify("LOFEntry", (0, plain, self.page))


# ---------------------------------------------------------------------------
# Styles & Table Builder
# ---------------------------------------------------------------------------
def build_styles() -> dict[str, ParagraphStyle]:
    base = {
        "Body": ParagraphStyle(
            "Body",
            fontName="Times-Roman",
            fontSize=12,
            leading=18,  # 1.5 spacing per MKU guideline
            alignment=TA_JUSTIFY,
            firstLineIndent=18,
            spaceAfter=10,
            allowWidows=0,
            allowOrphans=0,
        ),
        "BodyNoIndent": ParagraphStyle(
            "BodyNoIndent",
            fontName="Times-Roman",
            fontSize=12,
            leading=18,
            alignment=TA_JUSTIFY,
            spaceAfter=10,
            allowWidows=0,
            allowOrphans=0,
        ),
        "SingleBody": ParagraphStyle(
            "SingleBody",
            fontName="Times-Roman",
            fontSize=12,
            leading=14.5,  # Single-spaced (Abstract / Declaration / Appendix)
            alignment=TA_JUSTIFY,
            spaceAfter=8,
            allowWidows=0,
            allowOrphans=0,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            fontName="Times-Roman",
            fontSize=12,
            leading=17,
            alignment=TA_JUSTIFY,
            leftIndent=20,
            firstLineIndent=-10,
            spaceAfter=5,
            allowWidows=0,
            allowOrphans=0,
        ),
        "ChapterHeading": ParagraphStyle(
            "ChapterHeading",
            fontName="Times-Bold",
            fontSize=14,
            leading=18,
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=14,
            keepWithNext=True,
        ),
        "FrontHeading": ParagraphStyle(
            "FrontHeading",
            fontName="Times-Bold",
            fontSize=14,
            leading=18,
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=14,
            keepWithNext=True,
        ),
        "UnlistedHeading": ParagraphStyle(
            "UnlistedHeading",
            fontName="Times-Bold",
            fontSize=14,
            leading=18,
            alignment=TA_CENTER,
            spaceBefore=6,
            spaceAfter=14,
            keepWithNext=True,
        ),
        "SubHeading1": ParagraphStyle(
            "SubHeading1",
            fontName="Times-Bold",
            fontSize=12,
            leading=16,
            alignment=TA_LEFT,
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "SubHeading2": ParagraphStyle(
            "SubHeading2",
            fontName="Times-Bold",
            fontSize=11.5,
            leading=15,
            alignment=TA_LEFT,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "TableCaption": ParagraphStyle(
            "TableCaption",
            fontName="Times-Bold",
            fontSize=10.5,
            leading=13,
            alignment=TA_LEFT,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "FigureCaption": ParagraphStyle(
            "FigureCaption",
            fontName="Times-Italic",
            fontSize=10,
            leading=13,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=12,
        ),
        "Code": ParagraphStyle(
            "Code",
            fontName="Courier",
            fontSize=7.8,
            leading=9.8,
            alignment=TA_LEFT,
            leftIndent=6,
            rightIndent=6,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "Ref": ParagraphStyle(
            "Ref",
            fontName="Times-Roman",
            fontSize=11.5,
            leading=14,
            alignment=TA_LEFT,
            leftIndent=22,
            firstLineIndent=-22,
            spaceAfter=8,
        ),
        "TitleCenter": ParagraphStyle(
            "TitleCenter",
            fontName="Times-Bold",
            fontSize=14,
            leading=20,
            alignment=TA_CENTER,
            spaceAfter=10,
        ),
        "TitleSub": ParagraphStyle(
            "TitleSub",
            fontName="Times-Roman",
            fontSize=12,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            fontName="Times-Roman",
            fontSize=9.5,
            leading=12,
            alignment=TA_LEFT,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            fontName="Times-Bold",
            fontSize=9.5,
            leading=12,
            alignment=TA_LEFT,
            textColor=colors.white,
        ),
        "TOC0": ParagraphStyle(
            "TOC0", fontName="Times-Bold", fontSize=11, leading=15, leftIndent=0, spaceBefore=3
        ),
        "TOC1": ParagraphStyle(
            "TOC1", fontName="Times-Roman", fontSize=10.5, leading=14, leftIndent=14
        ),
        "TOC2": ParagraphStyle(
            "TOC2", fontName="Times-Roman", fontSize=10, leading=13, leftIndent=28
        ),
    }
    return base


def make_table(
    rows: list[list[Any]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
) -> Table:
    formatted_rows = []
    for r_idx, row in enumerate(rows):
        p_style = styles["TableHeader"] if r_idx == 0 else styles["TableCell"]
        formatted_rows.append([Paragraph(esc(cell), p_style) for cell in row])
    tbl = Table(formatted_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def add_p(story: list, text: str, style: ParagraphStyle) -> None:
    story.append(Paragraph(clean_pdf_text(text), style))


def add_b(story: list, text: str, style: ParagraphStyle) -> None:
    story.append(Paragraph(f"*  {clean_pdf_text(text)}", style))


def add_figure_img(
    story: list,
    img_path: Path,
    caption: str,
    styles: dict[str, ParagraphStyle],
    max_h: float = 9.5 * cm,
) -> None:
    if img_path.exists():
        story.append(
            KeepTogether(
                [
                    Spacer(1, 4),
                    scaled_image(img_path, max_w=13.8 * cm, max_h=max_h),
                    Paragraph(clean_pdf_text(caption), styles["FigureCaption"]),
                ]
            )
        )
    else:
        print(f"[Notice] Missing image '{img_path.name}' — inserted placeholder box.")
        d = Drawing(390, 90)
        d.add(Rect(10, 10, 370, 70, fillColor=colors.HexColor("#F8FAFC"), strokeColor=colors.HexColor("#94A3B8")))
        d.add(String(195, 42, f"Save screenshot to: data/reports/{img_path.name}", textAnchor="middle", fontName="Times-Italic", fontSize=9.5, fillColor=colors.HexColor("#475569")))
        d.hAlign = "CENTER"
        story.append(KeepTogether([d, Paragraph(clean_pdf_text(caption), styles["FigureCaption"])]))


# ---------------------------------------------------------------------------
# Full Story Assembly (Target: 38-48 Pages)
# ---------------------------------------------------------------------------
def build_story(
    val: dict[str, Any], db_snap: dict[str, Any], styles: dict[str, ParagraphStyle]
) -> list:
    story: list = []
    B = styles["Body"]
    BN = styles["BodyNoIndent"]
    SB = styles["SingleBody"]
    BL = styles["Bullet"]
    CH = styles["ChapterHeading"]
    FH = styles["FrontHeading"]
    UH = styles["UnlistedHeading"]
    H1 = styles["SubHeading1"]
    H2 = styles["SubHeading2"]
    TC = styles["TableCaption"]
    FC = styles["FigureCaption"]

    ds = val.get("dataset", {})
    cl = val.get("clustering", {})
    rb = val.get("retrieval_benchmark", {})
    sci = rb.get("scibert", {})
    tf = rb.get("tfidf", {})

    total_papers = ds.get("total_papers", 400)
    total_emb = ds.get("valid_embeddings", 400)
    emb_dim = ds.get("embedding_dimension", 768)
    vec_mb = ds.get("vectors_file_mb", 1.17)
    best_k = cl.get("selected_k", 4)
    best_sil = cl.get("best_silhouette_score", 0.0484)
    sci_p5 = sci.get("precision_at_k", 0.24)
    sci_mrr = sci.get("mrr_at_k", 0.5233)
    sci_ms = sci.get("avg_query_ms", 654.49)
    tf_p5 = tf.get("precision_at_k", 0.248)
    tf_mrr = tf.get("mrr_at_k", 0.3813)
    tf_ms = tf.get("avg_query_ms", 18.61)
    tf_fit = tf.get("fit_seconds", 6.439)
    mem_mb = val.get("process_memory_mb", 386.63)

    # ====================== FRONT MATTER ======================
    # 1. Title Page
    story.append(Spacer(1, 1.8 * cm))
    add_p(story, "MOUNT KENYA UNIVERSITY", styles["TitleCenter"])
    add_p(story, "SCHOOL OF COMPUTING AND INFORMATICS<br/>DEPARTMENT OF INFORMATION TECHNOLOGY", styles["TitleSub"])
    story.append(Spacer(1, 1.8 * cm))
    add_p(
        story,
        "SEMANTIC MAPPING AND CLUSTERING OF ACADEMIC LITERATURE USING NATURAL LANGUAGE PROCESSING",
        styles["TitleCenter"],
    )
    story.append(Spacer(1, 1.8 * cm))
    add_p(story, "<b>BY</b><br/>JOSECK KARIUKI KIMOTHO<br/>REG. NO. BSCCS/2024/74104", styles["TitleSub"])
    story.append(Spacer(1, 2.0 * cm))
    add_p(
        story,
        "A PROJECT PAPER SUBMITTED IN PARTIAL FULFILMENT OF THE REQUIREMENTS FOR THE AWARD OF THE DEGREE OF BACHELOR OF SCIENCE IN COMPUTER SCIENCE OF MOUNT KENYA UNIVERSITY",
        styles["TitleSub"],
    )
    story.append(Spacer(1, 2.2 * cm))
    add_p(story, "<b>NOVEMBER 2026</b>", styles["TitleSub"])
    story.append(PageBreak())

    # 2. Declaration Page
    add_p(story, "DECLARATION", FH)
    add_p(
        story,
        "I hereby declare that this project report is based on my original work except for citations and quotations which have been duly acknowledged. I also declare that it has not been previously and concurrently submitted for any other degree or award at Mount Kenya University.",
        SB,
    )
    story.append(Spacer(1, 1.0 * cm))
    add_p(story, "Signature: ___________________________________", SB)
    add_p(story, "Name: Joseck Kariuki Kimotho", SB)
    add_p(story, "Reg. No.: BSCCS/2024/74104", SB)
    add_p(story, "Date: _______________________________________", SB)
    story.append(Spacer(1, 1.4 * cm))
    add_p(story, "<b>SUPERVISOR</b>", SB)
    add_p(
        story,
        "I the undersigned do hereby certify that this is a true report for the project undertaken by the above named student under my supervision and that it has been submitted to Mount Kenya University with my approval.",
        SB,
    )
    story.append(Spacer(1, 1.0 * cm))
    add_p(story, "Signature: ___________________________________ Date: _________________________", SB)
    story.append(PageBreak())

    # 3. Dedication Page
    add_p(story, "DEDICATION", FH)
    story.append(Spacer(1, 3.0 * cm))
    add_p(
        story,
        "I dedicate this work to my girlfriend, Mary wambui, whose love, patience and unwaivering belief in me made very late nights challenging milestone worthwhile. Thank you for being my constant source of warmth and encouragement.",
        ParagraphStyle("DedCenter", parent=SB, alignment=TA_CENTER),
    )
    story.append(PageBreak())

    # 4. Acknowledgements Page
    add_p(story, "ACKNOWLEDGEMENTS", FH)
    add_p(
        story,
        "I express my sincere gratitude to my academic supervisor at the School of Computing and Informatics, Mount Kenya University, for rigorous feedback, guidance on research methodology, and encouragement throughout the design, debugging, and validation of this system.",
        SB,
    )
    add_p(
        story,
        "I further extend heartfelt appreciation to the lecturers in the Department of Information Technology for establishing the theoretical foundations in algorithms, databases, and machine learning that underpinned this study, as well as my family and peers for their moral support during extended development and testing sessions.",
        SB,
    )
    story.append(PageBreak())

    # 5. Abstract Page (single-spaced per MKU guidelines)
    add_p(story, "ABSTRACT", FH)
    add_p(
        story,
        f"The rapid expansion of open-access scholarly repositories such as arXiv has transformed academic publishing while intensifying literature-discovery challenges for researchers. Traditional retrieval tools rely predominantly on surface keyword matching, metadata tags, and citation counts, producing false positives when common words appear out of context and false negatives when conceptually related studies use differing terminology. This project designed, implemented, and evaluated a localized, inspectable Natural Language Processing (NLP) pipeline for semantically mapping, clustering, and retrieving academic literature abstracts on consumer hardware. The Python architecture integrates: (1) a rate-limited arXiv Atom XML ingestion client with conservative LaTeX and markup normalization; (2) a five-table relational SQLite schema enforcing unique identifiers; (3) mini-batch contextual encoding using SciBERT (allenai/scibert_scivocab_uncased) with attention-mask-aware mean pooling stored in external float32 NumPy matrices; (4) L2-normalized K-Means clustering evaluated via Silhouette analysis; and (5) a cosine-similarity query engine exposed through both a command-line interface and a local interactive web dashboard, benchmarked directly against a TF-IDF lexical baseline. Evaluated across {total_papers} English-language arXiv abstracts in computer science, machine learning, and mathematics (cs.LG, cs.CL, cs.AI, cs.CC, and math.OC), the pipeline generated {total_emb} valid {emb_dim}-dimensional embeddings ({vec_mb:.2f} MB vector storage; {mem_mb:.2f} MB process RAM) after mitigating a CPU memory allocation failure via incremental per-batch saving and sequence truncation (batch_size=4, max_length=256). Clustering selected k={best_k} (silhouette={best_sil:.4f}), cleanly separating mathematical optimization and control literature from applied machine learning and agentic AI themes. Across 25 benchmark queries, SciBERT outperformed TF-IDF in Mean Reciprocal Rank (MRR@5 = {sci_mrr:.4f} versus {tf_mrr:.4f}, a +37.2% relative gain) while trading higher query latency ({sci_ms:.2f} ms versus {tf_ms:.2f} ms) for strong conceptual retrieval without literal keyword overlap.",
        SB,
    )
    add_p(
        story,
        "<b>Keywords:</b> Natural Language Processing, SciBERT, Semantic Mapping, Document Clustering, K-Means, Cosine Similarity, TF-IDF, arXiv API, Information Retrieval.",
        SB,
    )
    story.append(PageBreak())

    # 6. Dynamic Table of Contents / List of Tables / List of Figures / Abbreviations
    add_p(story, "TABLE OF CONTENTS", UH)
    toc = CustomIndex(
        entry_kind="TOCEntry",
        dotsMinLevel=0,
        levelStyles=[styles["TOC0"], styles["TOC1"], styles["TOC2"]],
    )
    story.append(toc)
    story.append(PageBreak())

    add_p(story, "LIST OF TABLES", FH)
    lot = CustomIndex(entry_kind="LOTEntry", dotsMinLevel=0, levelStyles=[styles["TOC1"]])
    story.append(lot)
    story.append(Spacer(1, 0.8 * cm))

    add_p(story, "LIST OF FIGURES", FH)
    lof = CustomIndex(entry_kind="LOFEntry", dotsMinLevel=0, levelStyles=[styles["TOC1"]])
    story.append(lof)
    story.append(PageBreak())

    add_p(story, "LIST OF ABBREVIATIONS", FH)
    abbr_rows = [
        ["Abbreviation", "Full Meaning"],
        ["API", "Application Programming Interface"],
        ["BERT", "Bidirectional Encoder Representations from Transformers"],
        ["CLI", "Command-Line Interface"],
        ["CPU", "Central Processing Unit"],
        ["DDL", "Data Definition Language"],
        ["DFD", "Data Flow Diagram"],
        ["ERD", "Entity-Relationship Diagram"],
        ["HTTP", "Hypertext Transfer Protocol"],
        ["IR", "Information Retrieval"],
        ["JSON", "JavaScript Object Notation"],
        ["MKU", "Mount Kenya University"],
        ["MRR", "Mean Reciprocal Rank"],
        ["NLP", "Natural Language Processing"],
        ["PCA", "Principal Component Analysis"],
        ["RAM", "Random Access Memory"],
        ["SciBERT", "Scientific Bidirectional Encoder Representations from Transformers"],
        ["SQL", "Structured Query Language"],
        ["TF-IDF", "Term Frequency-Inverse Document Frequency"],
        ["XML", "Extensible Markup Language"],
    ]
    story.append(make_table(abbr_rows, [3.8 * cm, 10.6 * cm], styles))
    story.append(PageBreak())

    # ====================== CHAPTER ONE ======================
    add_p(story, "CHAPTER ONE: INTRODUCTION", CH)

    add_p(story, "1.1 Introduction", H1)
    add_p(
        story,
        "Scientific knowledge production in computing and quantitative disciplines has accelerated dramatically over the past decade. Open-access preprint servers such as arXiv publish hundreds of manuscripts daily spanning machine learning (cs.LG), computational linguistics (cs.CL), artificial intelligence (cs.AI), computational complexity (cs.CC), and optimization and control (math.OC). While open access removes financial paywalls, it introduces an acute information-discovery bottleneck: manual screening of chronological feeds cannot scale to modern publication velocity, and researchers working across interdisciplinary boundaries routinely miss foundational or adjacent literature.",
        B,
    )
    add_p(
        story,
        "This project addressed that discovery bottleneck by designing, implementing, and evaluating a localized Natural Language Processing (NLP) pipeline that transforms unstructured scientific abstracts into dense contextual representations. Rather than indexing papers strictly as bags of surface keywords, the system encodes each abstract into a 768-dimensional semantic vector using SciBERT, organizes the resulting literature space into thematic clusters via K-Means, and ranks papers against natural-language user queries using cosine similarity. The complete architecture executes locally on consumer hardware and includes both a modular command-line workflow and an interactive web dashboard.",
        B,
    )

    add_p(story, "1.2 Background of the Study", H1)
    add_p(
        story,
        "Classical scholarly information retrieval systems rely primarily on the vector space model and lexical term-weighting schemes such as Term Frequency-Inverse Document Frequency (TF-IDF) (Salton, Wong and Yang, 1975). Lexical search engines remain valuable in production systems because sparse inverted indexes compute similarities in milliseconds and provide transparent token-level interpretability. However, lexical representations ignore word order, syntactic structure, polysemy, and synonymy. Two papers addressing the same algorithmic principle--for instance, reducing large language model GPU memory footprint via parameter-efficient fine-tuning versus compact low-rank adaptation--share minimal surface vocabulary overlap and therefore fail to match reliably under strict keyword indexing.",
        B,
    )
    add_p(
        story,
        "Modern transformer language models resolve lexical rigidity through multi-head self-attention, learning bidirectional token representations conditioned on full surrounding sentence context (Vaswani et al., 2017; Devlin et al., 2019). Beltagy, Lo and Cohan (2019) specialized this paradigm for scientific prose with SciBERT, training on 1.14 million academic papers to construct a domain-specific scientific vocabulary (scivocab). Building a localized retrieval and clustering pipeline around SciBERT provides an opportunity to study both semantic retrieval gains and practical engineering trade-offs--such as memory ceilings, sequence truncation, and query latency--without dependence on proprietary cloud APIs.",
        B,
    )

    add_p(story, "1.3 Statement of the Problem", H1)
    add_p(
        story,
        "Researchers conducting literature reviews face two recurring failure modes in conventional keyword-based search portals: false positives caused by generic terms matching out of context (for example, matching 'memory' in agent memory benchmarks when searching for GPU memory optimization) and false negatives caused by relevant studies using specialized terminology or mathematical notation absent from the user's query.",
        B,
    )
    add_p(
        story,
        "Existing hosted machine-learning platforms such as Semantic Scholar or Google Scholar offer strong search quality but operate as opaque external services that prevent researchers from tuning clustering granularity, inspecting database normalization, running offline corpus analyses, or benchmarking lexical baselines directly against transformer embeddings. There was a clear practical need for a lightweight, local, transparent, and empirically validated NLP pipeline capable of harvesting open-access abstracts, encoding semantic vectors reliably on consumer hardware, clustering papers thematically, and serving conceptual search results.",
        B,
    )

    add_p(story, "1.4 Objectives of the Study", H1)
    add_p(story, "1.4.1 Main Objective", H2)
    add_p(
        story,
        "To design, implement, and empirically evaluate a localized NLP pipeline that organizes academic literature abstracts into meaningful semantic clusters and retrieves conceptually related publications from natural-language queries.",
        B,
    )
    add_p(story, "1.4.2 Specific Objectives (SMART)", H2)
    for obj in [
        "To investigate and quantify the retrieval limitations of lexical keyword matching (TF-IDF) on scientific abstracts.",
        "To develop a rate-limited, restartable Python ingestion pipeline that parses, cleans, validates, and stores arXiv metadata in a normalized SQLite database without duplication.",
        "To generate 768-dimensional contextual document vectors from scientific abstracts using SciBERT with attention-mask-aware mean pooling under consumer memory limits.",
        "To partition document embeddings via L2-normalized K-Means clustering across candidate k values and evaluate geometric separation using Silhouette analysis.",
        "To build a cosine-similarity natural-language query engine exposed through both a CLI and a local interactive web dashboard with persistent query logging.",
        "To benchmark SciBERT semantic retrieval against a TF-IDF lexical baseline on Precision@5, MRR@5, average query latency, and qualitative conceptual queries.",
    ]:
        add_b(story, obj, BL)

    add_p(story, "1.5 Research Questions", H1)
    for rq in [
        "RQ1: How effectively do contextual SciBERT embeddings capture conceptual relationships compared with lexical TF-IDF matching?",
        "RQ2: How does the choice of K-Means cluster count (k) affect Silhouette separation and thematic interpretability across academic abstracts?",
        "RQ3: What memory and latency trade-offs arise when executing transformer inference and vector similarity locally on consumer CPU hardware?",
        "RQ4: How useful is cosine similarity over mean-pooled SciBERT vectors for retrieving conceptually related research papers?",
    ]:
        add_b(story, rq, BL)

    add_p(story, "1.6 Scope of the Study", H1)
    add_p(
        story,
        "The implementation processed English-language titles, abstracts, author lists, category tags, publication dates, and canonical arXiv URLs retrieved from the arXiv Atom API within the submission window 2026-01-01 to 2026-11-15 across five categories (cs.LG, cs.CL, cs.AI, cs.CC, and math.OC). Full-text PDF extraction, mathematical equation OCR, citation-graph traversal, multi-user authentication, and cloud GPU cluster deployment were excluded so the pipeline remained self-contained and reproducible on a personal workstation.",
        B,
    )

    add_p(story, "1.7 Justification", H1)
    add_p(
        story,
        "Reducing the cognitive and time overhead of literature discovery accelerates research synthesis for undergraduate scholars, postgraduate candidates, and faculty advisors. From a software engineering standpoint, the project integrates relational database modeling, resilient HTTP/XML ingestion, transformer deep learning, unsupervised clustering, automated unit/integration testing, and full-stack local web visualization into a unified, inspectable codebase.",
        B,
    )

    add_p(story, "1.8 Project Risks and Realized Mitigation", H1)
    add_p(
        story,
        "Table 1.1 documents the principal technical risks identified during planning alongside the mitigations verified during system execution, including a real CPU memory exhaustion event encountered during initial embedding generation.",
        B,
    )
    add_p(story, "Table 1.1: Project Risk Matrix and Implemented Mitigations", TC)
    risk_rows = [
        ["Risk", "Observed / Potential Impact", "Implemented Mitigation"],
        ["API throttling / HTTP 429-503", "Incomplete or delayed harvest", "Mandatory 3.0s request delay, Retry-After inspection, bounded exponential backoff"],
        ["CPU RAM exhaustion (realized)", "OOM crash at batch 240/400 (batch=16, len=512)", "Incremental per-batch disk save, batch_size=4, max_length=256, gc.collect(), single-thread OpenBLAS"],
        ["Interrupted ingestion / duplicates", "Biased corpus or lost progress", "arxiv_id UNIQUE constraint, INSERT OR IGNORE, pagination JSON checkpoint"],
        ["Poor cluster cohesion", "Uninterpretable topic boundaries", "L2 normalization, n_init=10 restarts, Silhouette sweep across k=4..12, TF-IDF term profiling"],
        ["Unlabeled evaluation corpus", "Inability to compute precision", "Automated primary-category Precision@5 & MRR@5 proxy plus lexical-gap query inspection"],
    ]
    story.append(make_table(risk_rows, [3.8 * cm, 4.6 * cm, 6.0 * cm], styles))

    add_p(story, "1.9 Budget and Resources", H1)
    add_p(story, "Table 1.2 details the lightweight resource profile enabled by open-source software and local execution.", B)
    add_p(story, "Table 1.2: Project Resource and Budget Breakdown", TC)
    budget_rows = [
        ["Resource Item", "Operational Purpose", "Estimated Cost (KES)"],
        ["Local Workstation (Existing)", "Python 3.14, SQLite, local CPU inference & hosting", "0 (Existing hardware)"],
        ["Internet Bandwidth", "arXiv XML harvesting & ~440 MB SciBERT download", "3,500"],
        ["Optional Cloud/GPU Reserve", "Contingency compute allowance", "1,500"],
        ["Printing and Binding", "Hard/soft-bound MKU final project submission copies", "2,000"],
        ["Contingency", "Unforeseen documentation & testing expenses", "1,000"],
        ["Total Estimated Budget", "Complete project lifecycle", "8,000"],
    ]
    story.append(make_table(budget_rows, [4.6 * cm, 6.6 * cm, 3.2 * cm], styles))

    add_p(story, "1.10 Chapter Summary", H1)
    add_p(
        story,
        "Chapter One framed the academic literature-discovery problem, established six SMART objectives and four research questions, defined system boundaries, and documented both anticipated and realized technical risks.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER TWO ======================
    add_p(story, "CHAPTER TWO: LITERATURE REVIEW", CH)

    add_p(story, "2.1 Introduction", H1)
    add_p(
        story,
        "This chapter critically examines foundational information retrieval models, dense word and document representation techniques, contextual transformer architectures, and existing scholarly discovery platforms in order to identify the design gap addressed by the implemented pipeline.",
        B,
    )

    add_p(story, "2.2 Theoretical Review", H1)
    add_p(story, "2.2.1 Vector Space Model and TF-IDF Weighting", H2)
    add_p(
        story,
        "In the classical vector space model (Salton, Wong and Yang, 1975; Manning, Raghavan and Schutze, 2008), each document d in a collection of size N is represented as a sparse vector over vocabulary V. Under TF-IDF, the weight of term t in document d increases proportionally with local term frequency tf(t, d) and inversely with log document frequency log(N / df(t)). Although mathematically transparent and fast to index, TF-IDF treats every vocabulary token as orthogonal. Consequently, lexical cosine similarity drops to zero whenever authors substitute synonyms, abbreviations, or specialized notation.",
        B,
    )

    add_p(story, "2.2.2 Static Dense Word Embeddings", H2)
    add_p(
        story,
        "Distributional representation models such as Word2Vec (Mikolov et al., 2013) and GloVe mapped words into dense low-dimensional spaces (typically 100 to 300 dimensions) where semantically related terms cluster geometrically. While continuous vectors overcame strict vocabulary orthogonality, static lookup tables assign a single fixed vector to each word type regardless of context. In scientific abstracts, words such as 'attention', 'policy', 'gradient', or 'manifold' carry markedly different operational semantics depending on neighboring clauses, limiting static pooling accuracy.",
        B,
    )

    add_p(story, "2.2.3 Transformer Architectures and Self-Attention", H2)
    add_p(
        story,
        "Vaswani et al. (2017) replaced recurrent sequence processing with multi-head scaled dot-product self-attention, computing Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V across all token pairs simultaneously. Devlin et al. (2019) leveraged bidirectional transformer encoders through Masked Language Modeling (MLM) in BERT, allowing every token embedding to fuse left and right semantic context. Note that self-attention memory complexity grows quadratically O(L^2) with sequence length L, directly explaining why reducing max_length from 512 to 256 tokens yields a fourfold reduction in attention matrix memory during CPU inference.",
        B,
    )

    add_p(story, "2.2.4 Scientific Language Modeling with SciBERT", H2)
    add_p(
        story,
        "General-purpose BERT tokenizers split specialized technical words into fragmented subwords trained on Wikipedia and BooksCorpus. Beltagy, Lo and Cohan (2019) addressed this domain mismatch by pre-training SciBERT from scratch on 1.14 million Semantic Scholar papers (3.17 billion tokens), generating a dedicated scivocab WordPiece lexicon. Prior benchmarks demonstrated consistent gains over BERT-base across scientific named entity recognition, relation extraction, and document classification, making allenai/scibert_scivocab_uncased a strong backbone for encoding computer science and mathematics abstracts.",
        B,
    )

    add_p(story, "2.2.5 Document Pooling and Vector Anisotropy", H2)
    add_p(
        story,
        "Transformer encoders emit contextual vectors per input token rather than a single document vector. Naive averaging across a padded mini-batch corrupts document vectors with [PAD] token states; therefore, attention-mask-aware mean pooling weights each hidden state strictly by its binary attention mask before normalizing by valid token length. Critically, prior representation studies note that raw pre-trained BERT/SciBERT encoders exhibit vector anisotropy--embeddings cluster inside a narrow geometric cone rather than filling the unit hypersphere uniformly--producing high baseline cosine similarity scores (0.65-0.75) even between weakly related texts unless fine-tuned with contrastive Siamese objectives.",
        B,
    )

    add_p(story, "2.2.6 Unsupervised Partitioning and Silhouette Evaluation", H2)
    add_p(
        story,
        "K-Means partitions N vectors into k clusters minimizing within-cluster sum of squares (inertia). When vectors are first L2-normalized onto the unit hypersphere, Euclidean distance satisfies ||u - v||^2 = 2 - 2(u . v), establishing strict monotonicity with cosine dissimilarity. Because K-Means requires k a priori, Silhouette analysis (Pedregosa et al., 2011) quantifies whether samples lie closer to their own cluster than to the nearest neighboring cluster, guiding k selection alongside qualitative inspection of top cluster keywords.",
        B,
    )

    add_p(story, "2.3 Conceptual Framework", H1)
    add_p(
        story,
        "The study modeled raw arXiv Atom XML metadata as independent inputs, the cleaning, SciBERT encoding, and K-Means clustering modules as intervening transformations, and semantic clusters, ranked similarity hits, and baseline comparison scores as dependent system outputs (Figure 2.1).",
        B,
    )
    story.append(KeepTogether([draw_conceptual_framework(), Paragraph("Figure 2.1: Conceptual Framework Linking Input Metadata, Semantic Processing, and Discovery Outputs", FC)]))

    add_p(story, "2.4 Critical Review of Existing Systems", H1)
    add_p(story, "Table 2.1 compares representative scholarly search tools against the designed local pipeline.", B)
    add_p(story, "Table 2.1: Comparative Evaluation of Existing Scholarly Discovery Systems", TC)
    sys_rows = [
        ["System", "Primary Strength", "Key Limitation Relative to Study Goal", "Local Pipeline Advantage"],
        ["Google Scholar", "Massive cross-publisher coverage", "Proprietary ranking skewed toward citation counts; no local vector export", "Zero citation bias; full vector & score transparency"],
        ["Semantic Scholar", "Neural citation & recommendation models", "Cloud-hosted API dependency; cannot tune local clustering k or inspect embeddings", "Offline-capable once cached; tunable k-sweep & local SQLite"],
        ["arXiv Native Search", "Immediate access to latest preprints", "Relies on Boolean keywords and static category tags", "Natural-language conceptual search + cross-category clustering"],
        ["Pure TF-IDF Engine", "Sub-20ms query latency and exact token match", "Fails on synonyms, mathematical paraphrases, and conceptual abstraction", "Captures scientific context via SciBERT (+37.2% MRR@5 gain)"],
    ]
    story.append(make_table(sys_rows, [2.8 * cm, 3.6 * cm, 4.2 * cm, 3.8 * cm], styles))

    add_p(story, "2.5 Research Gap", H1)
    add_p(
        story,
        "A clear gap existed between lightweight lexical indexing tools and opaque cloud-based neural search engines. Researchers lacked an open, single-workstation Python pipeline that combines resilient arXiv ingestion, normalized local storage, domain-specific SciBERT representations, quantitative K-Means cluster selection, interactive visual exploration, and side-by-side TF-IDF empirical benchmarking.",
        B,
    )

    add_p(story, "2.6 Chapter Summary", H1)
    add_p(
        story,
        "Chapter Two synthesized sparse vector models, static word embeddings, transformer self-attention, SciBERT domain adaptation, and unsupervised clustering theory, establishing the conceptual framework and research gap guiding Chapters Three through Six.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER THREE ======================
    add_p(story, "CHAPTER THREE: METHODOLOGY", CH)

    add_p(story, "3.1 Introduction", H1)
    add_p(
        story,
        "This chapter outlines the research design, iterative prototyping methodology, sampling strategy, data acquisition workflow, mathematical evaluation procedures, ethical safeguards, and project work breakdown schedule.",
        B,
    )

    add_p(story, "3.2 Research Design and Development Methodology", H1)
    add_p(
        story,
        "The study adopted a quantitative experimental research design paired with an iterative software prototyping lifecycle. Measured variables included harvested record counts, validation rejection rates, embedding dimensions, K-Means Silhouette coefficients across candidate k values, Precision@5, Mean Reciprocal Rank (MRR@5), process RAM consumption (MB), and query execution latency (ms). Development progressed across five structured iterations: (1) SQLite persistence and arXiv API client; (2) SciBERT batch encoding with atomic incremental persistence; (3) K-Means clustering and Silhouette evaluation; (4) cosine search, TF-IDF benchmarking, and automated pytest verification; and (5) interactive local web dashboard integration.",
        B,
    )

    add_p(story, "3.3 Target Population, Sampling, and Data Collection", H1)
    add_p(
        story,
        "The target population consisted of English-language arXiv metadata records across quantitative computing and mathematical sciences. Purposive sampling restricted harvesting to five categories where conceptual overlap and mathematical notation challenge keyword retrieval: cs.LG (Machine Learning), cs.CL (Computation and Language), cs.AI (Artificial Intelligence), cs.CC (Computational Complexity), and math.OC (Optimization and Control). Temporal stratification constrained submissions between 2026-01-01 and 2026-11-15 (sorted descending by submission timestamp), targeting N = 400 recent abstracts across four paginated requests (page_size = 100).",
        B,
    )
    add_p(
        story,
        "Data collection executed through the ArxivClient class (src/ingest.py), which enforced a mandatory 3.0-second monotonic sleep between consecutive HTTP GET calls, inspected Retry-After headers on HTTP 429/5xx responses, applied bounded exponential backoff up to 60 seconds, parsed Atom XML responses via ElementTree, stripped version suffixes (e.g., v1) to form canonical identifiers, and persisted pagination offsets to data/logs/ingest_checkpoint.json.",
        B,
    )

    add_p(story, "3.4 Data Analysis, Preprocessing, and Evaluation Procedures", H1)
    add_p(story, "3.4.1 Text Cleaning and Validation", H2)
    add_p(
        story,
        "Each title and abstract passed through clean_text() (src/preprocessing.py), which unescaped HTML entities, removed malformed XML tags, unwrapped decorative LaTeX styling macros (\\textbf{}, \\emph{}, \\mathrm{}) while preserving mathematical symbols, stripped inline $ delimiters, and normalized whitespace. Records lacking an arXiv ID, valid title, or abstract meeting minimum length thresholds (>= 20 characters and >= 5 words) were rejected and logged with source identifiers.",
        B,
    )

    add_p(story, "3.4.2 SciBERT Encoding and Clustering Formulas", H2)
    add_p(
        story,
        "Accepted abstracts were tokenized up to max_length=256 and passed in mini-batches of 4 through allenai/scibert_scivocab_uncased under torch.inference_mode(). Attention-mask-aware mean pooling produced 768-dimensional float32 vectors. Before clustering, vectors were L2-normalized and partitioned via K-Means (random_seed=42, n_init=10) for k in {4, 6, 8, 10, 12}. Cluster quality was measured using the Silhouette coefficient s(i) = [b(i) - a(i)] / max{a(i), b(i)}, where a(i) denotes mean intra-cluster distance and b(i) denotes mean nearest-cluster distance. Cluster themes were additionally profiled by computing mean TF-IDF weights within each cluster and sorting member papers by Euclidean distance to their assigned centroid.",
        B,
    )

    add_p(story, "3.4.3 Retrieval Baseline Benchmarking", H2)
    add_p(
        story,
        "To evaluate Objective 6 objectively without requiring thousands of manual relevance annotations, 25 eligible papers (belonging to primary categories with >= 5 papers in the corpus) were sampled deterministically (seed=42). Using each sampled paper's title as a query (excluding the paper itself), both SciBERT and a unigram-bigram TF-IDF baseline (max_features=20,000, English stop words removed) ranked the top-5 matches. A hit was counted category-relevant when its primary arXiv category matched the query paper's primary category, yielding Precision@5 and MRR@5 (mean reciprocal rank of the first relevant hit), supplemented by qualitative comparison on three lexical-gap conceptual queries.",
        B,
    )

    add_p(story, "3.5 Ethical and Reproducibility Considerations", H1)
    for eth in [
        "Respectful Harvesting: Only open-access public abstracts and metadata were retrieved, adhering strictly to arXiv's 3-second polling policy.",
        "Attribution Integrity: Original arXiv identifiers and canonical paper URLs remained preserved in SQLite and surfaced in every search hit.",
        "Epistemic Restraint: Automatically discovered clusters are framed explicitly as exploratory discovery aids rather than authoritative disciplinary taxonomies.",
        "Empirical Honesty: Failed inference configurations (batch_size=16 OOM) and modest Silhouette/Precision metrics are reported candidly alongside successful optimizations.",
    ]:
        add_b(story, eth, BL)

    add_p(story, "3.6 Project Work Breakdown and Schedule", H1)
    add_p(story, "Table 3.1 and Figure 3.1 summarize the 12-week project schedule and critical path across dependencies.", B)
    add_p(story, "Table 3.1: Project Work Breakdown Structure (WBS)", TC)
    wbs_rows = [
        ["Stage", "Duration", "Key Activities", "Verified Deliverable"],
        ["1. Proposal & Requirements", "Weeks 1-2", "Problem scoping, MKU proposal, FR/NFR specification", "Approved project proposal"],
        ["2. Literature Review", "Weeks 2-4", "TF-IDF, Word2Vec, Transformer, SciBERT & gap analysis", "Literature synthesis"],
        ["3. Ingestion & SQLite", "Weeks 4-6", "arXiv API client, Atom XML parser, 5-table SQLite DDL", "ingest.py, db.py, 400 papers"],
        ["4. SciBERT Pipeline", "Weeks 6-8", "Mean pooling, OOM mitigation, incremental .npy writer", "embedder.py, 400 x 768 matrix"],
        ["5. Clustering & Search", "Weeks 8-9", "L2 K-Means sweep, cosine query engine, TF-IDF baseline", "clustering.py, search.py"],
        ["6. Testing & Evaluation", "Weeks 9-11", "Pytest T01-T08 suite, 25-query benchmark, PNG charts", "test_pipeline.py, validation_report.json"],
        ["7. Dashboard & Paper", "Weeks 10-12", "HTTP web dashboard, ReportLab PDF builder, binding", "dashboard.py, Final PDF"],
    ]
    story.append(make_table(wbs_rows, [3.3 * cm, 2.2 * cm, 4.9 * cm, 4.0 * cm], styles))
    story.append(KeepTogether([Spacer(1, 6), draw_gantt_chart(), Paragraph("Figure 3.1: 12-Week Project Gantt Chart Highlighting the Sequential Critical Path", FC)]))

    add_p(story, "3.7 Chapter Summary", H1)
    add_p(
        story,
        "Chapter Three detailed the quantitative experimental methodology, purposive/temporal sampling of 400 arXiv abstracts, conservative preprocessing, SciBERT and K-Means mathematical formulations, ethical rules, and the 12-week critical path schedule.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER FOUR ======================
    add_p(story, "CHAPTER FOUR: SYSTEM ANALYSIS AND REQUIREMENT MODELING", CH)

    add_p(story, "4.1 Introduction", H1)
    add_p(
        story,
        "This chapter analyzes deficiencies in conventional manual literature search workflows, defines the proposed local system's actors and data flows through structured Context, DFD, and UML Use-Case diagrams, specifies functional and non-functional requirements, and establishes feasibility.",
        B,
    )

    add_p(story, "4.2 Analysis of the Existing Literature-Discovery Process", H1)
    add_p(
        story,
        "Under the baseline workflow, a researcher enters isolated keyword strings into an online archive portal, receives hits ranked strictly by token presence or submission date, inspects abstracts one by one, and manually guesses alternative synonyms when coverage appears sparse. Three operational weaknesses emerge: (1) high search iteration cost across interdisciplinary synonyms, (2) absence of thematic clustering over retrieved sets, and (3) inability to compare retrieval methods locally.",
        B,
    )

    add_p(story, "4.3 Proposed System and System Actors", H1)
    add_p(
        story,
        "The proposed system automates acquisition, validation, semantic vectorization, clustering, and dual-mode querying (CLI plus local browser UI). Table 4.1 summarizes the four actors interacting across system boundaries.",
        B,
    )
    add_p(story, "Table 4.1: System Actors and Responsibilities", TC)
    actor_rows = [
        ["Actor", "Category", "System Responsibilities"],
        ["Researcher", "Primary Human User", "Submits natural-language queries, inspects SciBERT vs. TF-IDF rankings, explores cluster themes"],
        ["Administrator / Developer", "Operator / Maintainer", "Configures categories, date ranges, batch sizes, candidate k values, and executes evaluation"],
        ["arXiv Atom API", "External Data Source", "Serves paginated scholarly metadata XML feeds filtered by category and submission date"],
        ["Local File System", "Persistence Subsystem", "Maintains SQLite relational database, .npy vector matrix, pipeline logs, and PNG report assets"],
    ]
    story.append(make_table(actor_rows, [3.6 * cm, 3.3 * cm, 7.5 * cm], styles))

    add_p(story, "4.4 Context Diagram and Data Flow Modeling", H1)
    add_p(
        story,
        "Figure 4.1 presents the Level-0 Context Diagram establishing external system interfaces, while Figure 4.2 decomposes internal data transformations across ingestion (1.0), embedding generation (2.0), K-Means clustering (3.0), and query/dashboard serving (4.0).",
        B,
    )
    story.append(KeepTogether([draw_context_diagram(), Paragraph("Figure 4.1: Level-0 Context Diagram for the Localized Literature Mapping System", FC)]))
    story.append(KeepTogether([draw_dfd_level1(), Paragraph("Figure 4.2: Level-1 Data Flow Diagram Across Relational and Vector Stores", FC)]))

    add_p(story, "4.5 Use-Case Modeling", H1)
    add_p(
        story,
        "Figure 4.3 illustrates the six core use cases across Administrator and Researcher roles, with preconditions and postconditions detailed in Table 4.2.",
        B,
    )
    story.append(KeepTogether([draw_use_case_diagram(), Paragraph("Figure 4.3: UML Use-Case Diagram Across Administrator and Researcher Actors", FC)]))
    add_p(story, "Table 4.2: Detailed Use-Case Specifications (UC1-UC6)", TC)
    uc_rows = [
        ["Use Case", "Actor", "Core Flow & Postcondition"],
        ["UC1: Collect Literature", "Admin", "Builds arXiv query with date/category bounds; respects 3s delay; saves checkpoint state"],
        ["UC2: Clean & Validate", "Admin", "Strips HTML/LaTeX noise; rejects empty/stub abstracts with log warnings; deduplicates on arxiv_id"],
        ["UC3: Generate Vectors", "Admin", "Loads SciBERT in inference mode; encodes pending abstracts in mini-batches; updates .npy & SQLite"],
        ["UC4: Build Clusters", "Admin", "L2-normalizes embeddings; runs K-Means across k sweep; persists Silhouette scores & assignments"],
        ["UC5: Search Literature", "Researcher", "Rejects empty strings; encodes query; ranks papers via cosine similarity; logs latency"],
        ["UC6: Inspect Cluster", "Researcher", "Retrieves cluster members ordered by centroid distance alongside top TF-IDF terms"],
    ]
    story.append(make_table(uc_rows, [3.3 * cm, 2.3 * cm, 8.8 * cm], styles))

    add_p(story, "4.6 Functional and Non-Functional Requirements", H1)
    add_p(story, "Table 4.3 and Table 4.4 specify the verifiable functional and quality requirements enforced by the codebase.", B)
    add_p(story, "Table 4.3: Functional Requirements Specification (FR1-FR10)", TC)
    fr_rows = [
        ["ID", "Functional Requirement", "Implementing Module"],
        ["FR1", "Retrieve arXiv records filtered by category and submission date window", "src/ingest.py"],
        ["FR2", "Clean markup/LaTeX and validate non-empty titles and abstracts", "src/preprocessing.py"],
        ["FR3", "Store unique paper records in SQLite without duplication", "src/db.py"],
        ["FR4", "Generate one 768-dimensional SciBERT vector per valid abstract", "src/embedder.py"],
        ["FR5", "Execute K-Means clustering across user-configurable k values", "src/clustering.py"],
        ["FR6", "Calculate and persist Silhouette coefficients and centroid distances", "src/clustering.py, db.py"],
        ["FR7", "Accept and validate natural-language queries (rejecting blank inputs)", "src/search.py, cli.py"],
        ["FR8", "Rank papers descending by cosine similarity against stored vectors", "src/search.py"],
        ["FR9", "Display paper metadata, similarity score, URL, and assigned cluster ID", "cli.py, dashboard.py"],
        ["FR10", "Log operational progress, rejections, and failures to pipeline.log", "src/config.py"],
    ]
    story.append(make_table(fr_rows, [1.5 * cm, 9.1 * cm, 3.8 * cm], styles))

    add_p(story, "Table 4.4: Non-Functional Quality Requirements", TC)
    nfr_rows = [
        ["Attribute", "Operational Requirement", "Verification Evidence"],
        ["Usability", "Readable ranked output via both terminal CLI and local browser UI", "cli.py, dashboard.py screenshots"],
        ["Performance", "Sub-second semantic querying once model is warm in memory", "228.0 ms in dashboard; 654.49 ms avg in benchmark"],
        ["Reliability", "Interrupted ingestion and batch embedding resume without duplicates", "T08 pytest + per-batch atomic save"],
        ["Maintainability", "Independent single-responsibility modules under src/", "8 cohesive modules + unit test suite"],
        ["Reproducibility", "Fixed random seeds (42), persisted model IDs, and timestamped runs", "cluster_runs & validation_report.json"],
        ["Privacy", "Processes exclusively public open-access metadata locally", "Zero user tracking or third-party analytics"],
    ]
    story.append(make_table(nfr_rows, [2.7 * cm, 6.7 * cm, 5.0 * cm], styles))

    add_p(story, "4.7 Feasibility Analysis", H1)
    add_p(
        story,
        "Technical feasibility was confirmed through mature Python 3.14 ecosystem support (PyTorch, Transformers, Scikit-Learn, SQLite3). Economic feasibility was high because all libraries and datasets are open-source and require zero subscription APIs. Operational feasibility was reinforced by complementing the CLI with an intuitive browser dashboard.",
        B,
    )

    add_p(story, "4.8 Chapter Summary", H1)
    add_p(
        story,
        "Chapter Four modeled system boundaries, data flows, six use cases, ten functional requirements, six non-functional qualities, and project feasibility.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER FIVE ======================
    add_p(story, "CHAPTER FIVE: SYSTEM DESIGN", CH)

    add_p(story, "5.1 Introduction", H1)
    add_p(
        story,
        "This chapter translates Chapter Four requirements into concrete software architecture, conceptual/logical/physical database designs, input-output specifications, and fault-tolerance mechanisms.",
        B,
    )

    add_p(story, "5.2 Modular Architectural Design", H1)
    add_p(
        story,
        "Figure 5.1 depicts the layered architecture separating presentation (CLI and HTTP web dashboard), application services, NLP/ML inference, ingestion, and hybrid persistence. Storing high-dimensional float32 embeddings in an external .npy binary matrix rather than SQLite BLOBs avoids database bloat while keeping relational metadata joins lightweight.",
        B,
    )
    story.append(KeepTogether([draw_architecture_diagram(), Paragraph("Figure 5.1: Modular Layered Architecture Connecting CLI, Web Dashboard, ML Engine, and Hybrid Storage", FC)]))

    add_p(story, "Table 5.1: Python Module Responsibilities", TC)
    mod_rows = [
        ["File Path", "Primary Architectural Responsibility"],
        ["src/config.py", "Filesystem paths, default categories/seeds, dual file+console logging (FR10)"],
        ["src/db.py", "5-table SQLite schema initialization, foreign-key enforcement, CRUD & stats queries"],
        ["src/preprocessing.py", "HTML/XML stripping, conservative LaTeX unwrapping, minimum-length record validation"],
        ["src/ingest.py", "Rate-limited arXiv Atom XML harvesting, retry backoff, checkpoint resume"],
        ["src/embedder.py", "SciBERT loading, attention-mask mean pooling, incremental atomic .npy persistence"],
        ["src/clustering.py", "L2 normalization, K-Means sweep, Silhouette computation, TF-IDF cluster inspection"],
        ["src/search.py", "Query validation, SciBERT cosine ranking, TF-IDF baseline fitting & comparison"],
        ["src/evaluation.py", "25-query Precision@5/MRR@5 benchmark, RAM profiling, matplotlib chart export"],
        ["cli.py / dashboard.py", "Subcommand CLI interface and local Python http.server browser dashboard"],
    ]
    story.append(make_table(mod_rows, [4.2 * cm, 10.2 * cm], styles))

    add_p(story, "5.3 Database Design", H1)
    add_p(story, "5.3.1 Conceptual Design and Entity-Relationship Model", H2)
    add_p(
        story,
        "The conceptual model encompasses five core entities: Paper, Embedding, ClusterRun, ClusterAssignment, and QueryLog (Figure 5.2). A Paper holds at most one active Embedding per model version (enforced via UNIQUE(paper_id, model_name)) and may participate in multiple historical ClusterRun experiments via the associative ClusterAssignment entity.",
        B,
    )
    story.append(KeepTogether([draw_erd_diagram(), Paragraph("Figure 5.2: Entity-Relationship Diagram (ERD) for the Normalized 5-Table SQLite Schema", FC)]))

    add_p(story, "5.3.2 Logical Design", H2)
    add_p(story, "Table 5.2 summarizes the attributes, keys, and referential constraints across all five relational entities.", B)
    add_p(story, "Table 5.2: Logical Relational Schema Specification", TC)
    log_rows = [
        ["Entity (Table)", "Primary / Unique Keys", "Attributes & Foreign Keys"],
        ["Paper (papers)", "PK id; UQ arxiv_id", "title, abstract, authors, categories, published_date, paper_url, created_at"],
        ["Embedding (embeddings)", "PK embedding_id; UQ(paper_id, model_name)", "FK paper_id -> papers(id), model_name, dimension, file_path, row_index, created_at"],
        ["ClusterRun (cluster_runs)", "PK run_id", "algorithm, k, random_seed, silhouette_score, sample_size, model_name, created_at"],
        ["ClusterAssignment", "PK(run_id, paper_id)", "FK run_id -> cluster_runs, FK paper_id -> papers, cluster_id, distance_to_centroid"],
        ["QueryLog (query_logs)", "PK query_id", "query_text, result_count, duration_ms, created_at"],
    ]
    story.append(make_table(log_rows, [3.6 * cm, 4.2 * cm, 6.6 * cm], styles))

    add_p(story, "5.3.3 Physical SQLite Schema Design", H2)
    add_p(
        story,
        "Physical tables enable SQLite foreign-key cascading (PRAGMA foreign_keys = ON) and create B-tree indexes on papers(published_date) and cluster_assignments(run_id, cluster_id) to accelerate temporal filtering and cluster-inspection lookups:",
        B,
    )
    ddl_sample = """CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    arxiv_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    authors TEXT, categories TEXT, published_date TEXT, paper_url TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_papers_date ON papers(published_date);

CREATE TABLE IF NOT EXISTS embeddings (
    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL,
    model_name TEXT NOT NULL, dimension INTEGER NOT NULL,
    file_path TEXT NOT NULL, row_index INTEGER NOT NULL, created_at TEXT NOT NULL,
    UNIQUE(paper_id, model_name),
    FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
);"""
    story.append(Preformatted(ddl_sample, styles["Code"]))

    add_p(story, "5.4 Input, Output, and Error-Handling Design", H1)
    add_p(
        story,
        "Administrative inputs accept category lists, ISO YYYY-MM-DD date filters, page sizes (1-2000), batch sizes (>= 1), sequence truncation limits (32-512), and candidate cluster counts (2 <= k < N). Invalid ranges or blank queries are rejected immediately with explanatory messages. Search outputs render rank, cosine score, assigned cluster badge, arXiv ID, publication date, category tags, direct arXiv hyperlink, and truncated abstract preview.",
        B,
    )
    add_p(
        story,
        "Error handling follows strict fail-loud guarantees: (1) HTTP 429/5xx responses retry via bounded exponential backoff; (2) malformed XML feeds or empty abstracts log warnings with identifiers; (3) missing transformer weights raise actionable connectivity/cache exceptions; (4) vector-to-database row mismatches halt before corrupting indices; and (5) matrix updates write to a .npy.tmp file before atomic os.replace() promotion.",
        B,
    )

    add_p(story, "5.5 Chapter Summary", H1)
    add_p(
        story,
        "Chapter Five defined the layered Python module structure, 5-table ERD and physical SQLite schema, input/output contracts, and atomic fault-tolerance mechanisms.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER SIX ======================
    add_p(story, "CHAPTER SIX: SYSTEM IMPLEMENTATION, TESTING, AND VALIDATION", CH)

    add_p(story, "6.1 Introduction", H1)
    add_p(
        story,
        "This chapter documents the concrete implementation stack, key algorithmic mechanisms, automated test execution (T01-T08), hardware memory optimization during live SciBERT inference, clustering and TF-IDF benchmark findings, and the interactive web dashboard.",
        B,
    )

    add_p(story, "6.2 Implementation Toolchain", H1)
    add_p(story, "Table 6.1 lists the verified runtime library versions executed under Python 3.14.6 (64-bit) on Windows.", B)
    add_p(story, "Table 6.1: Implemented Software Toolchain", TC)
    tool_rows = [
        ["Component", "Verified Package / Version", "System Role"],
        ["Language Runtime", "Python 3.14.6 (venv isolated)", "Core orchestration, CLI, and standard-library http.server UI"],
        ["HTTP & XML Parsing", "requests 2.34.2 + xml.etree.ElementTree", "Rate-limited arXiv Atom API queries and XML extraction"],
        ["Relational Storage", "sqlite3 (SQLite standard library)", "5-table ACID persistence for metadata, runs, and query logs"],
        ["Deep Learning Inference", "torch 2.15.0 + transformers 5.23.0", "SciBERT tokenization and CPU tensor inference"],
        ["Vector Math & ML", "numpy 2.5.5 + scikit-learn 1.9.1", "Cosine similarity, L2 normalization, K-Means, Silhouette, TF-IDF"],
        ["Testing & Diagnostics", "pytest 9.2.0 + matplotlib 3.11.2 + psutil 7.2.2", "Automated tests T01-T08, PNG charts, RSS memory profiling"],
        ["Version Control", "Git + GitHub (KariukiJoseck/kariukiJoseck)", "Source tracking with .gitignore excluding runtime binaries"],
    ]
    story.append(make_table(tool_rows, [3.6 * cm, 4.7 * cm, 6.1 * cm], styles))

    add_p(story, "6.3 Core Implementation Walkthrough", H1)
    add_p(
        story,
        "Attention-mask-aware mean pooling prevents [PAD] states from diluting semantic averages across variable-length abstracts. Listing 6.1 shows the implemented PyTorch pooling operator in src/embedder.py.",
        B,
    )
    pool_code = """def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    \"\"\"Attention-mask-aware mean pooling across sequence tokens.\"\"\"
    weights = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
    summed = (hidden_states * weights).sum(dim=1)
    counts = weights.sum(dim=1).clamp(min=1e-9)
    return summed / counts"""
    story.append(Preformatted(pool_code, styles["Code"]))
    add_p(
        story,
        "To eliminate OpenBLAS multi-thread arena allocation failures observed on consumer Windows workstations, cli.py and dashboard.py configure OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=2, and MKL_NUM_THREADS=2 prior to importing numerical libraries. Furthermore, generate_embeddings() persists each mini-batch atomically to disk and SQLite followed by gc.collect(), ensuring zero progress loss under unexpected interruption.",
        B,
    )

    add_p(story, "6.4 Automated System Verification (Test Plan T01-T08)", H1)
    add_p(
        story,
        "All eight test cases from the System Test Plan were automated in tests/test_pipeline.py using isolated pytest tmp_path databases, mock Atom XML feeds, and deterministic tensor encoders verifying padding isolation. Executing 'python -m pytest -v' passed 6/6 test functions (100% coverage of T01-T08).",
        B,
    )
    add_p(story, "Table 6.2: Automated System Test Plan Verification Results", TC)
    test_rows = [
        ["Test ID", "Verification Case", "Observed Runtime Result", "Status"],
        ["T01", "Retrieve valid API XML page", "3 valid records parsed and committed to SQLite", "PASSED"],
        ["T02", "Submit duplicate identifier", "INSERT OR IGNORE skipped 3 duplicates; count remained 3", "PASSED"],
        ["T03", "Process empty abstract (2601.99999)", "Rejected by validate_record and logged to pipeline.log", "PASSED"],
        ["T04", "Generate batch vectors + mask check", "3 vectors saved; padded 999.0 noise strictly ignored", "PASSED"],
        ["T05", "Run K-Means for multiple k", "Silhouette scores (0.5556, 1.0000) & assignments saved", "PASSED"],
        ["T06", "Search with valid natural-language query", "Ranked hits returned with score & cluster assignment", "PASSED"],
        ["T07", "Search with empty/whitespace query", "ValueError raised ('Search query cannot be empty')", "PASSED"],
        ["T08", "Restart interrupted 2-page ingestion", "Page 1 duplicates skipped; Page 2 new records appended (total=6)", "PASSED"],
    ]
    story.append(make_table(test_rows, [1.6 * cm, 4.2 * cm, 6.6 * cm, 2.0 * cm], styles))

    add_p(story, "6.5 Live Ingestion and Memory Bottleneck Resolution", H1)
    add_p(
        story,
        f"Executing live ingestion harvested {total_papers} English-language abstracts across 4 paginated arXiv API responses in 40 seconds (18:52:51 to 18:53:31 on 18 November 2026), with 0 duplicates and 0 malformed rejections. Table 6.3 contrasts the initial unsuccessful transformer inference run against the mitigated production run.",
        B,
    )
    add_p(story, "Table 6.3: SciBERT CPU Inference Runs — Unsuccessful OOM vs. Mitigated Production Run", TC)
    oom_rows = [
        ["Run Configuration", "Batch / MaxLen", "Outcome", "Elapsed Time & Memory"],
        ["Attempt 1 (Unmitigated)", "16 / 512 tokens", "Failed at batch 240/400 (DefaultCPUAllocator 83.95 MB OOM + OpenBLAS error)", "0 saved vectors (lost at crash)"],
        ["Attempt 2 (Mitigated)", "4 / 256 tokens", "Succeeded 400/400 (incremental batch save + gc.collect + OpenBLAS=1)", f"1292.93s (~3.23s/paper); {vec_mb:.2f} MB file; {mem_mb:.2f} MB RAM"],
    ]
    story.append(make_table(oom_rows, [3.4 * cm, 2.8 * cm, 4.8 * cm, 3.4 * cm], styles))

    if db_snap.get("categories"):
        add_p(story, "Table 6.4 presents the primary arXiv category distribution recorded inside SQLite across the 400 ingested abstracts.", B)
        add_p(story, "Table 6.4: Primary arXiv Category Distribution in Harvested Corpus (N = 400)", TC)
        cat_rows = [["Primary arXiv Category", "Paper Count", "Share (%)"]]
        for cname, cnt in db_snap["categories"]:
            cat_rows.append([cname, str(cnt), f"{(cnt / max(1, total_papers)) * 100:.1f}%"])
        story.append(make_table(cat_rows, [5.4 * cm, 4.5 * cm, 4.5 * cm], styles))

    add_p(story, "6.6 Clustering Sweep and Semantic Map Inspection", H1)
    add_p(
        story,
        f"K-Means clustering across k in {{4, 6, 8, 10, 12}} (random_seed=42, n_init=10) over L2-normalized {emb_dim}-dimensional SciBERT vectors selected k={best_k} with peak Silhouette score {best_sil:.4f} (Table 6.5 and Figure 6.1).",
        B,
    )
    add_p(story, "Table 6.5: K-Means Evaluation Metrics Across Candidate Cluster Counts (N = 400)", TC)
    k_rows = [["Run ID", "k", "Silhouette Score", "Inertia", "Runtime (s)", "Assessment"]]
    for item in cl.get("tested_k", []):
        k_val = item["k"]
        note = "Optimal Selected" if k_val == best_k else ("Secondary inflection" if k_val == 10 else "Over-partitioned")
        k_rows.append([str(item["run_id"]), str(k_val), f"{item['silhouette_score']:.4f}", f"{item['inertia']:.2f}", f"{item['duration_s']:.3f}", note])
    story.append(make_table(k_rows, [1.6 * cm, 1.3 * cm, 2.8 * cm, 2.2 * cm, 2.4 * cm, 4.1 * cm], styles))

    add_figure_img(story, REPORTS_DIR / "silhouette_scores.png", "Figure 6.1: K-Means Silhouette Score Across Candidate Cluster Counts (k=4..12)", styles, max_h=8.2 * cm)
    add_figure_img(story, REPORTS_DIR / "cluster_projection_pca.png", "Figure 6.2: 2D PCA Semantic Map of 400 Abstracts Colored by K-Means Cluster (k=4)", styles, max_h=8.8 * cm)

    add_p(
        story,
        "As shown in Figure 6.2 and Table 6.6, Cluster 2 (n = 68, 17.0%) isolates mathematical optimization, control theory, convex duality, and asymptotic convergence bounds cleanly in the lower-left region. Meanwhile, Clusters 0 (n = 106), 1 (n = 104), and 3 (n = 122) partition tightly interwoven machine learning, preference-alignment/VLM, and agentic-governance papers, explaining why geometric Silhouette scores remain modest (~0.0484) across continuous AI topics.",
        B,
    )
    add_p(story, "Table 6.6: Sample Cluster Evaluation Record (k = 4, run_id = 6)", TC)
    prof_rows = [["Cluster ID", "Size", "Top Extracted Terms", "Centroid-Nearest Representative Title"]]
    for p in cl.get("cluster_profiles", []):
        prof_rows.append([
            f"Cluster {p['cluster_id']}",
            f"{p['size']} ({p['size']/max(1, total_papers)*100:.1f}%)",
            ", ".join(p.get("top_terms", [])[:6]),
            p.get("representative_title", ""),
        ])
    story.append(make_table(prof_rows, [2.1 * cm, 2.1 * cm, 4.4 * cm, 5.8 * cm], styles))

    add_p(story, "6.7 Retrieval Benchmarking: SciBERT vs. TF-IDF Baseline", H1)
    add_p(
        story,
        f"Across {rb.get('evaluated_queries', 25)} sampled title queries (top_k = {rb.get('top_k', 5)}), Table 6.7 and Figure 6.3 compare SciBERT semantic search against the TF-IDF lexical baseline.",
        B,
    )
    add_p(story, "Table 6.7: Quantitative Retrieval Benchmark — SciBERT vs. TF-IDF (25 Queries, Top-5)", TC)
    bench_rows = [
        ["Retrieval Method", "Precision@5", "MRR@5", "Avg. Query Latency (ms)", "Index Build / Fit Time"],
        ["SciBERT Semantic", f"{sci_p5:.4f}", f"{sci_mrr:.4f}", f"{sci_ms:.2f}", "1292.93s (400 x 768 pre-encoded)"],
        ["TF-IDF Lexical Baseline", f"{tf_p5:.4f}", f"{tf_mrr:.4f}", f"{tf_ms:.2f}", f"{tf_fit:.3f}s (20k bigrams)"],
    ]
    story.append(make_table(bench_rows, [3.6 * cm, 2.2 * cm, 2.2 * cm, 3.0 * cm, 3.4 * cm], styles))
    add_figure_img(story, REPORTS_DIR / "scibert_vs_tfidf.png", "Figure 6.3: Retrieval Quality Comparison — SciBERT Semantic vs. TF-IDF Baseline", styles, max_h=8.0 * cm)

    add_p(
        story,
        "SciBERT delivered a +37.2% relative gain in Mean Reciprocal Rank (MRR@5 = 0.5233 versus 0.3813), positioning primary-category matches substantially closer to Rank 1. Precision@5 remained essentially tied (0.2400 versus 0.2480) because strict single-category matching penalizes cross-listed cs.CL/cs.LG/cs.AI papers equally and raw mean-pooled SciBERT exhibits mild vector anisotropy (scores compressed within 0.66-0.71). However, qualitative lexical-gap queries (Table 6.8) demonstrate clear semantic superiority when exact query keywords do not appear in target titles.",
        B,
    )
    add_p(story, "Table 6.8: Qualitative Comparison on Conceptual Lexical-Gap Benchmark Queries", TC)
    qual_rows = [["Test Query", "SciBERT Rank-1 / Key Conceptual Match", "TF-IDF Rank-1 Lexical Match"]]
    for qitem in val.get("qualitative_samples", []):
        s1 = qitem["scibert_top3"][0] if qitem.get("scibert_top3") else {}
        t1 = qitem["tfidf_top3"][0] if qitem.get("tfidf_top3") else {}
        qual_rows.append([
            qitem.get("query", ""),
            f"{s1.get('title', '')} (Score {s1.get('score', 0):.4f}, C{s1.get('cluster', '-')})",
            f"{t1.get('title', '')} (Score {t1.get('score', 0):.4f})",
        ])
    story.append(make_table(qual_rows, [4.2 * cm, 5.4 * cm, 4.8 * cm], styles))

    add_p(story, "6.8 Local Web Dashboard Implementation and Visual Demonstration", H1)
    add_p(
        story,
        "To make the system immediately accessible to non-technical researchers and examiners without requiring terminal commands, dashboard.py exposes a zero-dependency local web server (http://127.0.0.1:8000) backed directly by SemanticSearcher, TFIDFBaselineSearcher, and SQLite. Figures 6.4, 6.5, and 6.6 illustrate the three interactive dashboard views.",
        B,
    )
    add_figure_img(story, REPORTS_DIR / "dashboard_search.png", "Figure 6.4: Live Web Dashboard — Side-by-Side SciBERT (228.0 ms) vs. TF-IDF (7.4 ms) Query Comparison", styles, max_h=8.8 * cm)
    add_figure_img(story, REPORTS_DIR / "dashboard_clusters.png", "Figure 6.5: Live Web Dashboard — Cluster Explorer Showing Cluster 0 (106 Papers) and Centroid Distances", styles, max_h=8.8 * cm)
    add_figure_img(story, REPORTS_DIR / "dashboard_metrics.png", "Figure 6.6: Live Web Dashboard — KPI Summary Cards and Embedded Evaluation Visualizations", styles, max_h=8.8 * cm)

    add_p(
        story,
        "Notice in Figure 6.4 how the interactive query 'reducing memory footprint of large language models' returns DynaDFlash (0.7106, Cluster 3) and MarineSparkLM-4B: A Lightweight Language Model Built by Parameter-Efficient Adaptation (0.7031, Cluster 3) via SciBERT in 228.0 ms, whereas TF-IDF surfaces 'HEAMS: Holistic Evaluation of Agent Memory Systems' (0.1450) as a false positive triggered purely by the token 'memory'.",
        B,
    )

    add_p(story, "6.9 Changeover Strategy and Chapter Summary", H1)
    add_p(
        story,
        "A parallel phased changeover strategy was adopted: researchers operate the local dashboard alongside existing web portals for exploratory semantic clustering and synonym-rich discovery before optional departmental intranet deployment. Chapter Six documented the verified implementation, automated tests, OOM mitigation, clustering metrics, TF-IDF benchmarks, and live dashboard demonstration.",
        B,
    )
    story.append(PageBreak())

    # ====================== CHAPTER SEVEN ======================
    add_p(story, "CHAPTER SEVEN: LIMITATIONS, CONCLUSIONS AND RECOMMENDATIONS", CH)

    add_p(story, "7.1 Limitations", H1)
    for lim in [
        "Abstract-Only Representation: Processing remained restricted to titles and abstracts rather than full-text PDFs, equations, figures, or citation graphs.",
        "CPU Hardware Latency: Local CPU transformer encoding averaged 3.23 seconds per abstract (21.55 minutes for 400 records) and ~228-654 ms per query, requiring low-memory batching and truncation (batch=4, max_length=256).",
        "Raw Transformer Vector Anisotropy: Without contrastive sentence-pair fine-tuning, raw mean-pooled SciBERT vectors occupied a narrow cosine band (0.66-0.71), moderating top-5 Precision@5 differentiation against TF-IDF.",
        "Hard Partitioning & Proxy Labels: K-Means enforces rigid cluster boundaries over overlapping AI themes (best silhouette = 0.0484), and primary arXiv category matching serves only as an imperfect silver standard for human relevance.",
    ]:
        add_b(story, lim, BL)

    add_p(story, "7.2 Conclusions", H1)
    add_p(
        story,
        "Evaluating all four research questions against empirical evidence confirms the project achieved its primary objective:",
        B,
    )
    for ans in [
        "RQ1 (Semantic vs. Lexical): SciBERT improved MRR@5 by +37.2% over TF-IDF (0.5233 vs. 0.3813) and resolved conceptual queries lacking exact keyword overlap (such as linking 'Nesterov acceleration' and 'Augmented Lagrangian' to iterative optimization convergence).",
        "RQ2 (Cluster Count k): Increasing k beyond 4 fragmented tightly overlapping machine-learning literature and lowered Silhouette scores from 0.0484 (k=4) to 0.0351 (k=12), while k=4 isolated optimization/control (Cluster 2) from applied ML/agentic clusters.",
        "RQ3 (Local Compute Trade-Offs): Local execution stays viable within 386.63 MB RAM and 1.17 MB vector storage when batch size, truncation length, incremental persistence, and OpenBLAS thread caps are tuned explicitly for consumer hardware.",
        "RQ4 (Cosine Similarity Utility): Cosine ranking paired with cluster tags provides immediate, explainable literature exploration at ~228 ms warm browser response time.",
    ]:
        add_b(story, ans, BL)

    add_p(story, "7.3 Recommendations for Future Work", H1)
    for rec in [
        "Adopt Contrastive Scientific Encoders: Evaluate SPECTER2 or SimCSE-tuned SciBERT weights to eliminate embedding anisotropy and improve both Silhouette separation and Precision@5.",
        "Explore Density-Based Clustering: Compare UMAP + HDBSCAN against K-Means to allow organic cluster counts and outlier detection across interdisciplinary preprints.",
        "Scale Retrieval with Approximate Nearest Neighbors: Integrate FAISS HNSW indexing when expanding corpora beyond 20,000 abstracts.",
        "Construct a Gold-Standard Human Relevance Benchmark: Collect expert relevance annotations across cs.LG, cs.CL, and math.OC to validate Precision@k beyond single primary-category tags.",
    ]:
        add_b(story, rec, BL)

    add_p(story, "7.4 Final Summary", H1)
    add_p(
        story,
        "This study demonstrated that a modular, reproducible, open-source Python pipeline combining arXiv harvesting, normalized SQLite persistence, SciBERT contextual encoding, K-Means clustering, and a local browser dashboard meaningfully improves conceptual literature discovery on standard consumer hardware.",
        B,
    )
    story.append(PageBreak())

    # ====================== REFERENCES ======================
    add_p(story, "REFERENCES", CH)
    refs = [
        "BELTAGY, I., LO, K. and COHAN, A. (2019) 'SciBERT: A pretrained language model for scientific text', <i>arXiv preprint arXiv:1903.10676</i>.",
        "DEVLIN, J., CHANG, M.-W., LEE, K. and TOUTANOVA, K. (2019) 'BERT: Pre-training of deep bidirectional transformers for language understanding', <i>Proceedings of NAACL-HLT</i>, pp. 4171-4186.",
        "HUGGING FACE (2026) <i>Transformers documentation</i>. Available at: https://huggingface.co/docs/transformers (Accessed: 8 October 2026).",
        "MANNING, C.D., RAGHAVAN, P. and SCHUTZE, H. (2008) <i>Introduction to Information Retrieval</i>. Cambridge: Cambridge University Press.",
        "MIKOLOV, T., SUTSKEVER, I., CHEN, K., CORRADO, G.S. and DEAN, J. (2013) 'Distributed representations of words and phrases and their compositionality', <i>Advances in Neural Information Processing Systems</i>, 26, pp. 3111-3119.",
        "PEDREGOSA, F. et al. (2011) 'Scikit-learn: Machine learning in Python', <i>Journal of Machine Learning Research</i>, 12, pp. 2825-2830.",
        "SALTON, G., WONG, A. and YANG, C.S. (1975) 'A vector space model for automatic indexing', <i>Communications of the ACM</i>, 18(11), pp. 613-620.",
        "VASWANI, A., SHAZEER, N., PARMAR, N., USZKOREIT, J., JONES, L., GOMEZ, A.N., KAISER, L. and POLOSUKHIN, I. (2017) 'Attention is all you need', <i>Advances in Neural Information Processing Systems</i>, 30, pp. 5998-6008.",
        "WOLF, T. et al. (2020) 'Transformers: State-of-the-art natural language processing', <i>Proceedings of EMNLP: System Demonstrations</i>, pp. 38-45.",
    ]
    for r in refs:
        story.append(Paragraph(clean_pdf_text(r), styles["Ref"]))
    story.append(PageBreak())

    # ====================== APPENDICES (10+ Pages) ======================
    add_p(story, "APPENDICES", CH)

    # Appendix A: Full Database Schema & Live SQLite Inspection
    add_p(story, "APPENDIX A: COMPLETE SQLITE SCHEMA AND LIVE DATABASE LOGS", H1)
    add_p(story, "Listing A.1 shows the complete database initialization script from src/db.py, followed by live cluster_runs and query_logs records extracted from data/literature.db.", SB)
    story.append(Preformatted(read_code_excerpt("src/db.py", max_lines=125), styles["Code"]))

    if db_snap.get("cluster_runs"):
        add_p(story, "Table A.1: Live Stored Cluster Runs (data/literature.db -> cluster_runs)", TC)
        cr_rows = [["run_id", "Algorithm", "k", "Seed", "Silhouette", "Sample", "Created At"]]
        for cr in db_snap["cluster_runs"]:
            cr_rows.append([str(cr["run_id"]), cr["algorithm"], str(cr["k"]), str(cr["random_seed"]), f"{cr['sil']:.4f}", str(cr["sample_size"]), cr["created_at"][:19]])
        story.append(make_table(cr_rows, [1.3 * cm, 1.8 * cm, 1.0 * cm, 1.2 * cm, 2.0 * cm, 1.6 * cm, 5.5 * cm], styles))

    if db_snap.get("query_logs"):
        add_p(story, "Table A.2: Live Recorded Query Logs (data/literature.db -> query_logs)", TC)
        ql_rows = [["query_id", "Query Text", "Hits", "Latency (ms)", "Timestamp"]]
        for ql in db_snap["query_logs"]:
            ql_rows.append([str(ql["query_id"]), ql["query_text"], str(ql["result_count"]), f"{ql['ms']:.2f}", ql["created_at"][:19]])
        story.append(make_table(ql_rows, [1.5 * cm, 6.2 * cm, 1.3 * cm, 2.1 * cm, 3.3 * cm], styles))
    story.append(PageBreak())

    # Appendix B: Core Source Code Listings
    add_p(story, "APPENDIX B: CORE SYSTEM SOURCE CODE LISTINGS", H1)
    code_modules = [
        ("Listing B.1: Data Ingestion & Rate-Limited arXiv Client (src/ingest.py)", "src/ingest.py", 115),
        ("Listing B.2: Text Cleaning & Validation Module (src/preprocessing.py)", "src/preprocessing.py", 70),
        ("Listing B.3: SciBERT Batch Embedder & Atomic Persistence (src/embedder.py)", "src/embedder.py", 120),
        ("Listing B.4: L2-Normalized K-Means & Silhouette Analysis (src/clustering.py)", "src/clustering.py", 110),
        ("Listing B.5: Cosine Similarity & TF-IDF Search Engine (src/search.py)", "src/search.py", 115),
        ("Listing B.6: Automated Test Suite Covering T01-T08 (tests/test_pipeline.py)", "tests/test_pipeline.py", 120),
        ("Listing B.7: Local Interactive Web Dashboard Entrypoint (dashboard.py)", "dashboard.py", 110),
    ]
    for title_txt, rel_p, m_lines in code_modules:
        add_p(story, title_txt, H2)
        story.append(Preformatted(read_code_excerpt(rel_p, max_lines=m_lines), styles["Code"]))
    story.append(PageBreak())

    # Appendix C: User Operations & Deployment Guide
    add_p(story, "APPENDIX C: USER OPERATIONS AND DEPLOYMENT GUIDE", H1)
    guide_steps = [
        "1. Environment Setup: Create and activate the Python virtual environment ('python -m venv venv && source venv/Scripts/activate') and install packages ('pip install -r requirements.txt').",
        "2. Database Initialization: Run 'python cli.py init-db' to create the 5-table SQLite schema at data/literature.db.",
        "3. Metadata Harvesting: Run 'python cli.py ingest --categories cs.LG cs.CL cs.AI cs.CC math.OC --date-from 2026-01-01 --date-to 2026-11-15 --page-size 100 --max-results 400'. Use '--resume' if interrupted.",
        "4. SciBERT Vector Extraction: Run 'python cli.py embed --batch-size 4 --max-length 256' for low-memory incremental encoding.",
        "5. Clustering & Evaluation: Run 'python cli.py cluster --k-values 4 6 8 10 12' and 'python cli.py evaluate --k-values 4 6 8 10 12 --sample-queries 25 --top-k 5' to generate JSON metrics and PNG charts.",
        "6. Automated Verification: Run 'python -m pytest -v' to confirm all 6 unit/integration checks (T01-T08) pass.",
        "7. Interactive Discovery: Run 'python cli.py interactive' for terminal search or 'python dashboard.py' and visit http://127.0.0.1:8000 for browser-based search, cluster inspection, and plots.",
    ]
    for step in guide_steps:
        add_p(story, step, SB)
    story.append(PageBreak())

    # Appendix D: Pipeline Execution Log Excerpt
    add_p(story, "APPENDIX D: VERIFIED PIPELINE EXECUTION LOG AND VALIDATION REPORT", H1)
    add_p(story, "Below is the verified log tail from data/logs/pipeline.log and the complete validation_report.json summary confirming reproducible execution.", SB)
    log_path = DATA_DIR / "logs" / "pipeline.log"
    if log_path.exists():
        log_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]
        wrapped_log = "\n".join(clean_pdf_text(l)[:82] for l in log_lines)
        story.append(Preformatted(wrapped_log, styles["Code"]))
    if REPORT_JSON.exists():
        add_p(story, "Listing D.1: Final validation_report.json Summary", H2)
        story.append(Preformatted(read_code_excerpt("data/reports/validation_report.json", max_lines=130), styles["Code"]))

    return story


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    val = load_validation_data()
    db_snap = load_db_snapshot()
    styles = build_styles()
    story = build_story(val, db_snap, styles)

    doc = MKUDocTemplate(str(OUTPUT_PDF), pagesize=A4)
    doc.multiBuild(story)
    print(f"Successfully generated MKU Project Paper PDF: {OUTPUT_PDF}")
    print(f"Total pages generated: {doc.page}")


if __name__ == "__main__":
    main()