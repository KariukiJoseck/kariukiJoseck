# src/ingest.py
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import time
from typing import Optional
import xml.etree.ElementTree as ET

import requests

from src.config import (
    ARXIV_API_URL,
    DEFAULT_DELAY_SECONDS,
    LOGS_DIR,
    get_logger,
)
from src.db import insert_paper, utc_now_iso
from src.preprocessing import clean_text, validate_record

logger = get_logger(__name__)

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


@dataclass
class IngestionStats:
    fetched: int = 0
    inserted: int = 0
    duplicates: int = 0
    rejected: int = 0
    pages: int = 0


def extract_arxiv_id(raw_id: str) -> str:
    """Extract canonical arXiv identifier without version suffix (e.g. 2401.12345)."""
    identifier = raw_id.split("/abs/")[-1].strip()
    return re.sub(r"v\d+$", "", identifier)


def build_arxiv_query(
    categories: list[str],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> str:
    """Validate inputs (Section 5.4) and construct arXiv API search_query."""
    cleaned_cats = [c.strip() for c in categories if c.strip()]
    if not cleaned_cats:
        raise ValueError("At least one arXiv category must be provided (e.g. cs.LG).")

    cat_expr = " OR ".join(f"cat:{c}" for c in cleaned_cats)
    if len(cleaned_cats) > 1:
        cat_expr = f"({cat_expr})"

    if date_from or date_to:
        try:
            start_dt = (
                datetime.strptime(date_from, "%Y-%m-%d")
                if date_from
                else datetime(1991, 7, 1)
            )
            end_dt = (
                datetime.strptime(date_to, "%Y-%m-%d")
                if date_to
                else datetime.utcnow()
            )
        except ValueError as exc:
            raise ValueError("Invalid date format. Use YYYY-MM-DD (e.g. 2026-01-01).") from exc

        if start_dt > end_dt:
            raise ValueError(f"Invalid date range: {date_from} is after {date_to}.")

        start_str = start_dt.strftime("%Y%m%d0000")
        end_str = end_dt.strftime("%Y%m%d2359")
        return f"{cat_expr} AND submittedDate:[{start_str} TO {end_str}]"

    return cat_expr


def parse_arxiv_feed(xml_text: str) -> tuple[int, list[dict[str, str]]]:
    """Parse Atom XML response into totalResults and raw paper dictionaries."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed XML response from arXiv API: {exc}") from exc

    total_el = root.find("opensearch:totalResults", ATOM_NS)
    total_results = int(total_el.text) if total_el is not None and total_el.text else 0

    records: list[dict[str, str]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=ATOM_NS).strip()
        raw_title = entry.findtext("atom:title", default="", namespaces=ATOM_NS)

        # arXiv reports API errors as an Atom <entry> with <title>Error</title>
        if raw_title.strip().lower() == "error":
            err_msg = entry.findtext("atom:summary", default="Unknown arXiv error", namespaces=ATOM_NS)
            raise RuntimeError(f"arXiv API returned error entry: {err_msg}")

        raw_abstract = entry.findtext("atom:summary", default="", namespaces=ATOM_NS)
        published_date = entry.findtext("atom:published", default="", namespaces=ATOM_NS).strip()

        authors = ", ".join(
            a.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
            for a in entry.findall("atom:author", ATOM_NS)
            if a.findtext("atom:name", default="", namespaces=ATOM_NS).strip()
        )
        categories = " ".join(
            c.attrib.get("term", "").strip()
            for c in entry.findall("atom:category", ATOM_NS)
            if c.attrib.get("term")
        )

        arxiv_id = extract_arxiv_id(raw_id)
        records.append(
            {
                "arxiv_id": arxiv_id,
                "title": clean_text(raw_title),
                "abstract": clean_text(raw_abstract),
                "authors": authors,
                "categories": categories,
                "published_date": published_date,
                "paper_url": raw_id,
                "created_at": utc_now_iso(),
            }
        )
    return total_results, records


class ArxivClient:
    """Rate-limited arXiv API client with bounded exponential backoff."""

    def __init__(
        self,
        delay_seconds: float = DEFAULT_DELAY_SECONDS,
        max_retries: int = 5,
        max_backoff: float = 60.0,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.delay_seconds = max(0.0, delay_seconds)
        self.max_retries = max_retries
        self.max_backoff = max_backoff
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": "SemanticLitMapper/1.0 (Academic NLP Research Pipeline)"}
        )
        self._last_request_ts: Optional[float] = None

    def _respect_rate_limit(self) -> None:
        if self._last_request_ts is not None and self.delay_seconds > 0:
            elapsed = time.monotonic() - self._last_request_ts
            remaining = self.delay_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def fetch_page(
        self, search_query: str, start: int = 0, max_results: int = 100
    ) -> str:
        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        for attempt in range(self.max_retries + 1):
            self._respect_rate_limit()
            try:
                self._last_request_ts = time.monotonic()
                response = self.session.get(ARXIV_API_URL, params=params, timeout=30)

                if response.status_code in (429, 500, 502, 503, 504):
                    retry_after = response.headers.get("Retry-After")
                    wait_time = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else min(self.max_backoff, 2.0 * (2**attempt))
                    )
                    if attempt == self.max_retries:
                        response.raise_for_status()
                    logger.warning(
                        "HTTP %s from arXiv at start=%d; retrying in %.1fs (attempt %d/%d)",
                        response.status_code,
                        start,
                        wait_time,
                        attempt + 1,
                        self.max_retries,
                    )
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()
                return response.text

            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    logger.error("arXiv request failed permanently at start=%d: %s", start, exc)
                    raise
                wait_time = min(self.max_backoff, 2.0 * (2**attempt))
                logger.warning(
                    "Network error (%s) at start=%d; retrying in %.1fs (attempt %d/%d)",
                    exc,
                    start,
                    wait_time,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(wait_time)

        raise RuntimeError("Unreachable retry loop termination")


def _checkpoint_path() -> Path:
    return LOGS_DIR / "ingest_checkpoint.json"


def _load_checkpoint(query: str) -> int:
    path = _checkpoint_path()
    if not path.exists():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("search_query") == query:
            return int(data.get("next_start", 0))
    except (json.JSONDecodeError, OSError, ValueError):
        pass
    return 0


def _save_checkpoint(query: str, next_start: int) -> None:
    path = _checkpoint_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"search_query": query, "next_start": next_start}),
        encoding="utf-8",
    )


def _clear_checkpoint() -> None:
    path = _checkpoint_path()
    if path.exists():
        path.unlink()


def run_ingestion(
    conn: sqlite3.Connection,
    categories: list[str],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    page_size: int = 100,
    max_records: int = 200,
    resume: bool = False,
    client: Optional[ArxivClient] = None,
) -> IngestionStats:
    """Paginate through arXiv API, clean/validate records, and store uniquely."""
    if not (1 <= page_size <= 2000):
        raise ValueError("page_size must be between 1 and 2000.")
    if max_records < 1:
        raise ValueError("max_records must be >= 1.")

    search_query = build_arxiv_query(categories, date_from, date_to)
    api_client = client or ArxivClient()
    stats = IngestionStats()

    start = _load_checkpoint(search_query) if resume else 0
    logger.info(
        "Starting ingestion: query='%s', start=%d, page_size=%d, max_records=%d",
        search_query,
        start,
        page_size,
        max_records,
    )

    while stats.fetched < max_records:
        batch_limit = min(page_size, max_records - stats.fetched)
        xml_text = api_client.fetch_page(
            search_query=search_query, start=start, max_results=batch_limit
        )
        total_available, records = parse_arxiv_feed(xml_text)
        stats.pages += 1

        if not records:
            logger.info("No more entries returned at start=%d; stopping.", start)
            break

        for rec in records:
            stats.fetched += 1
            is_valid, reason = validate_record(
                rec["arxiv_id"], rec["title"], rec["abstract"]
            )
            if not is_valid:
                stats.rejected += 1
                logger.warning(
                    "Rejected malformed record arxiv_id='%s': %s",
                    rec["arxiv_id"] or "<unknown>",
                    reason,
                )
                continue

            if insert_paper(conn, rec):
                stats.inserted += 1
            else:
                stats.duplicates += 1
                logger.info("Skipped duplicate record arxiv_id='%s'", rec["arxiv_id"])

        start += len(records)
        _save_checkpoint(search_query, start)

        if total_available and start >= total_available:
            logger.info("Reached end of available results (%d).", total_available)
            break

    _clear_checkpoint()
    logger.info(
        "Ingestion complete: pages=%d, fetched=%d, inserted=%d, duplicates=%d, rejected=%d",
        stats.pages,
        stats.fetched,
        stats.inserted,
        stats.duplicates,
        stats.rejected,
    )
    return stats