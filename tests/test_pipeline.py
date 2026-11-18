# tests/test_pipeline.py
import logging
from pathlib import Path

import numpy as np
import pytest  # type: ignore[import-not-found]
import torch

from src.clustering import run_clustering_sweep
from src.db import get_connection, get_db_stats, init_db
from src.embedder import SciBERTEmbedder, generate_embeddings, mean_pool
from src.ingest import ArxivClient, run_ingestion
from src.search import SemanticSearcher


SAMPLE_ATOM_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>3</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2601.00001v1</id>
    <published>2026-01-10T00:00:00Z</published>
    <title>Efficient Transformer Pruning via $L_1$ Regularization</title>
    <summary>We propose a structured pruning method for transformer models that reduces inference memory usage without losing accuracy across benchmarks.</summary>
    <author><name>Alice Researcher</name></author>
    <category term="cs.LG"/>
    <category term="cs.CL"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2601.00002v1</id>
    <published>2026-01-11T00:00:00Z</published>
    <title>Contrastive Representation Learning for Graph Data</title>
    <summary>Self-supervised contrastive objectives enable robust node embeddings without labeled training examples on large citation graphs.</summary>
    <author><name>Bob Scientist</name></author>
    <category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2601.00003v1</id>
    <published>2026-01-12T00:00:00Z</published>
    <title>Convex Convergence Rates in Proximal Gradient Descent</title>
    <summary>We establish tight non-asymptotic convergence bounds for accelerated proximal methods under smooth convex optimization assumptions.</summary>
    <author><name>Carol Mathematician</name></author>
    <category term="math.OC"/>
  </entry>
</feed>
"""

EMPTY_ABSTRACT_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2601.99999v1</id>
    <published>2026-01-12T00:00:00Z</published>
    <title>Paper Without Abstract</title>
    <summary>   </summary>
    <author><name>Nobody</name></author>
    <category term="cs.AI"/>
  </entry>
</feed>
"""


class FakeArxivClient(ArxivClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__(delay_seconds=0.0)
        self._responses = list(responses)
        self._idx = 0

    def fetch_page(self, search_query: str, start: int = 0, max_results: int = 100) -> str:
        if self._idx >= len(self._responses):
            return EMPTY_FEED_XML
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


EMPTY_FEED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>0</opensearch:totalResults>
</feed>
"""


class FakeTokenizer:
    def __call__(self, texts, return_tensors="pt", truncation=True, padding=True, max_length=512):
        batch_size = len(texts)
        seq_len = 6
        input_ids = torch.zeros((batch_size, seq_len), dtype=torch.long)
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
        for i, text in enumerate(texts):
            # Encode simple deterministic token signals for testability
            lower = text.lower()
            if "pruning" in lower or "memory" in lower:
                input_ids[i, 0] = 1
            elif "contrastive" in lower or "graph" in lower:
                input_ids[i, 0] = 2
            else:
                input_ids[i, 0] = 3
            attention_mask[i, 4:] = 0  # simulate padding tokens
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class FakeOutput:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class FakeEncoder:
    def __call__(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.shape
        hidden = torch.zeros((batch_size, seq_len, 8), dtype=torch.float32)
        for i in range(batch_size):
            sig = int(input_ids[i, 0].item())
            if sig == 1:
                hidden[i, :4, :3] = 1.0
            elif sig == 2:
                hidden[i, :4, 3:6] = 1.0
            else:
                hidden[i, :4, 6:] = 1.0
            # Put extreme noise on padded positions to verify attention-mask pooling ignores them
            hidden[i, 4:, :] = 999.0
        return FakeOutput(hidden)


@pytest.fixture()
def temp_env(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test.db"
    emb_dir = tmp_path / "embeddings"
    logs_dir = tmp_path / "logs"
    emb_dir.mkdir()
    logs_dir.mkdir()

    monkeypatch.setattr("src.embedder.EMBEDDINGS_DIR", emb_dir)
    monkeypatch.setattr("src.ingest.LOGS_DIR", logs_dir)

    init_db(db_file)
    with get_connection(db_file) as conn:
        yield conn


def _make_fake_embedder() -> SciBERTEmbedder:
    return SciBERTEmbedder(
        model_name="fake-scibert",
        device="cpu",
        tokenizer=FakeTokenizer(),
        encoder=FakeEncoder(),
    )


def test_t01_retrieve_valid_api_page(temp_env):
    """T01: Retrieve a valid API page -> Records parsed and stored."""
    client = FakeArxivClient([SAMPLE_ATOM_XML])
    stats = run_ingestion(
        temp_env, categories=["cs.LG", "math.OC"], max_records=3, client=client
    )
    assert stats.inserted == 3
    assert stats.duplicates == 0
    assert stats.rejected == 0


def test_t02_duplicate_identifier_ignored(temp_env):
    """T02: Submit a duplicate identifier -> No duplicate created."""
    client = FakeArxivClient([SAMPLE_ATOM_XML, SAMPLE_ATOM_XML])
    stats1 = run_ingestion(temp_env, categories=["cs.LG"], max_records=3, client=client)
    stats2 = run_ingestion(temp_env, categories=["cs.LG"], max_records=3, client=client)
    assert stats1.inserted == 3
    assert stats2.inserted == 0
    assert stats2.duplicates == 3
    assert get_db_stats(temp_env, "fake-scibert")["papers"] == 3


def test_t03_empty_abstract_rejected_and_logged(temp_env, caplog):
    """T03: Process an empty abstract -> Record rejected and logged."""
    caplog.set_level(logging.WARNING)
    client = FakeArxivClient([EMPTY_ABSTRACT_XML])
    stats = run_ingestion(temp_env, categories=["cs.AI"], max_records=1, client=client)
    assert stats.rejected == 1
    assert stats.inserted == 0
    assert "2601.99999" in caplog.text


def test_t04_generate_batch_embeddings_and_mask_pooling(temp_env):
    """T04: Generate batch of embeddings -> One vector per accepted paper."""
    client = FakeArxivClient([SAMPLE_ATOM_XML])
    run_ingestion(temp_env, categories=["cs.LG"], max_records=3, client=client)

    embedder = _make_fake_embedder()
    emb_stats = generate_embeddings(
        temp_env, batch_size=2, model_name="fake-scibert", embedder=embedder
    )
    assert emb_stats.newly_encoded == 3
    assert emb_stats.total_embeddings == 3
    assert emb_stats.dimension == 8

    # Verify mean_pool ignores masked (padded=999.0) tokens
    vectors = np.load(emb_stats.vectors_path)
    assert vectors.shape == (3, 8)
    assert np.all(vectors <= 1.0 + 1e-5)


def test_t05_t06_t07_clustering_and_search(temp_env):
    """T05: Clustering sweep; T06: Valid search; T07: Empty query rejected."""
    client = FakeArxivClient([SAMPLE_ATOM_XML])
    run_ingestion(temp_env, categories=["cs.LG"], max_records=3, client=client)

    # Add one extra paper so k=2 is < n_samples=4
    extra_xml = SAMPLE_ATOM_XML.replace("2601.00001", "2601.00004").replace("2601.00002", "2601.00005").replace("2601.00003", "2601.00006")
    client2 = FakeArxivClient([extra_xml])
    run_ingestion(temp_env, categories=["cs.LG"], max_records=3, client=client2)

    embedder = _make_fake_embedder()
    generate_embeddings(temp_env, batch_size=2, model_name="fake-scibert", embedder=embedder)

    # T05: Run clustering for several k values
    summaries = run_clustering_sweep(
        temp_env, k_values=[2, 3], random_seed=42, model_name="fake-scibert"
    )
    assert len(summaries) == 2
    assert all(-1.0 <= s.silhouette_score <= 1.0 for s in summaries)

    # T06: Search with valid query
    searcher = SemanticSearcher(temp_env, model_name="fake-scibert", embedder=embedder)
    results, ms = searcher.search("transformer pruning and memory", top_k=2)
    assert len(results) == 2
    assert ms >= 0.0
    assert results[0].similarity_score >= results[1].similarity_score
    assert results[0].cluster_id is not None

    # T07: Search with empty query
    with pytest.raises(ValueError, match="cannot be empty"):
        searcher.search("   ")


def test_t08_restart_interrupted_ingestion(temp_env):
    """T08: Restart interrupted ingestion -> Existing records not duplicated."""
    page1 = SAMPLE_ATOM_XML.replace(
        "<opensearch:totalResults>3</opensearch:totalResults>",
        "<opensearch:totalResults>6</opensearch:totalResults>",
    )
    page2 = (
        page1.replace("2601.00001", "2601.00004")
        .replace("2601.00002", "2601.00005")
        .replace("2601.00003", "2601.00006")
    )

    # Simulate partial run (only page 1 succeeded)
    run_ingestion(
        temp_env, categories=["cs.LG"], max_records=3, client=FakeArxivClient([page1])
    )
    assert get_db_stats(temp_env, "fake-scibert")["papers"] == 3

    # Restart full job from start (overlapping page 1 + new page 2)
    stats_retry = run_ingestion(
        temp_env,
        categories=["cs.LG"],
        page_size=3,
        max_records=6,
        client=FakeArxivClient([page1, page2]),
    )
    assert stats_retry.duplicates == 3
    assert stats_retry.inserted == 3
    assert get_db_stats(temp_env, "fake-scibert")["papers"] == 6