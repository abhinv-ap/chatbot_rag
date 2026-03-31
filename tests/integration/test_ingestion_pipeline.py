"""
Integration test for the full ingestion pipeline.
Requires a real PDF and a real OpenAI API key — skipped in CI without them.
"""
import os
import pytest
from pathlib import Path

SKIP_REASON = "OPENAI_API_KEY not set — skipping integration tests"


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason=SKIP_REASON)
class TestIngestionPipeline:

    def test_ingest_returns_collection_name(self, tmp_path):
        """Ingest a tiny real PDF and confirm a collection name is returned."""
        from src.ingestion import IngestionPipeline

        # Use any small PDF you have locally
        sample = Path("tests/fixtures/sample.pdf")
        if not sample.exists():
            pytest.skip("tests/fixtures/sample.pdf not found")

        pipeline = IngestionPipeline()
        collection_name = pipeline.ingest(sample)

        assert isinstance(collection_name, str)
        assert len(collection_name) >= 3

    def test_ingest_then_ask(self, tmp_path):
        """Full pipeline: ingest a PDF, then ask a question."""
        from src.ingestion import IngestionPipeline
        from src.ingestion.embedder import Embedder
        from src.retrieval import VectorStore, RetrieverFactory
        from src.generation import QAChain

        sample = Path("tests/fixtures/sample.pdf")
        if not sample.exists():
            pytest.skip("tests/fixtures/sample.pdf not found")

        pipeline = IngestionPipeline()
        collection_name = pipeline.ingest(sample)

        embedder = Embedder()
        vs = VectorStore(collection_name=collection_name)
        store = vs.load(embedder.embeddings)
        retriever = RetrieverFactory(store).build()
        chain = QAChain(retriever)

        result = chain.ask("What is this document about?")

        assert result.answer
        assert len(result.answer) > 10
        assert isinstance(result.sources, list)
