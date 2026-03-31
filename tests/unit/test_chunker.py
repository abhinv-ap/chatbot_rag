import pytest
from langchain_core.documents import Document
from src.ingestion.chunker import DocumentChunker


def make_doc(text: str, page: int = 0) -> Document:
    return Document(page_content=text, metadata={"page": page, "source": "test.pdf"})


class TestDocumentChunker:

    def test_chunks_single_document(self):
        chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)
        doc = make_doc("word " * 100)   # 500 chars
        chunks = chunker.chunk([doc])
        assert len(chunks) > 1

    def test_empty_input_returns_empty(self):
        chunker = DocumentChunker()
        result = chunker.chunk([])
        assert result == []

    def test_chunks_inherit_metadata(self):
        chunker = DocumentChunker(chunk_size=50, chunk_overlap=5)
        doc = make_doc("word " * 50, page=3)
        chunks = chunker.chunk([doc])
        for chunk in chunks:
            assert chunk.metadata["page"] == 3
            assert chunk.metadata["source"] == "test.pdf"

    def test_short_doc_returns_single_chunk(self):
        chunker = DocumentChunker(chunk_size=500, chunk_overlap=50)
        doc = make_doc("This is a short document.")
        chunks = chunker.chunk([doc])
        assert len(chunks) == 1
        assert "short document" in chunks[0].page_content
