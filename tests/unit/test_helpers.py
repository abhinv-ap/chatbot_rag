import pytest
from src.utils.helpers import sanitise_collection_name, format_sources
from langchain_core.documents import Document


class TestSanitiseCollectionName:

    def test_removes_special_chars(self):
        result = sanitise_collection_name("My Document! (2024).pdf")
        assert all(c.isalnum() or c == "-" for c in result)

    def test_result_is_lowercase(self):
        result = sanitise_collection_name("MyDoc")
        assert result == result.lower()

    def test_max_length_63(self):
        long_name = "a" * 100
        result = sanitise_collection_name(long_name)
        assert len(result) <= 63

    def test_minimum_length_3(self):
        result = sanitise_collection_name("ab")
        assert len(result) >= 3


class TestFormatSources:

    def test_formats_correctly(self):
        doc = Document(
            page_content="The refund policy allows 30 days.",
            metadata={"page": 4, "source": "/uploads/policy.pdf"},
        )
        sources = format_sources([doc])
        assert sources[0]["page"] == 5           # 0-indexed → 1-indexed
        assert sources[0]["source"] == "policy.pdf"
        assert "refund" in sources[0]["snippet"]

    def test_empty_input(self):
        assert format_sources([]) == []
