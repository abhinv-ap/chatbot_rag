from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# --- FIX HERE: LangChain 1.0 Compatibility ---
try:
    from langchain_classic.retrievers import ContextualCompressionRetriever
except ImportError:
    # Fallback for some transition builds or community setups
    from langchain_community.retrievers import ContextualCompressionRetriever

from langchain_cohere import CohereRerank

from config import settings
from src.utils import logger, RetrievalError


class RetrieverFactory:
    """
    Builds the appropriate retriever depending on settings.

    - base:      plain similarity search (fast, good enough for most cases)
    - reranker:   base retriever + Cohere reranker (more accurate, needs API key)

    Usage:
        factory = RetrieverFactory(vectorstore)
        retriever = factory.build()
    """

    def __init__(self, vectorstore: Chroma) -> None:
        self._store = vectorstore

    def build(self) -> BaseRetriever:
        base = self._build_base_retriever()

        if settings.use_reranker and settings.cohere_api_key:
            logger.info("Building retriever with Cohere reranker")
            return self._wrap_with_reranker(base)

        logger.info(f"Building base retriever (k={settings.retriever_k})")
        return base

    def _build_base_retriever(self) -> BaseRetriever:
        try:
            return self._store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": settings.retriever_k},
            )
        except Exception as e:
            raise RetrievalError(f"Failed to build base retriever: {e}") from e

    def _wrap_with_reranker(self, base: BaseRetriever) -> BaseRetriever:
        try:
            # DocumentCompressor abstraction
            compressor = CohereRerank(
                cohere_api_key=settings.cohere_api_key,
                top_n=3,
                model="rerank-english-v3.0",
            )
            return ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=base,
            )
        except Exception as e:
            logger.warning(f"Reranker setup failed, falling back to base: {e}")
            return base


def retrieve_chunks(retriever: BaseRetriever, query: str) -> list[Document]:
    """Retrieve relevant chunks for a query. Returns list of Documents."""
    try:
        # Standard Runnable invoke for LangChain 1.0
        chunks = retriever.invoke(query)
        logger.debug(f"Retrieved {len(chunks)} chunks for query: '{query[:60]}...'")
        return chunks
    except Exception as e:
        raise RetrievalError(f"Retrieval failed: {e}") from e