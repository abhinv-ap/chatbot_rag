from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from config import settings
from src.utils import logger, VectorstoreError


class VectorStore:
    """
    Thin wrapper around ChromaDB via LangChain.

    Each PDF gets its own collection (identified by collection_name)
    so multiple documents can live in the same ChromaDB directory
    without interfering with each other.
    """

    def __init__(self, collection_name: str) -> None:
        self.collection_name = collection_name
        self.persist_dir = str(settings.vectorstore_dir)
        self._store: Chroma | None = None

    def add_documents(
        self,
        chunks: list[Document],
        embeddings: OpenAIEmbeddings,
    ) -> None:
        """Embed chunks and persist them to ChromaDB."""
        if not chunks:
            raise VectorstoreError("No chunks to store.")
        try:
            logger.info(
                f"Storing {len(chunks)} chunks in collection '{self.collection_name}'"
            )
            self._store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name=self.collection_name,
                persist_directory=self.persist_dir,
            )
            logger.info("Vectorstore persisted to disk.")
        except Exception as e:
            raise VectorstoreError(f"Failed to store documents: {e}") from e

    def load(self, embeddings: OpenAIEmbeddings) -> Chroma:
        """Load an existing collection from disk."""
        try:
            logger.info(f"Loading vectorstore collection '{self.collection_name}'")
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=embeddings,
                persist_directory=self.persist_dir,
            )
            return self._store
        except Exception as e:
            raise VectorstoreError(f"Failed to load vectorstore: {e}") from e

    def get_store(self) -> Chroma:
        if self._store is None:
            raise VectorstoreError(
                "Vectorstore not initialised. Call add_documents() or load() first."
            )
        return self._store
