from pathlib import Path
from langchain_core.documents import Document

from .loader import PDFLoader
from .chunker import DocumentChunker
from .embedder import Embedder
from src.retrieval.vectorstore import VectorStore
from src.utils import logger, hash_file, sanitise_collection_name, ensure_dir
from config import settings


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow:
        PDF file → pages → chunks → embeddings → vectorstore

    Usage:
        pipeline = IngestionPipeline()
        collection_name = pipeline.ingest("path/to/doc.pdf")
    """

    def __init__(self) -> None:
        self.loader = PDFLoader()
        self.chunker = DocumentChunker()
        self.embedder = Embedder()
        ensure_dir(settings.upload_dir)
        ensure_dir(settings.vectorstore_dir)

    def ingest(self, file_path: str | Path) -> str:
        """
        Full pipeline: load → chunk → embed → store.

        Returns the collection name so the retrieval layer can
        load the correct vectorstore later.
        """
        path = Path(file_path)
        file_hash = hash_file(path)
        collection_name = sanitise_collection_name(f"{path.stem}-{file_hash[:8]}")

        logger.info(f"Starting ingestion: {path.name} → collection '{collection_name}'")

        # 1. Load
        pages: list[Document] = self.loader.load(path)

        # 2. Chunk
        chunks: list[Document] = self.chunker.chunk(pages)

        # 3. Embed + store
        vectorstore = VectorStore(collection_name=collection_name)
        vectorstore.add_documents(chunks, self.embedder.embeddings)

        logger.info(
            f"Ingestion complete: {len(chunks)} chunks stored "
            f"in collection '{collection_name}'"
        )
        return collection_name
