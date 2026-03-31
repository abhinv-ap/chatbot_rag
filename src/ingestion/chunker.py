from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import settings
from src.utils import logger


class DocumentChunker:
    """
    Splits LangChain Documents into smaller overlapping chunks.

    RecursiveCharacterTextSplitter tries to split on paragraphs first,
    then sentences, then words — so chunks stay semantically coherent.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, documents: list[Document]) -> list[Document]:
        """
        Takes a list of page-level Documents and returns a larger list
        of chunk-level Documents, each inheriting the parent's metadata.
        """
        if not documents:
            logger.warning("chunker received an empty document list")
            return []

        chunks = self._splitter.split_documents(documents)

        logger.info(
            f"Chunked {len(documents)} pages → {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunks
