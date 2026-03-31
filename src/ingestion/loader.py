from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from src.utils import logger, DocumentLoadError


class PDFLoader:
    """
    Loads a PDF from disk and returns a list of LangChain Documents —
    one per page — with page number and source path in metadata.
    """

    def load(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)

        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        if path.suffix.lower() != ".pdf":
            raise DocumentLoadError(f"Expected a .pdf file, got: {path.suffix}")

        logger.info(f"Loading PDF: {path.name}")
        try:
            loader = PyPDFLoader(str(path))
            pages = loader.load()
        except Exception as e:
            raise DocumentLoadError(f"Failed to load {path.name}: {e}") from e

        if not pages:
            raise DocumentLoadError(
                f"{path.name} loaded 0 pages — it may be a scanned PDF with no text layer."
            )

        logger.info(f"Loaded {len(pages)} pages from {path.name}")
        return pages
