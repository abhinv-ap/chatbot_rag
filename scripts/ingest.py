"""
CLI script to ingest a PDF into the vectorstore.

Usage:
    python scripts/ingest.py path/to/document.pdf

Useful for pre-indexing large documents before launching the UI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.ingestion import IngestionPipeline
from src.utils import logger


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/ingest.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])

    if not pdf_path.exists():
        print(f"Error: file not found: {pdf_path}")
        sys.exit(1)

    logger.info(f"Ingesting: {pdf_path}")
    pipeline = IngestionPipeline()
    collection_name = pipeline.ingest(pdf_path)

    print(f"\n✅ Ingestion complete!")
    print(f"   Collection name: {collection_name}")
    print(f"   Use this name to load the vectorstore in code:\n")
    print(f"   from src.retrieval import VectorStore")
    print(f"   vs = VectorStore('{collection_name}')")


if __name__ == "__main__":
    main()
