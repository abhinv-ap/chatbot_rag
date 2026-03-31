"""
CLI script to ask a question against an already-ingested PDF.

Usage:
    python scripts/ask.py <collection_name> "<your question>"

Example:
    python scripts/ask.py my-doc-abc12345 "What is the refund policy?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.ingestion.embedder import Embedder
from src.retrieval import VectorStore, RetrieverFactory
from src.generation import QAChain
from src.utils import logger


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python scripts/ask.py <collection_name> <question>")
        sys.exit(1)

    collection_name = sys.argv[1]
    question = sys.argv[2]

    logger.info(f"Loading collection: {collection_name}")

    embedder = Embedder()
    vs = VectorStore(collection_name=collection_name)
    store = vs.load(embedder.embeddings)
    retriever = RetrieverFactory(store).build()
    chain = QAChain(retriever)

    print(f"\nQuestion: {question}\n")
    result = chain.ask(question)

    print(f"Answer:\n{result.answer}\n")
    print("Sources:")
    for src in result.sources:
        print(f"  Page {src['page']}: {src['snippet'][:120]}…")


if __name__ == "__main__":
    main()
