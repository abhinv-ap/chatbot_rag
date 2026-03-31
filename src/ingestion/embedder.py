from langchain_huggingface import HuggingFaceEmbeddings
from config import settings
from src.utils import logger, EmbeddingError


class Embedder:
    """
    Wraps the HuggingFace embeddings model.
    Returns a LangChain-compatible embeddings object that ChromaDB
    (and any other vectorstore) can call directly.
    """

    def __init__(self, model: str | None = None) -> None:
        # Defaulting to a high-performing, lightweight local model
        self.model = model or "all-MiniLM-L6-v2"
        logger.info(f"Initialising local HuggingFace embedder: {self.model}")
        
        try:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self.model,
                model_kwargs={'device': 'cpu'}  # Change to 'cuda' if you have an Nvidia GPU!
            )
        except Exception as e:
            raise EmbeddingError(f"Failed to initialise embeddings: {e}") from e

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Return the raw LangChain embeddings object for use in vectorstore."""
        return self._embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single string — used for one-off query embedding."""
        try:
            return self._embeddings.embed_query(text)
        except Exception as e:
            raise EmbeddingError(f"Query embedding failed: {e}") from e