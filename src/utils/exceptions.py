class PDFChatbotError(Exception):
    """Base exception for all app errors."""


class DocumentLoadError(PDFChatbotError):
    """Raised when a PDF cannot be loaded or parsed."""


class VectorstoreError(PDFChatbotError):
    """Raised when vectorstore operations fail."""


class RetrievalError(PDFChatbotError):
    """Raised when chunk retrieval fails."""


class GenerationError(PDFChatbotError):
    """Raised when the LLM fails to generate a response."""


class EmbeddingError(PDFChatbotError):
    """Raised when embedding creation fails."""
