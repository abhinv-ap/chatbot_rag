from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):
    # API keys (Made optional so the app starts without OpenAI)
    openai_api_key: str = Field("", env="OPENAI_API_KEY")
    cohere_api_key: str = Field("", env="COHERE_API_KEY")

    # Models
    # Changed to a local HuggingFace model for embeddings
    embedding_model: str = Field("all-MiniLM-L6-v2", env="EMBEDDING_MODEL")
    # Changed to a local Ollama model for the LLM
    llm_model: str = Field("llama3", env="LLM_MODEL")
    llm_temperature: float = Field(0.0, env="LLM_TEMPERATURE")

    # Chunking
    chunk_size: int = Field(500, env="CHUNK_SIZE")
    chunk_overlap: int = Field(50, env="CHUNK_OVERLAP")

    # Retrieval
    retriever_k: int = Field(5, env="RETRIEVER_K")
    use_reranker: bool = Field(False, env="USE_RERANKER")

    # Paths
    # CRITICAL: If you change embedding models, change this directory 
    # or delete the old one to avoid dimension mismatch errors!
    vectorstore_dir: Path = Field(Path("data/vectorstore_local"), env="VECTORSTORE_DIR")
    upload_dir: Path = Field(Path("data/uploads"), env="UPLOAD_DIR")

    # App
    app_title: str = Field("PDF Chatbot (Local Mode)", env="APP_TITLE")
    log_level: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# single instance used across the entire app
settings = Settings()