from langchain_ollama import ChatOllama
from config import settings
from src.utils import logger, GenerationError

def build_llm() -> ChatOllama:
    """
    Create and return a ChatOllama instance.
    By using a local model, you avoid OpenAI quota limits (429 errors).
    """
    # We'll default to 'llama3', but you can use settings.llm_model 
    # if you've updated your config to a model you've pulled in Ollama.
    model_name = settings.llm_model if "gpt" not in settings.llm_model else "llama3"
    
    logger.info(
        f"Initialising local LLM (Ollama): model={model_name}, "
        f"temperature={settings.llm_temperature}"
    )
    
    try:
        return ChatOllama(
            model=model_name,
            temperature=settings.llm_temperature,
            # Ollama runs locally, so no API key is required!
        )
    except Exception as e:
        raise GenerationError(f"Failed to initialise local LLM: {e}") from e