from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from langchain_openai import ChatOpenAI

# Use the classic chains module
from langchain_classic.chains import RetrievalQA

from .llm import build_llm
from .prompt import build_prompt
from src.utils import logger, GenerationError, format_sources


@dataclass
class QAResult:
    """Structured result returned by the QA chain."""
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    raw_chunks: list[Document] = field(default_factory=list)


class QAChain:
    """
    Wraps LangChain's legacy RetrievalQA chain with our custom prompt and LLM.

    Usage:
        chain = QAChain(retriever)
        result = chain.ask("What is the refund policy?")
        print(result.answer)
        print(result.sources)
    """

    def __init__(self, retriever: BaseRetriever) -> None:
        self._llm: ChatOpenAI = build_llm()
        self._prompt = build_prompt()
        self._chain = self._build_chain(retriever)

    def _build_chain(self, retriever: BaseRetriever) -> RetrievalQA:
        try:
            return RetrievalQA.from_chain_type(
                llm=self._llm,
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": self._prompt},
            )
        except Exception as e:
            raise GenerationError(f"Failed to build QA chain: {e}") from e

    def ask(self, question: str) -> QAResult:
        """Run the question through the chain and return a structured result."""
        if not question.strip():
            raise GenerationError("Question cannot be empty.")

        logger.info(f"QA chain processing: '{question[:80]}'")
        try:
            # RetrievalQA expects the key "query"
            raw = self._chain.invoke({"query": question})
        except Exception as e:
            raise GenerationError(f"Chain invocation failed: {e}") from e

        # RetrievalQA returns the keys "result" and "source_documents"
        answer = raw.get("result", "No answer generated.")
        source_docs = raw.get("source_documents", [])

        logger.debug(f"Answer length: {len(answer)} chars, sources: {len(source_docs)}")

        return QAResult(
            question=question,
            answer=answer,
            sources=format_sources(source_docs),
            raw_chunks=source_docs,
        )