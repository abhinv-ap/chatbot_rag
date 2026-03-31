from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# System prompt — sets the model's behaviour and constraints
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a helpful assistant that answers questions \
about documents. You have access to relevant excerpts from the document.

Rules:
- Answer only from the provided context. Do not use outside knowledge.
- If the context does not contain the answer, say: \
"I couldn't find that in the document."
- Keep answers clear and concise.
- When quoting the document, use quotation marks.
- Always mention which page the information came from when possible."""

# ---------------------------------------------------------------------------
# Human turn — injects retrieved context + the user's question
# ---------------------------------------------------------------------------
HUMAN_PROMPT = """Context from the document:
{context}

Question: {question}

Answer:"""


def build_prompt() -> ChatPromptTemplate:
    """Return the chat prompt template used by the QA chain."""
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])
