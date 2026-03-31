import sys
import tempfile
from pathlib import Path

# Make sure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from config import settings
from src.ingestion import IngestionPipeline
from src.ingestion.embedder import Embedder
from src.retrieval import VectorStore, RetrieverFactory
from src.generation import QAChain
from src.utils import logger, PDFChatbotError, ensure_dir

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=settings.app_title,
    page_icon="🤖",
    layout="wide",
)

ensure_dir(settings.upload_dir)
ensure_dir(settings.vectorstore_dir)

# ── Session state helpers ────────────────────────────────────────────────────
def _init_session() -> None:
    defaults = {
        "collection_name": None,
        "chat_history": [],
        "qa_chain": None,
        "pdf_name": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_session()

# ── Sidebar — PDF upload & ingestion ────────────────────────────────────────
with st.sidebar:
    st.title("🤖 Local PDF Chat")
    st.status("Running on Local Models", state="complete") # Visual feedback that we are offline
    st.caption("Using Ollama (LLM) + HuggingFace (Embeddings)")
    st.divider()

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Local processing might take a moment depending on your CPU/GPU.",
    )

    if uploaded_file:
        if uploaded_file.name != st.session_state.pdf_name:
            st.session_state.chat_history = []
            st.session_state.qa_chain = None
            st.session_state.collection_name = None
            st.session_state.pdf_name = uploaded_file.name

            with st.spinner("Indexing PDF locally... (No API keys used)"):
                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf",
                        dir=str(settings.upload_dir)
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = Path(tmp.name)

                    pipeline = IngestionPipeline()
                    collection_name = pipeline.ingest(tmp_path)
                    st.session_state.collection_name = collection_name

                    # Build Chain
                    embedder = Embedder()
                    vs = VectorStore(collection_name=collection_name)
                    store = vs.load(embedder.embeddings)
                    retriever = RetrieverFactory(store).build()
                    st.session_state.qa_chain = QAChain(retriever)

                    st.success(f"✅ **{uploaded_file.name}** indexed!")

                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    logger.exception(e)

    st.divider()
    # Show active config so you know Reranker/Models are correct
    st.expander("🛠️ Debug Info", expanded=False).json({
        "LLM": settings.llm_model,
        "Embeddings": settings.embedding_model,
        "Vector DB Path": str(settings.vectorstore_dir),
        "Reranking Active": settings.use_reranker
    })

# ── Main area — chat interface ───────────────────────────────────────────────
st.header(settings.app_title)

if not st.session_state.qa_chain:
    st.info("👈 Upload a PDF to start a private, local conversation.")
else:
    # Display History
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📎 Sources"):
                    for src in msg["sources"]:
                        st.caption(f"**Page {src['page']}**: {src['snippet']}")

    # Chat input
    if question := st.chat_input("Ask about the document..."):
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Generating answer..."):
                try:
                    result = st.session_state.qa_chain.ask(question)
                    st.markdown(result.answer)

                    if result.sources:
                        with st.expander("📎 Sources"):
                            for src in result.sources:
                                st.caption(f"**Page {src['page']}**: {src['snippet']}")

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result.answer,
                        "sources": result.sources,
                    })
                except Exception as e:
                    st.error(f"Brain freeze! {e}")