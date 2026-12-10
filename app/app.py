import sys
from pathlib import Path
import streamlit as st

# Ensure repository root is on sys.path so `src.*` and `app.*` resolve when run via `streamlit run app/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rag_pipeline import ResearchRAGPipeline
from app.upload import render_upload_sidebar
from app.dashboard import render_analysis_tabs
from app.qa_interface import render_qa_interface


def init_session_state() -> None:
    """Initializes persistent RAG pipeline and paper registry in Streamlit session state."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = ResearchRAGPipeline(
            persist_dir="data/processed/chroma_db"
        )
    if "papers" not in st.session_state:
        st.session_state.papers = {}


def main() -> None:
    st.set_page_config(
        page_title="GenAI Research Paper Analyzer",
        page_icon="📚",
        layout="wide",
    )
    init_session_state()

    st.title("Generative AI-Based Research Paper Analysis & Knowledge Extraction")
    st.caption(
        "Automated literature review workspace powered by layout-aware PDF parsing, "
        "ChromaDB semantic indexing, and local LLM synthesis."
    )

    # Sidebar PDF upload & corpus management
    render_upload_sidebar()

    # Main workspace split between Literature Analysis Dashboard and Grounded Q&A
    workspace_analysis, workspace_qa = st.tabs(
        ["Literature Analysis Dashboard", "Grounded Q&A Assistant"]
    )

    with workspace_analysis:
        render_analysis_tabs()

    with workspace_qa:
        render_qa_interface()


if __name__ == "__main__":
    main()
