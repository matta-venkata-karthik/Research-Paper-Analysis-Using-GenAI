import sys
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for path in (str(ROOT_DIR), str(APP_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from src.rag_pipeline import ResearchRAGPipeline
from upload import render_upload_sidebar
from dashboard import render_analysis_tabs
from qa_interface import render_qa_interface


@st.cache_resource
def get_cached_pipeline() -> ResearchRAGPipeline:
    return ResearchRAGPipeline(persist_dir=\"data/processed/chroma_db\")


def init_session_state() -> None:
    \"\"\"Initializes persistent RAG pipeline and paper registry in Streamlit session state.\"\"\"
    if \"pipeline\" not in st.session_state:
        st.session_state.pipeline = get_cached_pipeline()
    if \"papers\" not in st.session_state:
        st.session_state.papers = {}


def main() -> None:
    st.set_page_config(
        page_title=\"GenAI Research Paper Analyzer\",
        page_icon=\"📚\",
        layout=\"wide\",
    )
    init_session_state()

    st.title(\"Generative AI-Based Research Paper Analysis & Knowledge Extraction\")
    st.caption(
        \"Automated literature review workspace powered by layout-aware PDF parsing, \"
        \"ChromaDB semantic indexing, and local LLM synthesis.\"
    )

    render_upload_sidebar()

    workspace_analysis, workspace_qa = st.tabs(
        [\"Literature Analysis Dashboard\", \"Grounded Q&A Assistant\"]
    )

    with workspace_analysis:
        render_analysis_tabs()

    with workspace_qa:
        render_qa_interface()


if __name__ == \"__main__\":
    main()
'''.replace('\n   ', '\n'), encoding='utf-8')"
