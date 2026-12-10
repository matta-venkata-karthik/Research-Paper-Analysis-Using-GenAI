from pathlib import Path
import streamlit as st

UPLOAD_DIR = Path("data/uploaded_papers")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def render_upload_sidebar() -> None:
    """Renders the PDF upload and indexing controls in the Streamlit sidebar."""
    st.sidebar.header("1. Upload Research Papers")
    uploaded_files = st.sidebar.file_uploader(
        "Select academic PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more research papers in PDF format for parsing and indexing.",
    )

    if uploaded_files and st.sidebar.button("Process & Index Papers", type="primary"):
        pipeline = st.session_state.pipeline
        newly_indexed = 0

        for uploaded_file in uploaded_files:
            save_path = UPLOAD_DIR / uploaded_file.name
            save_path.write_bytes(uploaded_file.getbuffer())

            with st.sidebar.status(f"Analyzing {uploaded_file.name}...", expanded=False) as status:
                result = pipeline.ingest_paper(save_path)
                st.session_state.papers[result["paper_id"]] = result
                newly_indexed += 1
                status.update(label=f"Indexed: {result['title'][:40]}...", state="complete")

        st.sidebar.success(f"Successfully indexed {newly_indexed} paper(s).")

    if st.session_state.papers:
        st.sidebar.divider()
        st.sidebar.subheader("Indexed Corpus")
        for pid, meta in st.session_state.papers.items():
            st.sidebar.markdown(f"- **{meta['title'][:45]}** (`{meta['num_pages']}p`)")

        if st.sidebar.button("Clear Session Corpus"):
            st.session_state.papers = {}
            st.rerun()
