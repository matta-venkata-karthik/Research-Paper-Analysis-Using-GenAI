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

        existing_titles = {
            meta.get("source_filename") for meta in st.session_state.papers.values()
        }

        for uploaded_file in uploaded_files:
            if uploaded_file.name in existing_titles:
                st.sidebar.info(f"Already indexed: {uploaded_file.name}")
                continue

            save_path = UPLOAD_DIR / uploaded_file.name
            save_path.write_bytes(uploaded_file.getbuffer())

            with st.sidebar.status(f"Parsing & indexing {uploaded_file.name}...", expanded=True) as status:
                status.update(label=f"Embedding chunks: {uploaded_file.name}...")
                result = pipeline.ingest_paper(save_path)
                result["source_filename"] = uploaded_file.name
                st.session_state.papers[result["paper_id"]] = result
                newly_indexed += 1
                status.update(label=f"Indexed: {result['title'][:40]}...", state="complete", expanded=False)

        if newly_indexed:
            st.sidebar.success(f"Successfully indexed {newly_indexed} paper(s).")

    if st.session_state.papers:
        st.sidebar.divider()
        st.sidebar.subheader("Indexed Corpus")
        for _, meta in st.session_state.papers.items():
            st.sidebar.markdown(f"- **{meta['title'][:45]}** (`{meta['num_pages']}p`)")

        if st.sidebar.button("Clear Session Corpus"):
            st.session_state.papers = {}
            st.rerun()
