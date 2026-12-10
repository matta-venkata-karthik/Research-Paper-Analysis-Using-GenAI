import hashlib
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

        existing_filenames = {
            meta.get("source_filename") for meta in st.session_state.papers.values()
        }
        existing_hashes = {
            meta.get("content_hash")
            for meta in st.session_state.papers.values()
            if meta.get("content_hash")
        }

        for uploaded_file in uploaded_files:
            raw_bytes = uploaded_file.getbuffer().tobytes()
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

            if uploaded_file.name in existing_filenames:
                st.sidebar.info(f"Already indexed: {uploaded_file.name}")
                continue

            save_path = UPLOAD_DIR / uploaded_file.name
            save_path.write_bytes(raw_bytes)

            with st.sidebar.status(f"Analyzing {uploaded_file.name}...", expanded=False) as status:
                result = pipeline.ingest_paper(save_path)
                if result.get("content_hash") and result["content_hash"] in existing_hashes:
                    st.sidebar.warning(f"Duplicate content detected—skipped: {uploaded_file.name}")
                    status.update(label=f"Duplicate skipped: {uploaded_file.name}", state="complete")
                    continue

                result["source_filename"] = uploaded_file.name
                result["file_sha256"] = file_sha256
                st.session_state.papers[result["paper_id"]] = result
                existing_hashes.add(result.get("content_hash", ""))
                newly_indexed += 1
                status.update(label=f"Indexed: {result['title'][:40]}...", state="complete")

        if newly_indexed:
            st.sidebar.success(f"Successfully indexed {newly_indexed} paper(s).")

    if st.session_state.papers:
        st.sidebar.divider()
        st.sidebar.subheader("Indexed Corpus")
        for _, meta in st.session_state.papers.items():
            method = meta.get("methodology_type", "General")
            st.sidebar.markdown(
                f"- **{meta['title'][:45]}** (`{meta['num_pages']}p` · *{method}*)"
            )

        if st.sidebar.button("Clear Session Corpus"):
            st.session_state.papers = {}
            st.rerun()
