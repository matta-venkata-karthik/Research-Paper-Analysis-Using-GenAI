import gc
import hashlib
from pathlib import Path
import streamlit as st

UPLOAD_DIR = Path("data/uploaded_papers")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def render_upload_sidebar() -> None:
    """Renders multi-PDF upload and sequential indexing controls in the sidebar."""
    st.sidebar.header("Upload ghuResearch Papers")
    uploaded_files = st.sidebar.file_uploader(
        "Select academic PDFs (one or multiple)",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple PDFs; they will be processed one by one to stay within memory limits.",
    )

    if uploaded_files and st.sidebar.button("Process & Index Papers", type="primary"):
        pipeline = st.session_state.pipeline
        newly_indexed = 0
        total_files = len(uploaded_files)

        existing_filenames = {
            meta.get("source_filename") for meta in st.session_state.papers.values()
        }
        existing_hashes = {
            meta.get("content_hash")
            for meta in st.session_state.papers.values()
            if meta.get("content_hash")
        }

        progress_bar = st.sidebar.progress(0, text="Preparing batch...")
        status_box = st.sidebar.empty()

        for idx, uploaded_file in enumerate(uploaded_files, start=1):
            progress_bar.progress(
                (idx - 1) / max(total_files, 1),
                text=f"File {idx}/{total_files}: {uploaded_file.name}",
            )

            if uploaded_file.name in existing_filenames:
                status_box.info(f"Already indexed: {uploaded_file.name}")
                continue

            save_path = UPLOAD_DIR / uploaded_file.name
            raw_bytes = uploaded_file.getvalue()
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            save_path.write_bytes(raw_bytes)
            del raw_bytes
            gc.collect()

            status_box.info(f"Processing ({idx}/{total_files}): {uploaded_file.name}...")
            result = pipeline.ingest_paper(save_path)

            if result.get("content_hash") and result["content_hash"] in existing_hashes:
                status_box.warning(f"Duplicate skipped ({idx}/{total_files}): {uploaded_file.name}")
                gc.collect()
                continue

            result["source_filename"] = uploaded_file.name
            result["file_sha256"] = file_sha256
            st.session_state.papers[result["paper_id"]] = result
            existing_hashes.add(result.get("content_hash", ""))
            newly_indexed += 1
            gc.collect()

        progress_bar.progress(1.0, text="Batch complete")
        status_box.empty()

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

        if st.sidebar.button("Clear Session Corpus", key="clear_session_corpus_btn"):
            st.session_state.papers = {}
            if hasattr(st.session_state, "pipeline"):
                st.session_state.pipeline.ingested_paper_ids.clear()
            gc.collect()
            st.rerun()
