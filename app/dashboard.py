import streamlit as st
from src.paper_comparator import compare_papers
from src.gap_analyzer import identify_research_gaps


def render_analysis_tabs() -> None:
    """Renders Summaries, Multi-Paper Comparison, Research Gaps, and Citations tabs."""
    papers = st.session_state.papers

    tab_summary, tab_compare, tab_gaps, tab_citations = st.tabs(
        ["Summaries", "Compare Papers", "Research Gaps", "Citations"]
    )

    # 1. Abstract & Methodology Summaries
    with tab_summary:
        if not papers:
            st.info("Upload and process at least one PDF in the sidebar to view summaries.")
        else:
            for pid, data in papers.items():
                with st.expander(f"{data['title']} ({data['num_pages']} pages)", expanded=True):
                    summary = data.get("summary", {})
                    if isinstance(summary, dict):
                        st.markdown(summary.get("structured_summary", ""))
                    else:
                        st.markdown(str(summary))

    # 2. Multi-Paper Comparison Matrix
    with tab_compare:
        if len(papers) < 2:
            st.warning("Upload at least 2 papers to generate a cross-paper comparison.")
        else:
            selected_ids = st.multiselect(
                "Select papers to compare",
                options=list(papers.keys()),
                default=list(papers.keys()),
                format_func=lambda pid: papers[pid]["title"][:60],
            )
            if st.button("Generate Comparison Matrix", type="primary"):
                if len(selected_ids) < 2:
                    st.error("Please select at least 2 papers.")
                else:
                    with st.spinner("Comparing methodologies, datasets, and limitations..."):
                        subset = {pid: papers[pid]["summary"] for pid in selected_ids}
                        comparison_md = compare_papers(subset)
                        st.session_state.last_comparison = comparison_md

            if "last_comparison" in st.session_state:
                st.markdown(st.session_state.last_comparison)

    # 3. Research Gap Identification
    with tab_gaps:
        if not papers:
            st.info("Upload papers to analyze research gaps and future directions.")
        else:
            gap_scope = st.multiselect(
                "Papers to analyze for research gaps",
                options=list(papers.keys()),
                default=list(papers.keys()),
                format_func=lambda pid: papers[pid]["title"][:60],
            )
            if st.button("Identify Research Gaps & Future Directions", type="primary"):
                if not gap_scope:
                    st.error("Select at least one paper.")
                else:
                    with st.spinner("Synthesizing limitations across selected papers..."):
                        report = identify_research_gaps(
                            st.session_state.pipeline.vector_store, gap_scope
                        )
                        st.session_state.last_gap_report = report

            if "last_gap_report" in st.session_state:
                report = st.session_state.last_gap_report
                st.subheader("Suggested Future Directions")
                for direction in report.suggested_future_directions:
                    st.markdown(f"- {direction}")
                with st.expander("Full Synthesis Details", expanded=False):
                    st.markdown(report.analysis_markdown)

    # 4. Citation & Reference Extraction
    with tab_citations:
        if not papers:
            st.info("Upload papers to inspect extracted references.")
        else:
            selected_pid = st.selectbox(
                "Select paper",
                options=list(papers.keys()),
                format_func=lambda pid: papers[pid]["title"][:70],
            )
            refs = papers[selected_pid].get("references", [])
            st.write(f"Extracted **{len(refs)}** reference entries:")
            if refs:
                st.dataframe(refs, use_container_width=True)
            else:
                st.info("No structured reference section was detected in this PDF.")
