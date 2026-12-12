import gc
from sklearn.feature_extraction.text import TfidfVectorizer
import networkx as nx
import streamlit as st
from src.paper_comparator import compare_papers
from src.gap_analyzer import identify_research_gaps
from src.summarizer import summarize_paper
from src.paper_intelligence import (
    recommend_related_papers,
    detect_claims_and_contradictions,
    build_knowledge_graph,
)


def _top_corpus_terms(papers: dict, top_n: int = 12) -> list[tuple[str, float]]:
    texts = [
        meta.get("full_text") or meta.get("summary", {}).get("structured_summary", "")
        for meta in papers.values()
    ]
    texts = [t for t in texts if t.strip()]
    if not texts:
        return []
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=50)
    matrix = vectorizer.fit_transform(texts)
    weights = matrix.max(axis=0).toarray().ravel()
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, weights), key=lambda pair: pair[1], reverse=True)
    return [(term, round(float(score), 3)) for term, score in ranked[:top_n]]


def _build_markdown_report(papers: dict) -> str:
    titles = [meta.get("title", "Untitled") for meta in papers.values()]
    lines: list[str] = [
        "# Automated Literature Review & Research Analysis Report\n",
        "## Corpus Overview",
        f"- **Papers Analyzed ({len(papers)}):** {', '.join(titles)}",
        f"- **Total Pages:** {sum(meta.get('num_pages', 0) for meta in papers.values())}\n",
    ]
    for _, meta in papers.items():
        lines.append(f"## {meta['title']} ({meta['num_pages']} pages)")
        lines.append(f"- **Methodology:** {meta.get('methodology_type', 'General / Exploratory')}")
        figs = meta.get("figures", {}).get("total_images", 0)
        lines.append(
            f"- **Extracted Elements:** {len(meta.get('tables', []))} table(s), "
            f"{len(meta.get('equations', []))} equation(s), {figs} figure/image item(s)\n"
        )
        summary = meta.get("summary", {})
        body = summary.get("structured_summary", "") if isinstance(summary, dict) else str(summary)
        lines.append(body + "\n")

        refs = meta.get("references", [])
        if refs:
            lines.append("### Extracted References / Citations")
            for r in refs[:25]:
                yr = r.get("year", r.get("Year", "N/A"))
                cit = r.get("citation", r.get("Citation", ""))
                lines.append(f"- ({yr}) {cit}")
            lines.append("")

    if "last_comparison" in st.session_state:
        lines.append("## Multi-Paper Comparison Matrix\n")
        lines.append(st.session_state.last_comparison + "\n")

    if "last_gap_report" in st.session_state:
        lines.append("## Research Gaps & Future Directions\n")
        for d in st.session_state.last_gap_report.suggested_future_directions:
            lines.append(f"- {d}")
        lines.append("")

    return "\n".join(lines)


def render_analysis_tabs() -> None:
    """Renders Summaries, Comparison, Research Gaps, Citations & Network, Trends, and Claims & Graph tabs."""
    papers = st.session_state.papers

    tab_summary, tab_compare, tab_gaps, tab_citations, tab_extras, tab_intel = st.tabs(
        [
            "Summaries",
            "Compare Papers",
            "Research Gaps",
            "Citations & Network",
            "Trends & Extracted Items",
            "Claims & Knowledge Graph",
        ]
    )

    # 1. Summaries + Methodology + Smart Recommendations + Downloadable Review
    with tab_summary:
        if not papers:
            st.info("Upload and process at least one PDF in the sidebar to view summaries.")
        else:
            report_md = _build_markdown_report(papers)
            st.download_button(
                label="Download Literature Review Report (.md)",
                data=report_md,
                file_name="literature_review_report.md",
                mime="text/markdown",
            )

            if len(papers) >= 2:
                rec_source = st.selectbox(
                    "Smart paper recommendations based on",
                    options=list(papers.keys()),
                    key="rec_paper_select",
                    format_func=lambda pid: papers[pid]["title"][:65],
                )
                recs = recommend_related_papers(papers, rec_source, top_k=3)
                if recs:
                    with st.expander("Related Papers in Corpus (Similarity Ranking)", expanded=False):
                        for item in recs:
                            st.markdown(
                                f"- **{item['title']}** (*{item['methodology']}*) — "
                                f"Similarity: `{item['similarity_score']}`"
                            )

            for pid, data in papers.items():
                method = data.get("methodology_type", "General / Exploratory")
                with st.expander(
                    f"{data['title']} ({data['num_pages']} pages) — {method}",
                    expanded=True,
                ):
                    summary = data.get("summary", {})
                    if isinstance(summary, dict):
                        st.markdown(summary.get("structured_summary", ""))
                    else:
                        st.markdown(str(summary))

                    if st.button("Generate Summary", key=f"gen_sum_{pid}"):
                        with st.spinner("Generating structured summary..."):
                            gc.collect()
                            data["summary"] = summarize_paper(data, use_local_llm=False)
                            gc.collect()
                        st.rerun()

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
                    with st.spinner("Comparing methodologies, datasets, metrics, and limitations..."):
                        gc.collect()
                        subset = {
                            pid: {**papers[pid], **papers[pid].get("summary", {})}
                            if isinstance(papers[pid].get("summary"), dict)
                            else {**papers[pid], "structured_summary": str(papers[pid].get("summary", ""))}
                            for pid in selected_ids
                        }
                        comparison_md = compare_papers(subset, use_local_llm=False)
                        st.session_state.last_comparison = comparison_md
                        gc.collect()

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
                        gc.collect()
                        report = identify_research_gaps(
                            st.session_state.pipeline.vector_store, gap_scope
                        )
                        st.session_state.last_gap_report = report
                        gc.collect()

            if "last_gap_report" in st.session_state:
                report = st.session_state.last_gap_report
                st.subheader("Suggested Future Directions")
                for direction in report.suggested_future_directions:
                    st.markdown(f"- {direction}")
                with st.expander("Full Synthesis Details", expanded=False):
                    st.markdown(report.analysis_markdown)

    # 4. Citation Extraction + Citation Network
    with tab_citations:
        if not papers:
            st.info("Upload papers to inspect extracted references and citation network.")
        else:
            selected_pid = st.selectbox(
                "Select paper",
                options=list(papers.keys()),
                format_func=lambda pid: papers[pid]["title"][:70],
            )
            refs = papers[selected_pid].get("references", [])
            st.write(f"Extracted **{len(refs)}** reference/citation entries:")
            if refs:
                normalized_refs = [
                    {
                        "Index": r.get("ref_index", str(i + 1)),
                        "Year": r.get("year", r.get("Year", "N/A")),
                        "Citation": r.get("citation", r.get("Citation", "")),
                    }
                    for i, r in enumerate(refs)
                ]
                st.dataframe(normalized_refs, width="stretch")

                graph = nx.DiGraph()
                paper_label = papers[selected_pid]["title"][:35]
                graph.add_node(paper_label)
                edge_rows = []
                for r in normalized_refs[:30]:
                    cite_label = f"{r['Citation'][:38]} ({r['Year']})"
                    graph.add_node(cite_label)
                    graph.add_edge(paper_label, cite_label)
                    edge_rows.append(
                        {
                            "Source Paper": paper_label,
                            "Cited Entry": cite_label,
                            "Year": r["Year"],
                        }
                    )

                st.subheader("Citation Network Summary")
                col1, col2 = st.columns(2)
                col1.metric("Network Nodes", graph.number_of_nodes())
                col2.metric("Citation Edges", graph.number_of_edges())
                st.dataframe(edge_rows, width="stretch")
            else:
                st.info("No structured reference section or inline citations were detected in this PDF.")

    # 5. Trends & Extracted Tables / Equations / Figures
    with tab_extras:
        if not papers:
            st.info("Upload papers to view topic trends and extracted tables, equations, and figures.")
        else:
            st.subheader("Corpus Topic & Term Trends (TF-IDF)")
            top_terms = _top_corpus_terms(papers)
            if top_terms:
                st.dataframe(
                    [{"Term / Topic": term, "TF-IDF Score": score} for term, score in top_terms],
                    width="stretch",
                )

            selected_pid = st.selectbox(
                "Inspect extracted items for paper",
                options=list(papers.keys()),
                key="extras_paper_select",
                format_func=lambda pid: papers[pid]["title"][:70],
            )
            item_meta = papers[selected_pid]
            c1, c2, c3 = st.columns(3)
            c1.metric("Tables Detected", len(item_meta.get("tables", [])))
            c2.metric("Equations Detected", len(item_meta.get("equations", [])))
            c3.metric("Figures / Images", item_meta.get("figures", {}).get("total_images", 0))

            if item_meta.get("tables"):
                with st.expander("Extracted Tables", expanded=False):
                    for tbl in item_meta["tables"]:
                        st.markdown(
                            f"**Page {tbl['page']} — Table {tbl['table_index']}** "
                            f"({tbl['rows_count']} rows × {tbl['cols_count']} cols)"
                        )
                        st.code(tbl["preview"], language="text")

            if item_meta.get("equations"):
                with st.expander("Detected Equations & Formulas", expanded=False):
                    for eq in item_meta["equations"][:25]:
                        st.markdown(f"- **p. {eq['page']}** (*{eq['section']}*): `{eq['expression']}`")

    # 6. Claim Verification / Contradiction Check & Research Knowledge Graph
    with tab_intel:
        if not papers:
            st.info("Upload papers to inspect claims, contrasts, and the knowledge graph.")
        else:
            st.subheader("Claim Verification & Metric / Direction Contrasts")
            topic_filter = st.text_input(
                "Optional topic filter (e.g., SROI, DALY, vaccine, cost)",
                value="",
            )
            contrasts = detect_claims_and_contradictions(papers, query_topic=topic_filter)
            if contrasts:
                st.dataframe(contrasts, width="stretch")
            else:
                st.info("No cross-paper metric/direction contrasts matched the current filter.")

            st.subheader("Research Knowledge Graph")
            kg, dot_graph = build_knowledge_graph(papers)
            k1, k2 = st.columns(2)
            k1.metric("Knowledge Graph Nodes", kg.number_of_nodes())
            k2.metric("Knowledge Graph Edges", kg.number_of_edges())
            st.graphviz_chart(dot_graph)
