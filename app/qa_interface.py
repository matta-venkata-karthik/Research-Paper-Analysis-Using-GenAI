import streamlit as st


def render_qa_interface() -> None:
    """Renders the citation-grounded Q&A chat interface for uploaded research papers."""
    st.subheader("Ask Questions Across Your Research Papers")
    papers = st.session_state.papers

    if not papers:
        st.info("Upload and process at least one PDF in the sidebar to start asking questions.")
        return

    if "qa_messages" not in st.session_state:
        st.session_state.qa_messages = []

    col_filter, col_mode, col_clear = st.columns([3, 1.5, 1])
    with col_filter:
        selected_scope = st.multiselect(
            "Filter retrieval scope (leave empty to search all uploaded papers)",
            options=list(papers.keys()),
            format_func=lambda pid: papers[pid]["title"][:65],
        )
    with col_mode:
        st.write("")
        use_local_llm = st.checkbox(
            "Use Local LLM",
            value=False,
            help="Off by default for fast, OOM-safe answers on constrained CPU. Enable only if you want Qwen2.5-0.5B generation.",
        )
    with col_clear:
        st.write("")
        if st.button("Clear Chat", width="stretch"):
            st.session_state.qa_messages = []
            st.rerun()

    # Render prior conversation turns
    for msg in st.session_state.qa_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Source Excerpts"):
                    for src in msg["sources"]:
                        st.markdown(f"- {src}")

    # Accept new user question
    prompt = st.chat_input("Ask about methodologies, datasets, metrics, or findings...")
    if prompt:
        st.session_state.qa_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            spinner_label = (
                "Synthesizing answer with local LLM..."
                if use_local_llm
                else "Retrieving grounded excerpts..."
            )
            with st.spinner(spinner_label):
                result = st.session_state.pipeline.answer_question(
                    question=prompt,
                    paper_ids=selected_scope if selected_scope else None,
                    use_local_llm=use_local_llm,
                )
                answer_text = result["answer"]
                sources = result.get("sources", [])

                st.markdown(answer_text)
                if sources:
                    with st.expander("Retrieved Source Excerpts"):
                        for src in sources:
                            st.markdown(f"- {src}")

        st.session_state.qa_messages.append(
            {
                "role": "assistant",
                "content": answer_text,
                "sources": sources,
            }
        )
