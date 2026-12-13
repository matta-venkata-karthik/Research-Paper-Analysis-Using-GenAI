# Generative AI-Based Research Paper Analysis & Knowledge Extraction

An end-to-end, seven-module Streamlit literature review and knowledge extraction workspace built for analyzing multi-page academic and policy modeling PDFs. Designed to run reliably on CPU-only environments, the system combines layout-aware PDF parsing, hybrid dense-lexical ChromaDB retrieval, normalized chunk deduplication, rule-filtered citation graph construction, deterministic extractive summarization, and memory-managed local LLM synthesis.

---

## Key Features & 7 Integrated Modules

1. **Multi-Paper Ingestion & 5-Section Summaries**
   - Layout-aware PDF parsing via PyMuPDF (`pymupdf`) with automatic section segmentation, methodology classification, and SHA-256 content deduplication.
   - Deterministic, zero-hallucination five-section summaries (*Problem Addressed*, *Methodology*, *Datasets & Metrics*, *Key Findings*, *Limitations*) alongside optional local LLM synthesis and downloadable Markdown reports (`.md`).
2. **Side-by-Side Paper Comparison**
   - Generates structured comparison matrices across selected documents covering methodologies, datasets/metrics, findings, and limitations, plus corpus-level cosine similarity recommendations.
3. **Cross-Paper Research Gap Synthesis**
   - Balanced multi-paper retrieval over limitation and future-work sections paired with bounded local causal LM generation (`Qwen/Qwen2.5-0.5B-Instruct`, `max_new_tokens=512`) and trailing artifact sanitization.
4. **Citation Extraction & Network Summary**
   - Extracts structured bibliography entries or inline author-year citations while filtering out calendar months, prepositions, and non-author tokens.
5. **Corpus Topic Trends (TF-IDF) & Structural Element Extraction**
   - Computes corpus-wide TF-IDF term rankings and extracts page-indexed tables, mathematical equations/formulas, and figure/image counts.
6. **Claim Contrasts & Research Knowledge Graph**
   - Surfaces cross-paper claim/metric contrasts and renders directed Graphviz knowledge graphs linking documents, classified methodologies, and verified citations.
7. **Grounded Q&A Assistant**
   - Hybrid dense-lexical vector retrieval ($\alpha = 0.65$) with normalized alphanumeric fingerprint deduplication to ensure distinct, page-cited evidence excerpts without repeated chunks.

---

## Project Structure

```text
├── app.py                      # Main Streamlit UI (7-module dashboard & Grounded Q&A)
├── requirements.txt            # Python dependencies
├── data/
│   └── processed/
│       └── chroma_db/          # Persisted ChromaDB vector store
└── src/
    ├── pdf_parser.py           # PyMuPDF text, section, table, equation & image extraction
    ├── embeddings.py           # Sentence-transformer embedding loader
    ├── vector_store.py         # ChromaDB hybrid dense-lexical & balanced multi-paper search
    ├── summarizer.py           # Deterministic 5-section summary & memory-managed local LLM
    ├── gap_analyzer.py         # Cross-paper research gap synthesis & output sanitization
    ├── citation_extractor.py   # Rule-filtered author-year citation & network builder
    └── rag_pipeline.py         # Fingerprint-deduplicated grounded Q&A pipeline
```

---

## Installation & Local Setup

1. **Clone the repository**
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *(Ensure Graphviz system binaries are installed if rendering knowledge graphs locally.)*

3. **Run the Streamlit application**
   ```bash
   streamlit run app.py
   ```
4. **Streamlit link:** https://research-paper-analysis-using-genai-kfs5pljfr5ukt28pcvxeyu.streamlit.app/
---

## Usage Workflow

1. **Upload & Index:** Upload one or more academic/technical PDFs in the sidebar and click **Process & Index Papers** (~30 seconds for a 50-page corpus).
2. **Explore Dashboard Tabs:** Inspect structured 5-section summaries, compare documents side by side, synthesize cross-paper research gaps (~30 seconds), examine filtered citation networks, inspect extracted tables/equations/figures, and view the Graphviz knowledge graph.
3. **Ask Grounded Questions:** Switch to the **Grounded Q&A Assistant** tab, optionally scope retrieval to specific documents, and query metrics, methodologies, or findings with page-level citations.

---

## Author:

Matta Venkata Karthik

**B.Tech:** Computer Science and Design (Data Science)

**College:** NRI Institute Of Technology

**LinkedIn:** https://www.linkedin.com/in/venkata-karthik-matta-b0536b321

**College LinkedIn:** https://www.linkedin.com/company/datascience-nriit

**GitHub:** https://github.com/matta-venkata-karthik
