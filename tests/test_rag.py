import sys
from pathlib import Path
from unittest.mock import patch
import pymupdf
import pytest
from langchain_core.embeddings import FakeEmbeddings

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.rag_pipeline import ResearchRAGPipeline
from src.gap_analyzer import identify_research_gaps


def _create_dummy_pdf(path: Path, title: str, methodology: str, conclusion: str) -> Path:
    doc = pymupdf.open()
    doc.set_metadata({"title": title})
    page = doc.new_page()
    text = (
        f"Abstract\nThis paper investigates {title}.\n\n"
        f"2. Methodology\n{methodology}\n\n"
        f"4. Conclusion\n{conclusion}\n\n"
        "References\n[1] Smith et al., Baseline Study, 2023.\n"
    )
    page.insert_text((50, 50), text, fontsize=10)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def rag_pipeline(tmp_path: Path):
    """Initializes ResearchRAGPipeline with isolated ChromaDB and fast deterministic embeddings."""
    with patch("src.vector_store.get_embedding_model", return_value=FakeEmbeddings(size=64)):
        pipeline = ResearchRAGPipeline(persist_dir=str(tmp_path / "test_chroma_db"))
        yield pipeline


@patch("src.rag_pipeline.generate_local_response")
@patch("src.summarizer.generate_local_response")
def test_end_to_end_ingest_and_grounded_qa(
    mock_sum_llm, mock_qa_llm, rag_pipeline: ResearchRAGPipeline, tmp_path: Path
):
    mock_sum_llm.return_value = "- Problem Addressed: Test domain\n- Key Findings: Strong accuracy"
    mock_qa_llm.return_value = "Both papers rely on transformer encoders [1] [2]."

    pdf_1 = _create_dummy_pdf(
        tmp_path / "paper_one.pdf",
        title="Paper One: Dense Retrieval",
        methodology="Uses dual-encoder dense retrieval over scientific abstracts.",
        conclusion="Limitations include high GPU memory consumption on long documents.",
    )
    pdf_2 = _create_dummy_pdf(
        tmp_path / "paper_two.pdf",
        title="Paper Two: Multi-Agent Synthesis",
        methodology="Uses hierarchical agents to verify factual grounding.",
        conclusion="Future work should reduce multi-turn inference latency.",
    )

    res_1 = rag_pipeline.ingest_paper(pdf_1)
    res_2 = rag_pipeline.ingest_paper(pdf_2)

    assert res_1["paper_id"] == "paper_one"
    assert res_2["paper_id"] == "paper_two"
    assert len(rag_pipeline.ingested_paper_ids) == 2

    qa_result = rag_pipeline.answer_question("What methodologies do these papers use?")
    assert "[1]" in qa_result["answer"]
    assert len(qa_result["sources"]) >= 2
    assert any("Paper One" in src for src in qa_result["sources"])
    assert any("Paper Two" in src for src in qa_result["sources"])


@patch("src.gap_analyzer.generate_local_response")
@patch("src.summarizer.generate_local_response")
def test_identify_research_gaps_returns_structured_report(
    mock_sum_llm, mock_gap_llm, rag_pipeline: ResearchRAGPipeline, tmp_path: Path
):
    mock_sum_llm.return_value = "- Summary bullet"
    mock_gap_llm.return_value = (
        "- Reduce inference latency in multi-agent verification loops.\n"
        "- Optimize GPU memory usage for long-context scientific PDFs."
    )

    pdf = _create_dummy_pdf(
        tmp_path / "gap_paper.pdf",
        title="Long-Context Scientific QA",
        methodology="Chunked attention over full-text PDFs.",
        conclusion="Limitations include high memory overhead and latency.",
    )
    rag_pipeline.ingest_paper(pdf)

    report = identify_research_gaps(rag_pipeline.vector_store, ["gap_paper"])
    assert len(report.suggested_future_directions) == 2
    assert "latency" in report.suggested_future_directions[0].lower()
