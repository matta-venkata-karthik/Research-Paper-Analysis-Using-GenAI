import sys
from pathlib import Path
import pymupdf
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pdf_parser import parse_research_paper
from src.text_cleaner import clean_academic_text
from src.chunking import create_section_chunks
from src.citation_extractor import extract_references


@pytest.fixture
def sample_academic_pdf(tmp_path: Path) -> Path:
    """Creates a synthetic multi-section academic PDF for parser and chunker testing."""
    pdf_path = tmp_path / "sample_rag_paper.pdf"
    doc = pymupdf.open()
    doc.set_metadata({"title": "Hybrid RAG for Scientific Literature Analysis"})

    page = doc.new_page()
    content = (
        "Abstract\n"
        "We propose a layout-aware retrieval-augmented generation system for scientific papers.\n\n"
        "1. Introduction\n"
        "Manual literature reviews require reading dozens of dense multi-column documents.\n\n"
        "2. Methodology\n"
        "Our pipeline segments PDFs into canonical sections and indexes dense embeddings in ChromaDB.\n\n"
        "3. Results\n"
        "Experiments demonstrate substantial improvements in section-level retrieval precision.\n\n"
        "4. Conclusion\n"
        "Future work will explore cross-lingual citation graph extraction.\n\n"
        "References\n"
        "[1] Vaswani et al., Attention Is All You Need, NeurIPS 2017.\n"
        "[2] Lewis et al., Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, NeurIPS 2020.\n"
    )
    page.insert_text((50, 50), content, fontsize=10)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_parse_research_paper_sections(sample_academic_pdf: Path):
    parsed = parse_research_paper(sample_academic_pdf)

    assert parsed["paper_id"] == "sample_rag_paper"
    assert parsed["title"] == "Hybrid RAG for Scientific Literature Analysis"
    assert parsed["num_pages"] == 1

    expected_sections = {
        "abstract",
        "introduction",
        "methodology",
        "results",
        "conclusion",
        "references",
    }
    assert expected_sections.issubset(set(parsed["sections"].keys()))
    assert "ChromaDB" in parsed["sections"]["methodology"]


def test_text_cleaner_rejoins_hyphenated_words():
    raw = "Transfor-\nmers achieve strong per-\nformance.\n\nNew paragraph here."
    cleaned = clean_academic_text(raw)
    assert "Transformers achieve strong performance." in cleaned
    assert "\n\nNew paragraph here." in cleaned


def test_chunking_excludes_references_and_tags_metadata(sample_academic_pdf: Path):
    parsed = parse_research_paper(sample_academic_pdf)
    chunks = create_section_chunks(parsed, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 0
    sections_indexed = {c.metadata["section"] for c in chunks}
    assert "references" not in sections_indexed
    assert "methodology" in sections_indexed
    assert all(c.metadata["paper_id"] == "sample_rag_paper" for c in chunks)


def test_citation_extractor_parses_years(sample_academic_pdf: Path):
    parsed = parse_research_paper(sample_academic_pdf)
    refs = extract_references(parsed)

    assert len(refs) == 2
    assert refs[0]["year"] == "2017"
    assert refs[1]["year"] == "2020"
