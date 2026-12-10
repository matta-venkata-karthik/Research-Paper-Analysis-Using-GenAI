import sys
from pathlib import Path
from unittest.mock import patch
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.summarizer import summarize_paper
from src.paper_comparator import compare_papers


@pytest.fixture
def sample_parsed_dict():
    return {
        "paper_id": "2602.23330v1",
        "title": "Toward Expert Investment Teams: A Multi-Agent LLM System",
        "sections": {
            "abstract": "We present a multi-agent LLM trading framework with fine-grained task decomposition.",
            "methodology": "Specialized analyst, risk, and execution agents collaborate over market signals.",
            "conclusion": "Future work includes multi-asset portfolio generalization and latency reduction.",
        },
    }


@patch("src.summarizer.generate_local_response")
def test_summarize_paper_returns_expected_keys(mock_llm, sample_parsed_dict):
    mock_llm.return_value = (
        "- Problem Addressed: Financial trading automation\n"
        "- Methodology: Fine-grained multi-agent decomposition\n"
        "- Key Findings: Outperforms baseline single-agent prompts"
    )

    result = summarize_paper(sample_parsed_dict)

    assert "structured_summary" in result
    assert "abstract_excerpt" in result
    assert "Multi-agent" in result["structured_summary"] or "multi-agent" in result["structured_summary"]
    assert result["abstract_excerpt"].startswith("We present a multi-agent")
    mock_llm.assert_called_once()


@patch("src.paper_comparator.generate_local_response")
def test_compare_papers_generates_markdown_table(mock_llm):
    mock_llm.return_value = (
        "| Paper | Objective | Methodology |\n"
        "|---|---|---|\n"
        "| Paper A | Trading | Multi-agent |\n"
        "| Paper B | Diagnostics | Tool-augmented LLM |"
    )

    summaries = {
        "paper_a": {"structured_summary": "Multi-agent trading framework."},
        "paper_b": {"structured_summary": "Chest X-ray diagnostic reasoning agent."},
    }
    output = compare_papers(summaries)

    assert "| Paper |" in output
    mock_llm.assert_called_once()


def test_compare_papers_requires_at_least_two_papers():
    with pytest.raises(ValueError, match="At least two papers"):
        compare_papers({"only_one": {"structured_summary": "Single paper summary."}})
