import re
from typing import List
from pydantic import BaseModel
from src.vector_store import ResearchVectorStore
from src.summarizer import generate_local_response


class ResearchGapReport(BaseModel):
    analysis_markdown: str
    suggested_future_directions: List[str]


def _clean_bullet(line: str) -> str:
    cleaned = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip()
    return cleaned.replace("**", "").strip()


def identify_research_gaps(
    vector_store: ResearchVectorStore, paper_ids: List[str]
) -> ResearchGapReport:
    """Synthesizes shared bottlenecks and unexplored future directions across papers."""
    if not paper_ids:
        raise ValueError("At least one paper_id is required to identify research gaps.")

    docs = vector_store.search_balanced_across_papers(
        query="limitations future work drawbacks challenges open problems",
        paper_ids=paper_ids,
        k_per_paper=2,
    )

    if not docs:
        return ResearchGapReport(
            analysis_markdown="No limitation or future-work excerpts found in the indexed papers.",
            suggested_future_directions=[],
        )

    evidence = "\n\n".join(
        f"[{d.metadata['title']} | {d.metadata['section']}]: {d.page_content[:450]}"
        for d in docs
    )

    analysis = generate_local_response(
        system_prompt=(
            "You are an academic research strategist. Identify recurring limitations "
            "and concrete future research directions based strictly on the provided excerpts."
        ),
        user_prompt=(
            "Analyze these excerpts and list 3 to 5 concrete future research directions:\n\n"
            f"{evidence}"
        ),
        max_new_tokens=300,
    )

    directions = [
        _clean_bullet(line)
        for line in analysis.splitlines()
        if re.match(r"^\s*(?:[-*•]+|\d+[.)])\s+", line) and _clean_bullet(line)
    ]
    if not directions:
        directions = [_clean_bullet(analysis)]

    return ResearchGapReport(
        analysis_markdown=analysis,
        suggested_future_directions=directions[:5],
    )
