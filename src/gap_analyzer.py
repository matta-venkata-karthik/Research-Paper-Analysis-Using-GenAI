import re
from typing import List

from pydantic import BaseModel

from src.summarizer import generate_local_response
from src.vector_store import ResearchVectorStore

GAP_ANALYSIS_MAX_NEW_TOKENS = 512

_EMPTY_OR_DANGLING_RE = re.compile(
    r"^\s*(?:[-*•]+|\d+[.)])?\s*(?:''|\"\"|`+|limitations?|future\s+research\s+directions?)?\s*:?\s*$",
    re.IGNORECASE,
)
_HEADING_ONLY_RE = re.compile(
    r"^\s*(?:\d+[.)]\s*)?\*{0,2}[^.!?\n]{1,120}\*{0,2}\s*$"
)


class ResearchGapReport(BaseModel):
    analysis_markdown: str
    suggested_future_directions: List[str]


def _clean_bullet(line: str) -> str:
    cleaned = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", line).strip()
    return cleaned.replace("**", "").strip()


def _clean_analysis_markdown(text: str) -> str:
    """Removes empty trailing bullets, stray quotes, and unfinished trailing items."""
    if not text:
        return ""

    lines = [line.rstrip() for line in text.splitlines()]

    while lines:
        last = lines[-1].strip()
        if not last or _EMPTY_OR_DANGLING_RE.match(last):
            lines.pop()
            continue
        # If the final line is a numbered item heading or ends mid-sentence without terminal punctuation
        if re.match(r"^\s*\d+[.)]\s+", last) or not re.search(r"[.!?\"')\]*]$", last):
            lines.pop()
            continue
        break

    return "\n".join(lines).strip()


def identify_research_gaps(
    vector_store: ResearchVectorStore,
    paper_ids: List[str],
    max_new_tokens: int = GAP_ANALYSIS_MAX_NEW_TOKENS,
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
        f"[{d.metadata['title']} | {d.metadata['section']}]: {d.page_content[:400]}"
        for d in docs
    )

    raw_analysis = generate_local_response(
        system_prompt=(
            "You are an academic research strategist. Identify recurring limitations "
            "and concrete future research directions based strictly on the provided excerpts. "
            "Finish every numbered item and bullet with complete sentences."
        ),
        user_prompt=(
            "Analyze these excerpts and list 3 to 5 concrete future research directions:\n\n"
            f"{evidence}"
        ),
        max_new_tokens=max_new_tokens,
    )

    analysis = _clean_analysis_markdown(raw_analysis)

    directions = [
        _clean_bullet(line)
        for line in analysis.splitlines()
        if re.match(r"^\s*(?:[-*•]+|\d+[.)])\s+", line) and _clean_bullet(line)
    ]
    if not directions and analysis:
        directions = [_clean_bullet(analysis)]

    return ResearchGapReport(
        analysis_markdown=analysis,
        suggested_future_directions=directions[:5],
    )
