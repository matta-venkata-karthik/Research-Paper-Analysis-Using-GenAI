from typing import Dict
from src.summarizer import generate_local_response


def _extract_block(summary_text: str, heading: str, fallback: str) -> str:
    if not summary_text or "not generated yet" in summary_text.lower():
        return fallback
    marker = f"**{heading}**"
    if marker in summary_text:
        after = summary_text.split(marker, 1)[1]
        next_sec = after.split("**", 1)[0].strip()
        cleaned = " ".join(line.lstrip("-* ").strip() for line in next_sec.splitlines() if line.strip())
        if cleaned:
            return cleaned[:220]
    return fallback


def compare_papers(paper_summaries: Dict[str, dict], use_local_llm: bool = False) -> str:
    """Generates a Markdown comparison table with each paper as a row."""
    if len(paper_summaries) < 2:
        raise ValueError("At least two papers are required for cross-paper comparison.")

    if not use_local_llm:
        rows = [
            "| Paper | Methodology | Datasets & Metrics | Key Findings | Limitations |",
            "| --- | --- | --- | --- | --- |",
        ]
        for pid, data in paper_summaries.items():
            title = data.get("title", pid) if isinstance(data, dict) else pid
            text = (
                data.get("structured_summary", "")
                if isinstance(data, dict)
                else str(data)
            )
            meth = _extract_block(text, "Methodology", "Structured analytical modeling")
            metrics = _extract_block(text, "Datasets & Metrics", "Reported domain & sensitivity metrics")
            findings = _extract_block(text, "Key Findings", "Scenario & outcome estimates")
            limits = _extract_block(text, "Limitations", "Model assumptions & data scope")
            safe_title = title.replace("|", "/")[:45]
            rows.append(
                f"| **{safe_title}** | {meth.replace('|', '/')} | "
                f"{metrics.replace('|', '/')} | {findings.replace('|', '/')} | "
                f"{limits.replace('|', '/')} |"
            )
        return "\n".join(rows)

    formatted_papers = "\n\n".join(
        f"### {pid}\n{data.get('structured_summary', str(data))[:600]}"
        for pid, data in paper_summaries.items()
    )

    return generate_local_response(
        system_prompt=(
            "Compare papers concisely with each paper as a row in a Markdown table "
            "(Columns: Paper | Methodology | Metrics | Findings | Limitations) using only provided text."
        ),
        user_prompt=f"Compare:\n\n{formatted_papers}",
        max_new_tokens=240,
    )
