from typing import Dict
from src.summarizer import generate_local_response


def compare_papers(paper_summaries: Dict[str, dict]) -> str:
    """Generates a compact Markdown comparison matrix across multiple papers."""
    if len(paper_summaries) < 2:
        raise ValueError("At least two papers are required for cross-paper comparison.")

    formatted_papers = "\n\n".join(
        f"### {pid}\n{data.get('structured_summary', str(data))[:800]}"
        for pid, data in paper_summaries.items()
    )

    return generate_local_response(
        system_prompt=(
            "You are an academic researcher. Compare multiple papers concisely using "
            "a Markdown table followed by a brief synthesis of key trade-offs."
        ),
        user_prompt=(
            "Create a Markdown comparison table comparing Objective, Methodology, "
            f"Evaluation, and Limitations across these papers:\n\n{formatted_papers}"
        ),
        max_new_tokens=360,
    )
