from typing import Dict
from src.summarizer import generate_local_response


def compare_papers(paper_summaries: Dict[str, dict]) -> str:
    """Generates a Markdown comparison matrix and trade-off synthesis across multiple papers."""
    if len(paper_summaries) < 2:
        raise ValueError("At least two papers are required for cross-paper comparison.")

    formatted_papers = "\n\n".join(
        f"### {pid}\n{data.get('structured_summary', str(data))[:1200]}"
        for pid, data in paper_summaries.items()
    )

    return generate_local_response(
        system_prompt=(
            "You are an academic researcher. Compare multiple papers objectively using "
            "a Markdown table followed by a concise synthesis of key methodological trade-offs."
        ),
        user_prompt=(
            "Create a Markdown comparison table comparing Objective, Methodology, "
            f"Evaluation, and Limitations across these papers:\n\n{formatted_papers}"
        ),
        max_new_tokens=700,
    )
