import re
from typing import Dict, List


def extract_references(parsed_paper: Dict) -> List[Dict[str, str]]:
    """Extracts numbered or bracketed reference entries from the isolated References section."""
    ref_text = parsed_paper["sections"].get("references", "")
    if not ref_text:
        return []

    # Split entries starting with "[1] Author..." or "1. Author..."
    entries = re.split(r"\n(?=\[\d+\]|\d+\.\s+[A-Z])", ref_text)
    structured_refs: List[Dict[str, str]] = []

    for idx, entry in enumerate(entries, start=1):
        clean_entry = " ".join(entry.split())
        if len(clean_entry) < 15:
            continue

        year_match = re.search(r"\b(19|20)\d{2}\b", clean_entry)
        structured_refs.append(
            {
                "ref_index": str(idx),
                "year": year_match.group(0) if year_match else "Unknown",
                "citation": clean_entry,
            }
        )

    return structured_refs
