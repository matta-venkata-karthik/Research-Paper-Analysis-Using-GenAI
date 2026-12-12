import re
from typing import Dict, List

_NON_AUTHOR_PREFIXES = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "in", "on", "at", "by", "for", "from", "to", "the", "and", "or",
    "current", "vis", "table", "figure", "fig", "section", "page", "p",
}


def extract_references(parsed_paper: Dict) -> List[Dict[str, str]]:
    """Extracts numbered references or falls back to inline author-year citations."""
    sections = parsed_paper.get("sections", {}) or {}
    ref_text = sections.get("references", "") or ""
    structured_refs: List[Dict[str, str]] = []

    if ref_text.strip():
        entries = re.split(r"\n(?=\[\d+\]|\d+\.\s+[A-Z])", ref_text)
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
        if structured_refs:
            return structured_refs

    full_text = parsed_paper.get("full_text", "") or ""
    if not full_text.strip():
        return []

    matches = re.findall(
        r"\b([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]+)?)\s*\(?((?:19|20)\d{2})\)?",
        full_text,
    )
    seen = set()
    for author, year in matches:
        clean_author = author.strip()
        first_token = re.split(r"[\s\-]+", clean_author.lower())[0]
        if first_token in _NON_AUTHOR_PREFIXES or len(clean_author) < 2:
            continue
        key = f"{clean_author.lower()}|{year}"
        if key in seen:
            continue
        seen.add(key)
        structured_refs.append(
            {
                "ref_index": str(len(structured_refs) + 1),
                "year": year,
                "citation": f"{clean_author} ({year})",
            }
        )
        if len(structured_refs) >= 40:
            break

    return structured_refs
