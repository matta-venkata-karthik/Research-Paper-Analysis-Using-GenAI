import re
from typing import Dict, List

_EXCLUDED_FIRST_TOKENS = frozenset(
    {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "in", "on", "at", "by", "for", "from", "to", "the", "and", "or",
        "current", "vis", "table", "figure", "fig", "section", "page", "p",
    }
)

_INLINE_CITATION_RE = re.compile(
    r"\b([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-]+)?)"
    r"\s*\(?((?:19|20)\d{2})\)?"
)


def _is_valid_author_label(label: str) -> bool:
    cleaned = label.strip()
    if len(cleaned) < 2:
        return False
    lead_word = re.split(r"[\s\-]+", cleaned.lower())[0]
    return lead_word not in _EXCLUDED_FIRST_TOKENS


def extract_references(parsed_paper: Dict) -> List[Dict[str, str]]:
    """Extracts structured reference entries or clean inline author-year citations."""
    sections = parsed_paper.get("sections") or {}
    ref_section_text = (sections.get("references") or "").strip()
    entries_out: List[Dict[str, str]] = []

    if ref_section_text:
        raw_items = re.split(r"\n(?=\[\d+\]|\d+\.\s+[A-Z])", ref_section_text)
        for idx, raw_item in enumerate(raw_items, start=1):
            normalized = " ".join(raw_item.split())
            if len(normalized) < 15:
                continue
            yr_match = re.search(r"\b(19|20)\d{2}\b", normalized)
            entries_out.append(
                {
                    "ref_index": str(idx),
                    "year": yr_match.group(0) if yr_match else "Unknown",
                    "citation": normalized,
                }
            )
        if entries_out:
            return entries_out

    body_text = (parsed_paper.get("full_text") or "").strip()
    if not body_text:
        return []

    seen_pairs = set()
    for author_raw, year in _INLINE_CITATION_RE.findall(body_text):
        author = author_raw.strip()
        if not _is_valid_author_label(author):
            continue
        dedup_key = f"{author.lower()}|{year}"
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)
        entries_out.append(
            {
                "ref_index": str(len(entries_out) + 1),
                "year": year,
                "citation": f"{author} ({year})",
            }
        )
        if len(entries_out) >= 40:
            break

    return entries_out
