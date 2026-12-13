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
    cleaned = (label or "").strip()
    if len(cleaned) < 2:
        return False
    tokens = [tok for tok in re.split(r"[\s\-]+", cleaned.lower()) if tok]
    if not tokens:
        return False
    if tokens[0] in _EXCLUDED_FIRST_TOKENS:
        return False
    # Reject single-token entries that are not an "et al." citation
    if len(tokens) == 1 and "et al" not in cleaned.lower():
        return False
    return True


def extract_references(parsed_paper: Dict) -> List[Dict[str, str]]:
    """Extracts structured reference entries or clean inline author-year citations."""
    sections = parsed_paper.get("sections") or {}
    ref_section_text = (sections.get("references") or "").strip()
    entries_out: List[Dict[str, str]] = []

    if ref_section_text:
        raw_items = re.split(r"\n(?=\[\d+\]|\d+\.\s+[A-Z])", ref_section_text)
        for raw_item in raw_items:
            normalized = " ".join(raw_item.split())
            if len(normalized) < 15:
                continue
            lead_match = re.match(r"^(?:\[\d+\]|\d+\.)?\s*([A-Za-z\-]+)", normalized)
            if lead_match and lead_match.group(1).lower() in _EXCLUDED_FIRST_TOKENS:
                continue
            yr_match = re.search(r"\b(19|20)\d{2}\b", normalized)
            entries_out.append(
                {
                    "ref_index": str(len(entries_out) + 1),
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
