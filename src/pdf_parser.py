import re
from pathlib import Path
from typing import Dict, List
import pymupdf


SECTION_PATTERNS = {
    "abstract": r"^\s*(?:abstract)\s*$",
    "introduction": r"^\s*(?:1\.?\s*|i\.?\s*)?introduction\s*$",
    "related_work": r"^\s*(?:2\.?\s*|ii\.?\s*)?(?:related\s+work|literature\s+review)\s*$",
    "methodology": r"^\s*(?:\d+\.?\s*|[ivx]+\.?\s*)?(?:methodology|methods|proposed\s+(?:method|approach|system|framework)|materials\s+and\s+methods)\s*$",
    "results": r"^\s*(?:\d+\.?\s*|[ivx]+\.?\s*)?(?:results|experiments|experimental\s+results|evaluation|results\s+and\s+discussion)\s*$",
    "conclusion": r"^\s*(?:\d+\.?\s*|[ivx]+\.?\s*)?(?:conclusion|conclusions|future\s+work|conclusion\s+and\s+future\s+work)\s*$",
    "references": r"^\s*(?:references|bibliography)\s*$",
}


def parse_research_paper(pdf_path: str | Path) -> Dict:
    """Extracts page-level text, metadata, and section-segmented content from a research PDF."""
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(pdf_path)

    pages_data: List[Dict] = []
    sections: Dict[str, List[str]] = {key: [] for key in SECTION_PATTERNS}
    sections["general"] = []

    current_section = "general"
    title = doc.metadata.get("title") or pdf_path.stem

    for page_idx, page in enumerate(doc, start=1):
        text = page.get_text("text")
        pages_data.append({"page": page_idx, "text": text})

        for line in text.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue

            matched_section = None
            if len(clean_line) < 60:
                for sec_name, pattern in SECTION_PATTERNS.items():
                    if re.match(pattern, clean_line, re.IGNORECASE):
                        matched_section = sec_name
                        break

            if matched_section:
                current_section = matched_section
            else:
                sections[current_section].append(clean_line)

    doc.close()

    return {
        "paper_id": pdf_path.stem,
        "title": title.strip(),
        "file_path": str(pdf_path),
        "num_pages": len(pages_data),
        "pages": pages_data,
        "sections": {k: "\n".join(v) for k, v in sections.items() if v},
    }
