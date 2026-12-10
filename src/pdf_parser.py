import hashlib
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

METHODOLOGY_KEYWORDS = {
    "Cost-Effectiveness / Modeling": [
        "cost-effectiveness", "sroi", "daly", "qaly", "icer", "simulation",
        "monte carlo", "sensitivity analysis", "model", "multiplier",
    ],
    "Systematic Review / Meta-Analysis": [
        "systematic review", "meta-analysis", "prisma", "pooled",
        "inclusion criteria", "search strategy", "heterogeneity",
    ],
    "Clinical / Experimental Trial": [
        "randomized", "clinical trial", "placebo", "cohort", "intervention",
        "baseline", "treatment arm", "follow-up",
    ],
    "Empirical / Quantitative Analysis": [
        "regression", "dataset", "p-value", "confidence interval", "correlation",
        "panel data", "statistically significant", "sample size",
    ],
    "Qualitative / Policy Analysis": [
        "interview", "thematic", "policy", "stakeholder", "governance",
        "case study", "framework",
    ],
}

EQUATION_RE = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^=\n]{3,}|[∑∏∫√≈≤≥±×÷]|\\frac|\\sum|\\times)"
)


def _classify_methodology(text: str) -> str:
    """Classifies research methodology using fast keyword matching without LLM overhead."""
    lowered = text.lower()
    scores: Dict[str, int] = {}
    for label, keywords in METHODOLOGY_KEYWORDS.items():
        scores[label] = sum(lowered.count(kw) for kw in keywords)

    best_label, best_score = max(scores.items(), key=lambda item: item[1])
    return best_label if best_score > 0 else "General / Exploratory"


def parse_research_paper(pdf_path: str | Path) -> Dict:
    """Extracts page-level text, sections, tables, equations, figures, hash, and methodology."""
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(pdf_path)

    pages_data: List[Dict] = []
    sections: Dict[str, List[str]] = {key: [] for key in SECTION_PATTERNS}
    sections["general"] = []
    section_page_map: Dict[str, List[int]] = {key: [] for key in SECTION_PATTERNS}
    section_page_map["general"] = []

    tables_extracted: List[Dict] = []
    equations_extracted: List[Dict] = []
    total_figures = 0
    figures_by_page: List[Dict] = []

    current_section = "general"
    raw_title = (doc.metadata.get("title") or "").strip()
    title = raw_title if raw_title and raw_title.lower() != "untitled" else pdf_path.stem

    for page_idx, page in enumerate(doc, start=1):
        text = page.get_text("text")
        pages_data.append({"page": page_idx, "text": text})

        # Figures / embedded images count
        page_images = page.get_images(full=True)
        img_count = len(page_images)
        total_figures += img_count
        if img_count > 0:
            figures_by_page.append({"page": page_idx, "image_count": img_count})

        # Tables via PyMuPDF table finder (safe fallback if unsupported on older builds)
        try:
            table_finder = page.find_tables()
            for t_idx, tbl in enumerate(table_finder.tables, start=1):
                rows = tbl.extract()
                if rows:
                    preview_rows = [
                        " | ".join((cell or "").strip().replace("\n", " ") for cell in row)
                        for row in rows[:6]
                    ]
                    tables_extracted.append(
                        {
                            "page": page_idx,
                            "table_index": t_idx,
                            "rows_count": len(rows),
                            "cols_count": len(rows[0]) if rows[0] else 0,
                            "preview": "\n".join(preview_rows),
                        }
                    )
        except Exception:
            pass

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
                section_page_map[current_section].append(page_idx)

            if len(clean_line) >= 6 and EQUATION_RE.search(clean_line):
                equations_extracted.append(
                    {
                        "page": page_idx,
                        "section": current_section,
                        "expression": clean_line[:220],
                    }
                )

    doc.close()

    full_text = "\n\n".join(
        f"[Page {p['page']}]\n{p['text']}" for p in pages_data if p["text"].strip()
    )
    normalized_for_hash = re.sub(r"\s+", " ", full_text).strip().lower()
    content_hash = hashlib.sha256(normalized_for_hash.encode("utf-8")).hexdigest()
    methodology_type = _classify_methodology(full_text)

    # Deduplicate equations while preserving order
    unique_equations: List[Dict] = []
    seen_eq = set()
    for eq in equations_extracted:
        key = eq["expression"]
        if key not in seen_eq:
            seen_eq.add(key)
            unique_equations.append(eq)

    return {
        "paper_id": pdf_path.stem,
        "title": title,
        "file_path": str(pdf_path),
        "num_pages": len(pages_data),
        "pages": pages_data,
        "full_text": full_text,
        "content_hash": content_hash,
        "methodology_type": methodology_type,
        "section_pages": section_page_map,
        "tables": tables_extracted,
        "equations": unique_equations[:40],
        "figures": {
            "total_images": total_figures,
            "by_page": figures_by_page,
        },
        "sections": {k: "\n".join(v) for k, v in sections.items() if v},
    }
