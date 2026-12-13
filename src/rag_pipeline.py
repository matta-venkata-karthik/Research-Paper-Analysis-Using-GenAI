import hashlib
from pathlib import Path
import re
from typing import Dict, List, Optional

from src.chunking import create_section_chunks
from src.citation_extractor import extract_references
from src.pdf_parser import parse_research_paper
from src.summarizer import generate_local_response, summarize_paper
from src.vector_store import ResearchVectorStore


class ResearchRAGPipeline:
    """End-to-end ingestion, indexing, and grounded question-answering pipeline."""

    def __init__(self, persist_dir: str = "data/processed/chroma_db"):
        self.vector_store = ResearchVectorStore(persist_dir=persist_dir)
        self.ingested_paper_ids: List[str] = []
        self._qa_cache: Dict[str, Dict] = {}

    def ingest_paper(self, pdf_path: str | Path, generate_summary: bool = False) -> Dict:
        """Parses a PDF, indexes section chunks, extracts citations, and builds metadata."""
        parsed = parse_research_paper(pdf_path)
        chunks = create_section_chunks(parsed)
        self.vector_store.add_documents(chunks)

        paper_id = parsed["paper_id"]
        if paper_id not in self.ingested_paper_ids:
            self.ingested_paper_ids.append(paper_id)

        sections = parsed.get("sections") or {}
        full_text = parsed.get("full_text") or ""

        if generate_summary:
            summary = summarize_paper(parsed, use_local_llm=False)
        else:
            summary = {
                "structured_summary": (
                    "Summary not generated yet—click **Generate Summary** to build it."
                ),
                "abstract_excerpt": (sections.get("abstract") or full_text)[:400],
            }

        return {
            "paper_id": paper_id,
            "title": parsed["title"],
            "num_pages": parsed["num_pages"],
            "content_hash": parsed.get("content_hash", ""),
            "methodology_type": parsed.get("methodology_type", "General / Exploratory"),
            "sections": sections,
            "full_text": full_text[:12000],
            "tables": parsed.get("tables", []),
            "equations": parsed.get("equations", []),
            "figures": parsed.get("figures", {"total_images": 0, "by_page": []}),
            "summary": summary,
            "references": extract_references(parsed),
        }

    def _normalize_fingerprint(self, text: str) -> str:
        """Creates a normalized text signature to catch identical and overlapping chunks."""
        compact = re.sub(r"\s+", " ", (text or "").strip().lower())
        alnum_only = re.sub(r"[^a-z0-9]+", " ", compact).strip()
        return alnum_only[:180]

    def _deduplicate_chunks(self, docs: List) -> List:
        """Removes duplicate or heavily overlapping chunks across retrieved results."""
        unique_docs = []
        seen_keys = set()
        seen_fingerprints = set()

        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            content = getattr(doc, "page_content", "") or ""
            norm_prefix = " ".join(content.split())[:140].lower()
            fingerprint = self._normalize_fingerprint(content)
            paper_key = str(meta.get("paper_id") or meta.get("title") or "")
            page_key = str(meta.get("page", 1))

            exact_key = (paper_key, page_key, norm_prefix)
            content_key = (paper_key, fingerprint)

            if not fingerprint:
                continue
            if exact_key in seen_keys or content_key in seen_fingerprints:
                continue

            seen_keys.add(exact_key)
            seen_fingerprints.add(content_key)
            unique_docs.append(doc)

        return unique_docs

    def answer_question(
        self,
        question: str,
        paper_ids: Optional[List[str]] = None,
        k: int = 4,
        use_local_llm: bool = False,
    ) -> Dict:
        """Answers a query with deduplicated excerpts and page-level source citations."""
        target_ids = paper_ids if paper_ids else list(self.ingested_paper_ids)
        cache_payload = (
            f"{question.strip().lower()}|{'|'.join(sorted(target_ids))}|{k}|{use_local_llm}"
        )
        cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

        if cache_key in self._qa_cache:
            return self._qa_cache[cache_key]

        fetch_k = max(k * 2, 8)
        if len(target_ids) > 1:
            raw_docs = self.vector_store.search_balanced_across_papers(
                query=question,
                paper_ids=target_ids,
                k_per_paper=max(2, fetch_k // len(target_ids) + 1),
            )
        else:
            raw_docs = self.vector_store.search(
                query=question,
                k=fetch_k,
                paper_ids=target_ids if target_ids else None,
            )

        deduped_docs = self._deduplicate_chunks(raw_docs or [])[:6]
        if not deduped_docs:
            result = {
                "answer": "No relevant context found in the uploaded papers.",
                "sources": [],
            }
            self._qa_cache[cache_key] = result
            return result

        context_blocks: List[str] = []
        sources: List[str] = []
        for idx, doc in enumerate(deduped_docs, start=1):
            meta = getattr(doc, "metadata", {}) or {}
            page_num = meta.get("page", 1)
            title = meta.get("title", "Document")
            section = meta.get("section", "general")
            citation_tag = f"[{idx}] {title} (Section: {section}, p. {page_num})"
            context_blocks.append(f"{citation_tag}\n{(doc.page_content or '')[:450]}")
            sources.append(citation_tag)

        unique_sources = list(dict.fromkeys(sources))

        if not use_local_llm:
            bullets = ["Grounded findings from retrieved excerpts:\n"]
            for idx, doc in enumerate(deduped_docs[:4], start=1):
                meta = getattr(doc, "metadata", {}) or {}
                page_num = meta.get("page", 1)
                title = meta.get("title", "Document")
                excerpt = " ".join((doc.page_content or "").split())[:320]
                bullets.append(f"- **[{idx}] {title} (p. {page_num}):** {excerpt}")
            result = {"answer": "\n".join(bullets), "sources": unique_sources}
            self._qa_cache[cache_key] = result
            return result

        llm_answer = generate_local_response(
            system_prompt=(
                "Answer ONLY using exact facts and numbers from the provided excerpts. "
                "Do not invent metrics or thresholds. Cite inline as [1], [2], etc., "
                "and finish every bullet or sentence completely."
            ),
            user_prompt=f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {question}",
            max_new_tokens=240,
        )
        result = {"answer": llm_answer, "sources": unique_sources}
        self._qa_cache[cache_key] = result
        return result
