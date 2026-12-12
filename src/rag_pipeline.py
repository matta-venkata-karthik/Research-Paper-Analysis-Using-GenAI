import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from src.pdf_parser import parse_research_paper
from src.chunking import create_section_chunks
from src.vector_store import ResearchVectorStore
from src.summarizer import summarize_paper, generate_local_response
from src.citation_extractor import extract_references


class ResearchRAGPipeline:
    def __init__(self, persist_dir: str = "data/processed/chroma_db"):
        self.vector_store = ResearchVectorStore(persist_dir=persist_dir)
        self.ingested_paper_ids: List[str] = []
        self._qa_cache: Dict[str, Dict] = {}

    def ingest_paper(self, pdf_path: str | Path, generate_summary: bool = False) -> Dict:
        """Parses, chunks, embeds, and extracts references; optionally summarizes."""
        parsed = parse_research_paper(pdf_path)
        chunks = create_section_chunks(parsed)
        self.vector_store.add_documents(chunks)

        if parsed["paper_id"] not in self.ingested_paper_ids:
            self.ingested_paper_ids.append(parsed["paper_id"])

        sections = parsed.get("sections", {}) or {}
        full_text = parsed.get("full_text", "") or ""

        summary = (
            summarize_paper(parsed, use_local_llm=False)
            if generate_summary
            else {
                "structured_summary": "Summary not generated yet—click **Generate AI Summary** to build it.",
                "abstract_excerpt": (sections.get("abstract", "") or full_text)[:400],
            }
        )
        references = extract_references(parsed)

        return {
            "paper_id": parsed["paper_id"],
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
            "references": references,
        }

    def answer_question(
        self,
        question: str,
        paper_ids: Optional[List[str]] = None,
        k: int = 4,
        use_local_llm: bool = False,
    ) -> Dict:
        """Answers a user query using balanced hybrid search + deduplicated page citations."""
        target_ids = paper_ids if paper_ids else self.ingested_paper_ids
        cache_key = hashlib.sha256(
            f"{question.strip().lower()}|{'|'.join(sorted(target_ids))}|{k}|{use_local_llm}".encode()
        ).hexdigest()
        if cache_key in self._qa_cache:
            return self._qa_cache[cache_key]

        if len(target_ids) > 1:
            retrieved_docs = self.vector_store.search_balanced_across_papers(
                query=question,
                paper_ids=target_ids,
                k_per_paper=max(1, k // len(target_ids) + 1),
            )
        else:
            retrieved_docs = self.vector_store.search(
                query=question, k=k, paper_ids=target_ids if target_ids else None
            )

        if not retrieved_docs:
            res = {
                "answer": "No relevant context found in the uploaded papers.",
                "sources": [],
            }
            self._qa_cache[cache_key] = res
            return res

        deduped_docs = []
        seen_chunks = set()
        for doc in retrieved_docs:
            norm_text = " ".join((doc.page_content or "").split())[:140].lower()
            dedup_key = (
                doc.metadata.get("paper_id", doc.metadata.get("title", "")),
                doc.metadata.get("page", 1),
                norm_text,
            )
            if dedup_key in seen_chunks:
                continue
            seen_chunks.add(dedup_key)
            deduped_docs.append(doc)

        context_blocks: List[str] = []
        sources: List[str] = []
        for idx, doc in enumerate(deduped_docs[:6], start=1):
            page_num = doc.metadata.get("page", 1)
            tag = (
                f"[{idx}] {doc.metadata['title']} "
                f"(Section: {doc.metadata['section']}, p. {page_num})"
            )
            context_blocks.append(f"{tag}\n{doc.page_content[:450]}")
            sources.append(tag)

        unique_sources = list(dict.fromkeys(sources))

        if not use_local_llm:
            lines = ["Grounded findings from retrieved excerpts:\n"]
            for idx, doc in enumerate(deduped_docs[:4], start=1):
                page_num = doc.metadata.get("page", 1)
                snippet = " ".join(doc.page_content.split())[:320]
                lines.append(
                    f"- **[{idx}] {doc.metadata['title']} (p. {page_num}):** {snippet}"
                )
            res = {"answer": "\n".join(lines), "sources": unique_sources}
            self._qa_cache[cache_key] = res
            return res

        answer = generate_local_response(
            system_prompt=(
                "Answer ONLY using exact facts and numbers from the provided excerpts. "
                "Do not invent metrics or thresholds. Cite inline as [1], [2], etc., "
                "and finish every bullet or sentence completely."
            ),
            user_prompt=f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {question}",
            max_new_tokens=240,
        )
        res = {"answer": answer, "sources": unique_sources}
        self._qa_cache[cache_key] = res
        return res
