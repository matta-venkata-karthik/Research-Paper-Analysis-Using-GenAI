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

    def ingest_paper(self, pdf_path: str | Path, generate_summary: bool = False) -> Dict:
        """Parses, chunks, embeds, and extracts references; optionally summarizes."""
        parsed = parse_research_paper(pdf_path)
        chunks = create_section_chunks(parsed)
        self.vector_store.add_documents(chunks)

        if parsed["paper_id"] not in self.ingested_paper_ids:
            self.ingested_paper_ids.append(parsed["paper_id"])

        summary = (
            summarize_paper(parsed)
            if generate_summary
            else {
                "structured_summary": "Summary not generated yet—open the Summaries tab to generate.",
                "abstract_excerpt": parsed.get("sections", {}).get("abstract", "")[:400],
            }
        )
        references = extract_references(parsed)

        return {
            "paper_id": parsed["paper_id"],
            "title": parsed["title"],
            "num_pages": parsed["num_pages"],
            "content_hash": parsed.get("content_hash", ""),
            "methodology_type": parsed.get("methodology_type", "General / Exploratory"),
            "tables": parsed.get("tables", []),
            "equations": parsed.get("equations", []),
            "figures": parsed.get("figures", {"total_images": 0, "by_page": []}),
            "summary": summary,
            "references": references,
        }

    def answer_question(
        self, question: str, paper_ids: Optional[List[str]] = None, k: int = 5
    ) -> Dict:
        """Answers a user query using hybrid search with section and page citations."""
        target_ids = paper_ids if paper_ids else self.ingested_paper_ids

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
            return {
                "answer": "No relevant context found in the uploaded papers.",
                "sources": [],
            }

        context_blocks: List[str] = []
        sources: List[str] = []
        for idx, doc in enumerate(retrieved_docs, start=1):
            page_num = doc.metadata.get("page", 1)
            tag = (
                f"[{idx}] {doc.metadata['title']} "
                f"(Section: {doc.metadata['section']}, p. {page_num})"
            )
            context_blocks.append(f"{tag}\n{doc.page_content[:600]}")
            sources.append(tag)

        answer = generate_local_response(
            system_prompt=(
                "Answer the user's question using ONLY the provided excerpts. "
                "Cite sources inline using [1], [2], etc., including page numbers where helpful. "
                "If the answer is not contained in the excerpts, explicitly say so."
            ),
            user_prompt=f"Context:\n{chr(10).join(context_blocks)}\n\nQuestion: {question}",
            max_new_tokens=300,
        )

        return {
            "answer": answer,
            "sources": list(dict.fromkeys(sources)),
        }
