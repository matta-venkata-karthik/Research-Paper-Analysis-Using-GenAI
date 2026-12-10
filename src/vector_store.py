import re
from typing import Dict, List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.embeddings import get_embedding_model


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 2}


class ResearchVectorStore:
    def __init__(self, persist_dir: str = "data/processed/chroma_db"):
        self.embeddings = get_embedding_model()
        self.db = Chroma(
            collection_name="research_papers",
            embedding_function=self.embeddings,
            persist_directory=persist_dir,
        )

    def add_documents(self, documents: List[Document]) -> None:
        if documents:
            self.db.add_documents(documents)

    def _build_where_clause(
        self, paper_ids: Optional[List[str]] = None, section: Optional[str] = None
    ) -> Optional[Dict]:
        filters = []
        if paper_ids:
            filters.append({"paper_id": {"$in": paper_ids}})
        if section:
            filters.append({"section": section})

        if len(filters) == 1:
            return filters[0]
        if len(filters) > 1:
            return {"$and": filters}
        return None

    def search(
        self,
        query: str,
        k: int = 5,
        paper_ids: Optional[List[str]] = None,
        section: Optional[str] = None,
        alpha: float = 0.65,
    ) -> List[Document]:
        """Hybrid search combining dense vector ranking (alpha) and keyword overlap (1 - alpha)."""
        where_clause = self._build_where_clause(paper_ids=paper_ids, section=section)
        candidate_k = max(k * 3, 12)
        candidates = self.db.similarity_search(query, k=candidate_k, filter=where_clause)
        if not candidates:
            return []

        query_terms = _tokenize(query)
        if not query_terms:
            return candidates[:k]

        n = len(candidates)
        scored: List[tuple[float, Document]] = []
        for rank_idx, doc in enumerate(candidates):
            semantic_score = 1.0 - (rank_idx / max(n, 1))
            doc_terms = _tokenize(doc.page_content)
            overlap = len(query_terms & doc_terms) / len(query_terms)
            combined_score = alpha * semantic_score + (1.0 - alpha) * overlap
            scored.append((combined_score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:k]]

    def search_balanced_across_papers(
        self,
        query: str,
        paper_ids: List[str],
        k_per_paper: int = 2,
        section: Optional[str] = None,
    ) -> List[Document]:
        """Retrieves top-k hybrid chunks per paper so multi-paper queries cover every document."""
        balanced_docs: List[Document] = []
        for pid in paper_ids:
            docs = self.search(
                query=query, k=k_per_paper, paper_ids=[pid], section=section
            )
            balanced_docs.extend(docs)
        return balanced_docs
