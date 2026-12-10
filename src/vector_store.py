from typing import Dict, List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.embeddings import get_embedding_model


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

    def search(
        self,
        query: str,
        k: int = 5,
        paper_ids: Optional[List[str]] = None,
        section: Optional[str] = None,
    ) -> List[Document]:
        filters = []
        if paper_ids:
            filters.append({"paper_id": {"$in": paper_ids}})
        if section:
            filters.append({"section": section})

        where_clause: Optional[Dict] = None
        if len(filters) == 1:
            where_clause = filters[0]
        elif len(filters) > 1:
            where_clause = {"$and": filters}

        return self.db.similarity_search(query, k=k, filter=where_clause)

    def search_balanced_across_papers(
        self,
        query: str,
        paper_ids: List[str],
        k_per_paper: int = 2,
        section: Optional[str] = None,
    ) -> List[Document]:
        """Retrieves top-k chunks per paper so multi-paper comparisons represent every document."""
        balanced_docs: List[Document] = []
        for pid in paper_ids:
            docs = self.search(
                query=query, k=k_per_paper, paper_ids=[pid], section=section
            )
            balanced_docs.extend(docs)
        return balanced_docs
