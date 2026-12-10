from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.text_cleaner import clean_academic_text


def create_section_chunks(
    parsed_paper: Dict, chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Document]:
    """Splits parsed paper sections into metadata-tagged LangChain Documents with page info."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", " ", ""],
    )

    documents: List[Document] = []
    section_pages = parsed_paper.get("section_pages", {})
    methodology = parsed_paper.get("methodology_type", "General / Exploratory")
    content_hash = parsed_paper.get("content_hash", "")

    for section_name, raw_text in parsed_paper.get("sections", {}).items():
        if section_name == "references":
            continue

        cleaned_text = clean_academic_text(raw_text)
        if not cleaned_text.strip():
            continue

        page_list = section_pages.get(section_name, [])
        default_page = page_list[0] if page_list else 1
        last_page = page_list[-1] if page_list else default_page

        chunks = splitter.split_text(cleaned_text)
        total_chunks = max(len(chunks), 1)

        for idx, chunk in enumerate(chunks):
            ratio = idx / total_chunks
            estimated_page = int(round(default_page + ratio * max(last_page - default_page, 0)))

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "paper_id": parsed_paper["paper_id"],
                        "title": parsed_paper["title"],
                        "section": section_name,
                        "page": max(1, estimated_page),
                        "methodology_type": methodology,
                        "content_hash": content_hash,
                        "chunk_index": idx,
                    },
                )
            )

    return documents
