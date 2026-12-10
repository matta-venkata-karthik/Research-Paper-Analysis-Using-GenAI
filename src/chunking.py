from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.text_cleaner import clean_academic_text


def create_section_chunks(
    parsed_paper: Dict, chunk_size: int = 1000, chunk_overlap: int = 150
) -> List[Document]:
    """Splits parsed paper sections into metadata-tagged LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", " ", ""],
    )

    documents: List[Document] = []
    for section_name, raw_text in parsed_paper["sections"].items():
        if section_name == "references":
            continue

        cleaned_text = clean_academic_text(raw_text)
        chunks = splitter.split_text(cleaned_text)

        for idx, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "paper_id": parsed_paper["paper_id"],
                        "title": parsed_paper["title"],
                        "section": section_name,
                        "chunk_index": idx,
                    },
                )
            )

    return documents
