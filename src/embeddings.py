from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(model_name: str = "BAAI/bge-base-en-v1.5") -> HuggingFaceEmbeddings:
    """Loads a local HuggingFace embedding model suited for scientific retrieval."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )
