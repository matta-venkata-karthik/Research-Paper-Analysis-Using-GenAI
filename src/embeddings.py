import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings


@st.cache_resource
def get_embedding_model(
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> HuggingFaceEmbeddings:
    """Loads and caches a local HuggingFace embedding model for CPU retrieval."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
