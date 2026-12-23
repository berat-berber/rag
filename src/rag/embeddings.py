import os

from langchain.embeddings import init_embeddings  # pyright: ignore
from langchain_chroma import Chroma
from langchain_core.documents.base import Document


def get_or_create_embeddings(chunks: list[Document], db_path: str = "./data/chroma_db") -> Chroma:
    embedding_model = init_embeddings("openai:text-embedding-3-small")

    # If DB already exists, just load it and skip embedding entirely
    if os.path.exists(db_path) and os.listdir(db_path):
        return Chroma(
            persist_directory=db_path,
            embedding_function=embedding_model,
            collection_name="rag"
        )

    # Otherwise, create the embeddings

    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name="rag",
        persist_directory=db_path
    )
