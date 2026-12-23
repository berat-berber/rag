from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
)
from langchain_core.documents.base import Document


def load_docs(corpus_dir_path: str) -> list[Document]:
    loaders = [
        DirectoryLoader(corpus_dir_path, glob="**/*.pdf", loader_cls=PyPDFLoader), #pyright: ignore
        DirectoryLoader(corpus_dir_path, glob="**/*.docx", loader_cls=Docx2txtLoader), #pyright: ignore
        DirectoryLoader(corpus_dir_path, glob="**/*.html", loader_cls=BSHTMLLoader),
        DirectoryLoader(corpus_dir_path, glob="**/*.csv", loader_cls=CSVLoader),
    ]

    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    return docs
