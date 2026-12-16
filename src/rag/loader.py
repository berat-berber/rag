from langchain_community.document_loaders import DirectoryLoader
from langchain_core.documents.base import Document
from langchain_docling import DoclingLoader


def load_docs(corpus_dir_path: str) -> list[Document]:
    """Loads every type of file into documents from a specified directory"""

    loader = DirectoryLoader(
        path=corpus_dir_path,
        glob="**/*.pdf",
        loader_cls=DoclingLoader # pyright: ignore[reportArgumentType]
    )

    return loader.load()
