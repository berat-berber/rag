from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents.base import Document


def load_docs(corpus_dir_path: str) -> list[Document]:
    """Loads every type of file into documents from a specified directory"""

    loader = DirectoryLoader(
        path=corpus_dir_path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader # pyright: ignore[reportArgumentType]
    )

    return loader.load()
