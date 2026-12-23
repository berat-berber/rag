
from langchain_core.documents.base import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(docs: list[Document]) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(docs)
