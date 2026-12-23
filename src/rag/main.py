from dotenv import load_dotenv
from langchain.chat_models import init_chat_model  #pyright: ignore
from langchain.embeddings import init_embeddings  #pyright: ignore
from langchain_chroma import Chroma
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.passthrough import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from rag.loader import load_docs

load_dotenv()

@traceable(name="rag_chain") #pyright ignore
def chat(query: str) -> str:

    # Load documents
    docs = load_docs(corpus_dir_path="corpus")

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)


    embedding_model = init_embeddings("openai:text-embedding-3-small")


    vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="rag")

    vector_retriever = vector_store.as_retriever(search_type="similarity")

    keyword_retriever = BM25Retriever.from_documents(documents=chunks, k=4)

    ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    weights=[0.5,0.5]
    )

    llm = init_chat_model("qwen3.5:4b", model_provider="ollama", temperature=0.2)

    prompt = ChatPromptTemplate.from_template(
    """
    Answer any user question based on this context: {context}
    User Question: {question}
    Answer:
    """
    )

    rag_chain = (
    {"context": ensemble_retriever, "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
    )

    answer = rag_chain.invoke(query)

    return answer
