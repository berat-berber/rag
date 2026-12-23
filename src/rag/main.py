from dotenv import load_dotenv
from langchain.chat_models import init_chat_model  #pyright: ignore
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.passthrough import RunnablePassthrough
from langsmith import traceable

from rag.embeddings import get_or_create_embeddings
from rag.loader import load_docs
from rag.splitter import create_chunks

load_dotenv()

@traceable(name="rag_chain") #pyright ignore
def chat(query: str) -> str:

    docs = load_docs(corpus_dir_path="corpus")

    chunks = create_chunks(docs)

    vector_store = get_or_create_embeddings(chunks)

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
