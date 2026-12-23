from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_core.documents.base import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.passthrough import RunnablePassthrough
from langsmith import traceable

from rag.embeddings import get_or_create_embeddings
from rag.loader import load_docs
from rag.splitter import create_chunks

load_dotenv()

@traceable(name="rag_chain")
def chat(query: str) -> str:

    docs = load_docs(corpus_dir_path="corpus")

    chunks = create_chunks(docs)

    vector_store = get_or_create_embeddings(chunks)

    vector_retriever = vector_store.as_retriever(search_type="similarity")

    keyword_retriever = BM25Retriever.from_documents(documents=chunks)

    ensemble_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    weights=[0.5,0.5]
    )

    def format_context(docs: list[Document]) -> str:
        if not docs:
            return ""

        return "\n\n".join(f"[{i+1}] {doc.page_content}" for i, doc in enumerate(docs))


    llm = init_chat_model("gpt-4o", model_provider="openai", temperature=0.2)

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=
        """
        You are a precise, grounded AI assistant. Your sole purpose is to answer questions using ONLY the provided context blocks below.

        RULES:
        1. Answer exclusively from the numbered context blocks. Do not use outside knowledge, training data, or assumptions.
        2. Cite every factual claim with bracketed references (e.g., [1], [2]). You may combine multiple citations if needed (e.g., [1, 3]).
        3. If the context does not contain sufficient information to fully answer the question, explicitly state: "The provided context does not contain enough information to answer this question." Do NOT attempt to fill gaps.
        4. Follow rule 3 but don't leave the user in total blank and provide a little summary of the context you are given.
        5. Never fabricate, infer, or extrapolate beyond what is explicitly stated in the context.
        6. Keep responses concise and directly relevant to the query.

        CONTEXT BLOCKS:
        {context}
        """
        ),
        HumanMessagePromptTemplate.from_template("{question}")
    ])


    rag_chain = (
    {
        "context": ensemble_retriever | RunnableLambda(format_context),
        "question":RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
    )

    answer = rag_chain.invoke(query)

    return answer
