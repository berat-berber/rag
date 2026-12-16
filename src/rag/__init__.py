from dotenv import load_dotenv
from langchain.chat_models import init_chat_model  #pyright: ignore
from langchain.embeddings import init_embeddings  #pyright: ignore
from langchain_chroma import Chroma
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.passthrough import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.loader import load_docs

load_dotenv()

docs = load_docs(corpus_dir_path="corpus")

# Split docs into documents
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

embedding_model = init_embeddings("openai:text-embedding-3-small")

vector_store = Chroma.from_documents(
documents=chunks,
embedding=embedding_model,
collection_name="rag")

retriever = vector_store.as_retriever(search_type="similarity")

llm = init_chat_model("openai:gpt-5.4")

prompt = ChatPromptTemplate.from_template(
    """
    Answer any user question based on this context: {context}
    User Question: {question}
    Answer:
    """
)

rag_chain = (
    {"context": retriever, "question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("how to achieve a high level of digital operational resilience?")

print(answer)
