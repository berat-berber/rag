from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.passthrough import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Load PDF
loader = PyMuPDFLoader(file_path="corpus/CELEX_32022R2554_EN_TXT.pdf")
pdfs = loader.load()

# Split pdfs into documents
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

chunks = splitter.split_documents(pdfs)

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = Chroma.from_documents(
documents=chunks,
embedding=embedding_model,
collection_name="rag")

retriever = vector_store.as_retriever(search_type="similarity", kwargs={"k":5})

llm = ChatOpenAI(model="gpt-5.4",temperature=0.3)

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
