from langchain_community.document_loaders import PyMuPDFLoader

# Load PDF
loader = PyMuPDFLoader(file_path="corpus/CELEX_32022R2554_EN_TXT.pdf")
documents = loader.load()

print(len(documents))

for doc in documents:
    print(doc.metadata)
