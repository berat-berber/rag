from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()

llm = ChatNVIDIA(model="moonshotai/kimi-k3.1-pro")
response = llm.invoke("is this working?")
print(response)
