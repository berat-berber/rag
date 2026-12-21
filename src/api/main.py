from fastapi import FastAPI

from rag.main import chat

api = FastAPI()

@api.post("/api/chat")
def query(query: str) -> str:
    return chat(query)
