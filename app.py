from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from rag.qa import ask
from rag.quiz import make_quiz
from rag.retriever import Retriever

Method = Literal["bm25", "dense", "hybrid", "rerank"]

app = FastAPI(title="Lord of the Rings RAG")
retriever = Retriever()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, examples=["Who forged the One Ring?"])
    k: int = Field(default=5, ge=1, le=10)
    method: Method = "rerank"


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(retriever.chunks)}


@app.get("/search")
def search_endpoint(q: str, k: int = 5, method: Method = "rerank"):
    return retriever.search(q, k, method)


@app.post("/ask")
def ask_endpoint(request: AskRequest):
    try:
        return ask(retriever, request.question, request.k, request.method)
    except OpenAIError as error:
        raise HTTPException(status_code=503, detail=f"Language model not reachable: {error}")


@app.get("/quiz")
def quiz_endpoint(topic: str | None = None):
    try:
        return make_quiz(retriever, topic)
    except OpenAIError as error:
        raise HTTPException(status_code=503, detail=f"Language model not reachable: {error}")
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
