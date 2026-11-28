from typing import Literal

import uvicorn
import csv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field
from starlette.staticfiles import StaticFiles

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

class Score(BaseModel):
    name: str
    score: int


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

@app.get("/leaderboard")
def leaderboard_endpoint():
    entries = []
    try:
        with open("static/leaderboard.csv", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2:
                    entries.append({"name": row[0], "score": int(row[1])})
    except FileNotFoundError:
        pass
    entries.sort(key= lambda x: x["score"], reverse=True)
    return entries

@app.post("/save")
def save_endpoint(entry: Score):
    name = entry.name.replace("\n", " ").replace("\r", " ").replace(",", " ").strip()[:30]
    with open("static/leaderboard.csv", "a", newline="", encoding="utf-8") as f:
        csvwriter = csv.writer(f).writerow([name, entry.score])
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
