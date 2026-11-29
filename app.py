from typing import Literal

import csv
import threading

import uvicorn
from fastapi import FastAPI, HTTPException, Query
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
LEADERBOARD = "static/leaderboard.csv"
leaderboard_lock = threading.Lock()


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
def quiz_endpoint(topic: str | None = None, exclude: list[str] = Query(default=[])):
    try:
        return make_quiz(retriever, topic, exclude=exclude[-50:])
    except OpenAIError as error:
        raise HTTPException(status_code=503, detail=f"Language model not reachable: {error}")
    except ValueError as error:
        raise HTTPException(status_code=502, detail=str(error))

def read_leaderboard():
    """Best score per name."""
    best = {}
    try:
        with open(LEADERBOARD, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[1].strip().isdigit():
                    name = row[0].strip()
                    best[name] = max(best.get(name, 0), int(row[1]))
    except FileNotFoundError:
        pass
    return best


@app.get("/leaderboard")
def leaderboard_endpoint():
    with leaderboard_lock:
        best = read_leaderboard()
    entries = [{"name": name, "score": score} for name, score in best.items()]
    entries.sort(key=lambda x: x["score"], reverse=True)
    return entries


@app.post("/save")
def save_endpoint(entry: Score):
    """Called after every correct answer with the current streak; keeps each player's best."""
    name = " ".join(entry.name.replace(",", " ").split())[:30] or "Anonymous"
    with leaderboard_lock:
        best = read_leaderboard()
        if entry.score <= best.get(name, 0):
            return {"status": "ok", "best": best.get(name, 0)}
        best[name] = entry.score
        with open(LEADERBOARD, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(best.items())
    return {"status": "ok", "best": entry.score}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
