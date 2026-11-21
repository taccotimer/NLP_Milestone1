import re

from rag.corpus import chunk_header
from rag.llm import chat

MIN_SIMILARITY = 0.65
REFUSAL = "I could not find the answer in the Lord of the Rings wiki."

SYSTEM_PROMPT = f"""You answer questions about Tolkien's world using only the numbered passages from the Lord of the Rings wiki.
Rules:
- Use only facts stated in the passages, never your own knowledge.
- End every sentence with the number of the passage it comes from, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: {REFUSAL}
- If the passages say the answer is unknown, also reply exactly: {REFUSAL}
- Answer in one to three short sentences."""


def format_passages(hits):
    return "\n\n".join(f"[{n}] {chunk_header(hit)}\n{hit['text']}" for n, hit in enumerate(hits, 1))


def cited_numbers(answer, passage_count):
    numbers = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(n for n in numbers if 1 <= n <= passage_count)


def source_of(hit):
    return {"title": hit["title"], "heading": hit["heading"], "url": hit["url"], "score": round(hit["score"], 4)}


def ask(retriever, question, k=5, method="rerank"):
    hits = retriever.search(question, k, method)
    if retriever.best_similarity(question) < MIN_SIMILARITY:
        answer = REFUSAL
    else:
        prompt = f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}"
        answer = chat(SYSTEM_PROMPT, prompt)
    numbers = cited_numbers(answer, len(hits))
    refused = REFUSAL in answer or not numbers

    return {
        "question": question,
        "answer": REFUSAL if refused else answer,
        "refused": refused,
        "citations": [] if refused else [
            {"id": n, **source_of(hits[n - 1]), "snippet": hits[n - 1]["text"]} for n in numbers
        ],
        "retrieved": [source_of(hit) for hit in hits],
    }
