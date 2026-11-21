import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.llm import MODEL
from rag.qa import ask
from rag.retriever import Retriever

QUESTIONS_FILE = ROOT / "eval" / "questions.jsonl"
OUTPUT_DIR = ROOT / "eval" / "outputs" / MODEL.replace(":", "-").replace("/", "-")
METHODS = ["bm25", "dense", "hybrid", "rerank"]


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def retrieval_hit_rate(retriever, questions, method, k):
    answerable = [q for q in questions if q["answerable"]]
    found = 0
    for q in answerable:
        titles = {hit["title"] for hit in retriever.search(q["question"], k, method)}
        found += bool(titles & set(q["source_titles"]))
    return found / len(answerable)


def run_answers(retriever, questions, method, k):
    rows = []
    for q in questions:
        start = time.perf_counter()
        result = ask(retriever, q["question"], k, method)
        rows.append({
            **q,
            "prediction": result["answer"],
            "refused": result["refused"],
            "cited_titles": [c["title"] for c in result["citations"]],
            "seconds": round(time.perf_counter() - start, 2),
        })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / f"{method}.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def is_correct(row):
    keywords = row.get("keywords", [row["answer"]])
    return not row["refused"] and any(word.lower() in row["prediction"].lower() for word in keywords)


def answer_metrics(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "refusal_rate_unanswerable": sum(r["refused"] for r in unanswerable) / len(unanswerable),
        "false_refusal_rate_answerable": sum(r["refused"] for r in answerable) / len(answerable),
        "answer_correct": sum(is_correct(r) for r in answerable) / len(answerable),
        "cites_gold_page": sum(bool(set(r["source_titles"]) & set(r["cited_titles"])) for r in answerable) / len(answerable),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--llm", action="store_true", help="also generate answers and measure refusals")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()

    questions = load_questions()
    retriever = Retriever()
    print(f"{len(questions)} questions, {sum(q['answerable'] for q in questions)} answerable\n")

    results = {}
    for method in args.methods:
        results[method] = {f"hit@{args.k}": retrieval_hit_rate(retriever, questions, method, args.k)}
        if args.llm:
            results[method].update(answer_metrics(run_answers(retriever, questions, method, args.k)))
        print(method, {name: round(value, 3) for name, value in results[method].items()})

    if args.llm:
        with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2)
    with open(ROOT / "eval" / "results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
