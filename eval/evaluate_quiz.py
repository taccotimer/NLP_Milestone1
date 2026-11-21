import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.llm import MODEL
from rag.qa import ask
from rag.quiz import make_quiz
from rag.retriever import Retriever

OUTPUT_DIR = ROOT / "eval" / "outputs" / MODEL.replace(":", "-").replace("/", "-")


LETTERS = "ABCD"


def check_quiz(retriever, quiz):
    options = " ".join(f"{letter}) {option}" for letter, option in zip(LETTERS, quiz["options"]))
    question = f"{quiz['question']} {options} Start your answer with the letter of the correct option."
    result = ask(retriever, question)
    if result["refused"]:
        return "refused", result

    match = re.search(r"\b([ABCD])\)", result["answer"]) or re.match(r"\W*([ABCD])\b", result["answer"])
    if not match:
        return "unclear", result
    if match.group(1) == LETTERS[quiz["answer"]]:
        return "agree", result
    return "disagree", result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    retriever = Retriever()
    rows = []
    for _ in range(args.n):
        try:
            quiz = make_quiz(retriever)
        except ValueError:
            print("skipped  no valid quiz question")
            continue
        verdict, result = check_quiz(retriever, quiz)
        rows.append({
            "question": quiz["question"],
            "options": quiz["options"],
            "quiz_answer": quiz["options"][quiz["answer"]],
            "quiz_source": quiz["source"]["title"],
            "rag_answer": result["answer"],
            "rag_sources": [c["title"] for c in result["citations"]],
            "verdict": verdict,
        })
        print(verdict.ljust(8), quiz["question"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "quiz.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = Counter(row["verdict"] for row in rows)
    print({verdict: round(counts[verdict] / len(rows), 3) for verdict in ["agree", "disagree", "unclear", "refused"]})


if __name__ == "__main__":
    main()
