import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

CHUNK_WORDS = 200
OVERLAP_WORDS = 40


def source_files():
    return sorted(path for path in RAW_DIR.glob("*.jsonl") if "_" not in path.stem)


def load_articles():
    for path in source_files():
        with open(path, encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)


def split_words(text):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, max(len(words) - OVERLAP_WORDS, 1), step):
        yield " ".join(words[start:start + CHUNK_WORDS])


def make_chunks():
    chunks = []
    for article in load_articles():
        for section in article["sections"]:
            for piece in split_words(section["text"]):
                if not piece:
                    continue
                chunks.append({
                    "id": len(chunks),
                    "source": article["source"],
                    "title": article["title"],
                    "heading": section["heading"],
                    "url": section["url"],
                    "canon": not article["real_world"] and not article["non_canon"],
                    "text": piece,
                })
    return chunks


def chunk_header(chunk):
    if chunk["heading"]:
        return f"{chunk['title']} - {chunk['heading']}"
    return chunk["title"]


def searchable_text(chunk):
    return f"{chunk_header(chunk)}\n{chunk['text']}"
