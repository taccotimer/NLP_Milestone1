import json
import random
import re

from rag.llm import chat

MIN_PASSAGE_WORDS = 80
STORY_HEADINGS = {
    "Introduction", "History", "Biography", "Description", "Events", "Background", "Characteristics",
    "First Age", "Second Age", "Third Age", "Fourth Age", "War of the Ring", "Prelude", "The battle",
    "Aftermath", "Geography", "Early life", "Origin", "Appearance", "Powers & abilities", "Other names",
}

SYSTEM_PROMPT = """You write multiple-choice quiz questions about Tolkien's world.
Use only facts from the given passage. The question must make sense without seeing the passage, so never mention "the passage".
Return only JSON in exactly this format:
{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0}
"answer" is the index of the correct option. Exactly one option is correct, the other three are plausible but wrong."""


def is_good_passage(chunk):
    return (
        chunk["canon"]
        and chunk["heading"] in STORY_HEADINGS
        and "(disambiguation)" not in chunk["title"]
        and len(chunk["text"].split()) >= MIN_PASSAGE_WORDS
    )


def pick_passage(retriever, topic=None):
    if topic:
        candidates = [hit for hit in retriever.search(topic, k=10) if is_good_passage(hit)]
        if candidates:
            return random.choice(candidates)
    while True:
        chunk = random.choice(retriever.chunks)
        if is_good_passage(chunk):
            return chunk


def parse_quiz(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        quiz = json.loads(match.group())
        correct = quiz["options"][quiz["answer"]]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    if "passage" in quiz["question"].lower():
        return None
    options = list(quiz["options"])
    random.shuffle(options)
    return {"question": quiz["question"], "options": options, "answer": options.index(correct)}


def make_quiz(retriever, topic=None, attempts=5):
    for _ in range(attempts):
        passage = pick_passage(retriever, topic)
        quiz = parse_quiz(chat(SYSTEM_PROMPT, f"Passage from '{passage['title']}':\n{passage['text']}", temperature=0.7))
        if quiz:
            source = {"title": passage["title"], "heading": passage["heading"], "url": passage["url"], "snippet": passage["text"]}
            return {**quiz, "source": source}
    raise ValueError("The model did not return a valid quiz question.")
