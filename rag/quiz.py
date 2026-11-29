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


def title_key(title):
    """Same subject on both wikis: "The One Ring" and "One Ring" share a key."""
    key = title.casefold().strip()
    return key[4:] if key.startswith("the ") else key


def pick_passage(retriever, topic=None, exclude=frozenset(), rng=random):
    def fresh(chunk):
        return is_good_passage(chunk) and title_key(chunk["title"]) not in exclude

    if topic:
        candidates = [hit for hit in retriever.search(topic, k=30) if fresh(hit)]
        if candidates:
            return rng.choice(candidates)
    for _ in range(100_000):
        chunk = rng.choice(retriever.chunks)
        if fresh(chunk):
            return chunk
    raise ValueError("No new quiz passage found.")


def parse_quiz(text, rng=random):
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
    if len(set(quiz["options"])) != len(quiz["options"]):  # identical options: only one would count as right
        return None
    options = list(quiz["options"])
    rng.shuffle(options)
    return {"question": quiz["question"], "options": options, "answer": options.index(correct)}


def make_quiz(retriever, topic=None, attempts=5, exclude=(), rng=random):
    """exclude: titles already asked in this session, so subjects do not repeat."""
    exclude = {title_key(title) for title in exclude}
    for _ in range(attempts):
        passage = pick_passage(retriever, topic, exclude, rng)
        quiz = parse_quiz(chat(SYSTEM_PROMPT, f"Passage from '{passage['title']}':\n{passage['text']}", temperature=0.7), rng)
        if quiz:
            source = {"title": passage["title"], "heading": passage["heading"], "url": passage["url"], "snippet": passage["text"]}
            return {**quiz, "source": source}
    raise ValueError("The model did not return a valid quiz question.")


def daily_quiz(retriever, day, count=10):
    """The same passages for everyone on the same day: the random generator is seeded with the date."""
    rng = random.Random(f"daily-{day}")
    questions = []
    while len(questions) < count:
        questions.append(make_quiz(retriever, exclude=[q["source"]["title"] for q in questions], rng=rng))
    return questions
