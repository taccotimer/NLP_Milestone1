"""EXPERIMENTAL character cards: the language model fills in a fact card from an article's passages.

Every fact is checked against the passages: it is kept only if most of its words
appear in one of them, and that passage is shown as its source. Facts the model
made up (or took from its own knowledge) are dropped.
"""

import json
import re

from rag.corpus import chunk_header
from rag.llm import chat
from rag.quiz import title_key

FIELDS = ["Other names", "Race", "Born", "Died", "Parents", "Spouse", "Children", "Titles", "Home"]
MAX_PASSAGES = 4
MIN_WORD_MATCH = 0.7
HEADING_ORDER = {"Key facts": 0, "Introduction": 1}

PROMPT = f"""You fill in a short character card about Tolkien's world using only the given passages.
Return only one JSON object with a "Summary" (one sentence on who this is) and any of these keys: {", ".join(FIELDS)}.
Leave a key out if the passages do not state it. Each value is a short string copied from the passages.
Example: {{"Summary": "Bilbo Baggins was a hobbit of the Shire who found the One Ring.", "Race": "Hobbit", "Home": "Bag End"}}"""


def content_words(text):
    return [word for word in re.findall(r"\w+", text.casefold()) if len(word) > 2]


def supporting_passage(value, passages):
    """Number of the first passage that contains most words of the value, or None."""
    words = content_words(value)
    for number, passage in enumerate(passages, 1):
        text = passage["text"].casefold()
        if not words or sum(word in text for word in words) / len(words) >= MIN_WORD_MATCH:
            return number
    return None


def parse_card(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        card = json.loads(match.group()) if match else None
    except ValueError:
        return None
    return card if isinstance(card, dict) else None


class CardMaker:
    def __init__(self, retriever):
        self.retriever = retriever
        self.cache = {}
        self.by_title = {}
        for i, chunk in enumerate(retriever.chunks):
            if chunk["canon"]:
                self.by_title.setdefault(title_key(chunk["title"]), []).append(i)

    def find_article(self, name):
        """Exact title (either wiki), else the best search hit whose title contains the name."""
        key = title_key(name)
        if key in self.by_title:
            return key
        hits = [hit for hit in self.retriever.search(name, k=10, method="dense") if hit["canon"]]
        for hit in hits:
            if key in title_key(hit["title"]):
                return title_key(hit["title"])
        if hits:
            return title_key(hits[0]["title"])
        raise LookupError(f"No article found for {name!r}.")

    def card(self, name):
        key = self.find_article(name)
        if key in self.cache:
            return self.cache[key]
        chunks = [self.retriever.chunks[i] for i in self.by_title[key]]
        chunks.sort(key=lambda chunk: (HEADING_ORDER.get(chunk["heading"], 2), chunk["id"]))
        passages = chunks[:MAX_PASSAGES]
        prompt = f"Character: {passages[0]['title']}\n\nPassages:\n\n" + "\n\n".join(
            f"[{n}] {chunk_header(p)}\n{p['text']}" for n, p in enumerate(passages, 1)
        )
        for _ in range(2):  # one retry if the JSON is broken
            raw = parse_card(chat(PROMPT, prompt, max_tokens=300))
            if raw is not None:
                break
        else:
            raise ValueError("The model did not return a valid card.")

        facts, dropped = [], 0
        for label in FIELDS:
            value = raw.get(label)
            if isinstance(value, list):
                value = "; ".join(map(str, value))
            if not value or not isinstance(value, str):
                continue
            number = supporting_passage(value, passages)
            if number is None:
                dropped += 1
            else:
                facts.append({"label": label, "value": value.strip(), "source": number})

        main = next((p for p in passages if p["heading"] == "Introduction"), passages[0])
        result = {
            "title": main["title"],
            "url": main["url"].split("#")[0],
            "summary": str(raw.get("Summary") or "").strip() or main["text"].split(". ")[0] + ".",
            "facts": facts,
            "dropped": dropped,
            "sources": [{"id": n, "title": p["title"], "heading": p["heading"], "url": p["url"]}
                        for n, p in enumerate(passages, 1)],
        }
        self.cache[key] = result
        return result
