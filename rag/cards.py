"""EXPERIMENTAL character cards: the language model fills in a fact card from retrieved passages.

The passages are chosen with the same models as question answering (dense
search, then the cross-encoder reranker), but only among the chunks of the
character's own article (both wikis), so facts about other pages cannot mix in:
one question per group of fields, e.g. "Who were the parents of Samwise Gamgee?",
and the best passage for each.

Every fact is checked against the passages: it is kept only if most of its words
appear in one of them, and that passage is shown as its source. Facts the model
made up (or took from its own knowledge) are dropped.
"""

import json
import re

import numpy as np

from rag.corpus import chunk_header, searchable_text
from rag.llm import chat
from rag.quiz import title_key
from rag.retriever import QUERY_PREFIX

FIELDS = ["Other names", "Race", "Born", "Died", "Parents", "Spouse", "Children", "Titles", "Home"]
QUESTIONS = [
    "Who is {name}?",
    "When was {name} born and when did {name} die?",
    "Who were the parents of {name}?",
    "Who did {name} marry, and who were the children of {name}?",
    "What titles and other names did {name} have?",
    "What race was {name} and where did {name} live?",
]
DENSE_CANDIDATES = 10  # per question, the article's 10 most similar chunks go to the reranker
SKIP_HEADINGS = re.compile(r"season|episode|adaptation|portrayal|behind the scenes|real world|popular culture|video game|trivia", re.I)
MIN_WORD_MATCH = 0.7

PROMPT = f"""You fill in a short character card about Tolkien's world using only the given passages.
Some passages may be about other characters: use only facts about the character named.
Return only one JSON object with a "Summary" (one sentence on who this is) and any of these keys: {", ".join(FIELDS)}.
Leave a key out if the passages do not state it. Each value is a short string copied from the passages.
Example: {{"Summary": "Bilbo Baggins was a hobbit of the Shire who found the One Ring.", "Race": "Hobbit", "Home": "Bag End"}}"""


def content_words(text):
    return [word for word in re.findall(r"\w+", text.casefold()) if len(word) > 2]


def supporting_passage(value, passages):
    """Number of the first passage that contains most words of the value, or None."""
    words = content_words(value)
    for number, passage in enumerate(passages, 1):
        # Compare whole words, not substrings: "elf" in the raw text would also match
        # "himself"/"herself", so "Race: Elf" would pass for almost any passage.
        passage_words = set(content_words(passage["text"]))
        if not words or sum(word in passage_words for word in words) / len(words) >= MIN_WORD_MATCH:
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

    def choose_passages(self, key, name):
        """Dense search + rerank as in question answering, but only over this article's chunks."""
        chunks = self.retriever.chunks
        ids = [i for i in self.by_title[key] if not SKIP_HEADINGS.search(chunks[i]["heading"])] or self.by_title[key]
        questions = [question.format(name=name) for question in QUESTIONS]
        vectors = self.retriever.model.encode([QUERY_PREFIX + q for q in questions], normalize_embeddings=True)
        similarity = vectors @ self.retriever.embeddings[ids].T  # questions x article chunks
        candidates = [[ids[j] for j in np.argsort(-row)[:DENSE_CANDIDATES]] for row in similarity]
        pairs = [(q, searchable_text(chunks[i])) for q, row in zip(questions, candidates) for i in row]
        scores = iter(self.retriever.reranker.predict(pairs))  # one reranker pass for all questions
        chosen = {}
        for row in candidates:
            row_scores = [next(scores) for _ in row]
            best = row[int(np.argmax(row_scores))]
            chosen.setdefault(best, chunks[best])  # several questions may find the same passage
        return list(chosen.values())

    def card(self, name):
        key = self.find_article(name)
        if key in self.cache:
            return self.cache[key]
        article = [self.retriever.chunks[i] for i in self.by_title[key]]
        main = next((chunk for chunk in article if chunk["heading"] == "Introduction"), article[0])
        passages = self.choose_passages(key, main["title"])
        prompt = f"Character: {main['title']}\n\nPassages:\n\n" + "\n\n".join(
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

        result = {
            "title": main["title"],
            "url": main["url"].split("#")[0],
            "summary": str(raw.get("Summary") or "").strip() or passages[0]["text"].split(". ")[0] + ".",
            "facts": facts,
            "dropped": dropped,
            "sources": [{"id": n, "title": p["title"], "heading": p["heading"], "url": p["url"]}
                        for n, p in enumerate(passages, 1)],
        }
        self.cache[key] = result
        return result
