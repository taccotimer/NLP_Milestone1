"""EXPERIMENTAL character cards: the language model fills in a fact card from retrieved passages.

How a card is made (CardMaker.card):
1. find the character's article (either wiki),
2. pick its best passages with the same models as question answering (dense
   search, then the cross-encoder reranker), one question per group of fields,
   e.g. "Who were the parents of Samwise Gamgee?". Only the article's own chunks
   are searched, so facts about other pages cannot mix in,
3. let the language model fill in the fields from those passages as JSON,
4. keep only facts whose words appear in one of the passages, and show that
   passage as the source. Facts the model made up (or took from its own
   knowledge) are dropped.
"""

import json
import re

import numpy as np

from rag.corpus import chunk_header, searchable_text
from rag.llm import chat
from rag.quiz import title_key
from rag.retriever import QUERY_PREFIX

# The fields a card can show, in display order.
FIELDS = ["Other names", "Race", "Born", "Died", "Parents", "Spouse", "Children", "Titles", "Home"]

# One search question per group of fields; each finds the passage most likely to contain them.
QUESTIONS = [
    "Who is {name}?",
    "When was {name} born and when did {name} die?",
    "Who were the parents of {name}?",
    "Who did {name} marry, and who were the children of {name}?",
    "What titles and other names did {name} have?",
    "What race was {name} and where did {name} live?",
]
DENSE_CANDIDATES = 10  # per question, the article's 10 most similar chunks go to the reranker

# Sections about films, series and games: not canon, so never used for a card.
SKIP_HEADINGS = re.compile(r"season|episode|adaptation|portrayal|behind the scenes|real world|popular culture|video game|trivia", re.I)

# A fact is kept if at least 70% of its words appear in one passage.
MIN_WORD_MATCH = 0.7

PROMPT = f"""You fill in a short character card about Tolkien's world using only the given passages.
Some passages may be about other characters: use only facts about the character named.
Return only one JSON object with a "Summary" (one sentence on who this is) and any of these keys: {", ".join(FIELDS)}.
Leave a key out if the passages do not state it. Each value is a short string copied from the passages.
Example: {{"Summary": "Bilbo Baggins was a hobbit of the Shire who found the One Ring.", "Race": "Hobbit", "Home": "Bag End"}}"""


def content_words(text):
    """Lower-case words of 3+ letters: "T.A. 2980, the Shire" -> ["2980", "the", "shire"]."""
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
    """The JSON object in the model's reply as a dict, or None if there is no valid one.

    Small models often add text around the JSON ("Sure! {...}"), so the outermost {...} is cut out first.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        card = json.loads(match.group()) if match else None
    except ValueError:
        return None
    return card if isinstance(card, dict) else None


class CardMaker:
    def __init__(self, retriever):
        self.retriever = retriever
        self.cache = {}  # title key -> finished card, so each character is only generated once

        # All canon chunks of each article, from both wikis: "samwise gamgee" -> [chunk ids].
        self.by_title = {}
        for i, chunk in enumerate(retriever.chunks):
            if chunk["canon"]:
                self.by_title.setdefault(title_key(chunk["title"]), []).append(i)

    def find_article(self, name):
        """The title key of the character's article.

        1. an exact title ("Galadriel"),
        2. otherwise a search hit whose title contains the name ("Aragorn" -> "Aragorn II"),
        3. otherwise simply the best search hit ("Sam" -> probably "Samwise Gamgee").
        """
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
        """Pick the best passage of this article for each question in QUESTIONS.

        The same two steps as question answering, but only over this article's chunks:
        1. dense search: the DENSE_CANDIDATES chunks most similar to the question,
        2. rerank: the cross-encoder reads question and chunk together and picks the best one.
        """
        chunks = self.retriever.chunks

        # The article's chunks, without sections about adaptations (films, series, games).
        article_ids = [i for i in self.by_title[key] if not SKIP_HEADINGS.search(chunks[i]["heading"])]
        if not article_ids:
            article_ids = self.by_title[key]
        article_vectors = self.retriever.embeddings[article_ids]

        chosen_ids = []
        for template in QUESTIONS:
            question = template.format(name=name)  # e.g. "Who were the parents of Samwise Gamgee?"

            # 1. Dense search within the article.
            question_vector = self.retriever.model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
            similarity = article_vectors @ question_vector
            most_similar = np.argsort(-similarity)[:DENSE_CANDIDATES]
            candidate_ids = [article_ids[j] for j in most_similar]

            # 2. Rerank the candidates and keep the best one.
            pairs = [(question, searchable_text(chunks[i])) for i in candidate_ids]
            scores = self.retriever.reranker.predict(pairs)
            best_id = candidate_ids[int(np.argmax(scores))]

            if best_id not in chosen_ids:  # several questions may find the same chunk
                chosen_ids.append(best_id)

        return [chunks[i] for i in chosen_ids]

    def ask_model(self, title, passages):
        """The model's card as a dict, e.g. {"Summary": "...", "Race": "Hobbit", ...}.

        The passages are numbered [1], [2], ... like in question answering.
        Broken JSON is retried once, because the model samples a new reply each time.
        """
        numbered = "\n\n".join(f"[{n}] {chunk_header(p)}\n{p['text']}" for n, p in enumerate(passages, 1))
        prompt = f"Character: {title}\n\nPassages:\n\n{numbered}"
        for _ in range(2):
            raw = parse_card(chat(PROMPT, prompt, max_tokens=300))
            if raw is not None:
                return raw
        raise ValueError("The model did not return a valid card.")

    def verified_facts(self, raw, passages):
        """The model's facts that a passage supports, plus how many were dropped.

        Each kept fact gets the number of its supporting passage: {"label", "value", "source"}.
        """
        facts, dropped = [], 0
        for label in FIELDS:
            value = raw.get(label)
            if isinstance(value, list):  # the model sometimes returns ["Elanor", "Frodo", ...]
                value = "; ".join(map(str, value))
            if not value or not isinstance(value, str):  # field left out or not text
                continue
            number = supporting_passage(value, passages)
            if number is None:
                dropped += 1  # not found in any passage: probably made up
            else:
                facts.append({"label": label, "value": value.strip(), "source": number})
        return facts, dropped

    def card(self, name):
        """The finished card for a name typed by the user (see the module docstring for the steps)."""
        # 1. Find the article; reuse the card if it was made before.
        key = self.find_article(name)
        if key in self.cache:
            return self.cache[key]
        article = [self.retriever.chunks[i] for i in self.by_title[key]]
        main = next((chunk for chunk in article if chunk["heading"] == "Introduction"), article[0])

        # 2. Retrieve passages, 3. let the model fill in the card, 4. keep only supported facts.
        passages = self.choose_passages(key, main["title"])
        raw = self.ask_model(main["title"], passages)
        facts, dropped = self.verified_facts(raw, passages)

        # Without a summary from the model, the first sentence of the best passage is used.
        summary = str(raw.get("Summary") or "").strip() or passages[0]["text"].split(". ")[0] + "."
        result = {
            "title": main["title"],
            "url": main["url"].split("#")[0],  # the article itself, not a section
            "summary": summary,
            "facts": facts,
            "dropped": dropped,
            "sources": [{"id": n, "title": p["title"], "heading": p["heading"], "url": p["url"]}
                        for n, p in enumerate(passages, 1)],
        }
        self.cache[key] = result
        return result
