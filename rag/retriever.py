import json

import bm25s
import numpy as np
import Stemmer
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag.corpus import ROOT, make_chunks, searchable_text

INDEX_DIR = ROOT / "data" / "index"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60 # Reciprocal Rank Fusion Smoothing Parameter
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 30

stemmer = Stemmer.Stemmer("english")


def build_index():
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = make_chunks()
    texts = [searchable_text(chunk) for chunk in chunks]

    with open(INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer))
    bm25.save(INDEX_DIR / "bm25")

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(INDEX_DIR / "embeddings.npy", embeddings.astype(np.float32))
    return len(chunks)


class Retriever:
    def __init__(self):
        with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as file:
            self.chunks = [json.loads(line) for line in file]
        self.bm25 = bm25s.BM25.load(INDEX_DIR / "bm25")
        self.embeddings = np.load(INDEX_DIR / "embeddings.npy")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)

    def search_bm25(self, query, k):
        tokens = bm25s.tokenize(query, stopwords="en", stemmer=stemmer, show_progress=False)
        ids, scores = self.bm25.retrieve(tokens, k=k, show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def dense_scores(self, query):
        vector = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
        return self.embeddings @ vector

    def best_similarity(self, query):
        return float(self.dense_scores(query).max())

    def search_dense(self, query, k):
        scores = self.dense_scores(query)
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def search_hybrid(self, query, k):
        fused = {}
        for ranking in (self.search_bm25(query, 50), self.search_dense(query, 50)):
            for rank, (i, _) in enumerate(ranking):
                fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
        top = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return top

    def search_rerank(self, query, k):
        candidates = [i for i, _ in self.search_dense(query, RERANK_CANDIDATES)]
        pairs = [(query, searchable_text(self.chunks[i])) for i in candidates]
        scores = self.reranker.predict(pairs)
        top = np.argsort(-scores)[:k]
        return [(candidates[j], float(scores[j])) for j in top]

    def search(self, query, k=5, method="dense"):
        search_function = {
            "bm25": self.search_bm25,
            "dense": self.search_dense,
            "hybrid": self.search_hybrid,
            "rerank": self.search_rerank,
        }[method]
        return [{**self.chunks[i], "score": score} for i, score in search_function(query, k)]
