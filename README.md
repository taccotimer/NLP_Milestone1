# NLP Milestone 1 – RAG over the Lord of the Rings wiki

Question answering with citations over a public Tolkien corpus, plus a random
quiz generated from the same corpus to test your knowledge.

## How it works

1. **Chunking** (`rag/corpus.py`): every wiki section is split into chunks of
   200 words with 40 words overlap. Each chunk keeps the title, section and
   section URL of its article, so it can be cited.
2. **Retrieval** (`rag/retriever.py`): four methods with the same interface.
   - `bm25`: lexical baseline with [bm25s](https://github.com/xhluca/bm25s)
   - `dense`: cosine similarity on `BAAI/bge-small-en-v1.5` embeddings
   - `hybrid`: both rankings merged with reciprocal rank fusion
   - `rerank` (default): top 30 dense results rescored by the cross-encoder
     `BAAI/bge-reranker-base`, which reads question and passage together
3. **Generation** (`rag/qa.py`): the top passages are numbered `[1]…[k]` and
   given to the language model. It must cite the passage after every sentence
   and reply with a fixed refusal sentence when the passages do not contain the
   answer. An answer without a valid citation is also treated as a refusal.
4. **Quiz** (`rag/quiz.py`): picks a random canon passage (or one about a
   topic), asks the model for a multiple-choice question in JSON and returns
   it together with the source passage.

## Setup

Best configuration from the evaluation: **`qwen2.5:7b` via Ollama with the
`rerank` method**. Both are the defaults.

1. Install Python 3.12 and [Ollama](https://ollama.com) (macOS: `brew install ollama`).
2. Download the language model (4.7 GB) and start Ollama:

   ```bash
   ollama pull qwen2.5:7b
   ollama serve                    # keep this terminal open
   ```

3. In a second terminal, install the Python packages and build the index:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt   # includes PyTorch, ~1 GB
   python scripts/build_index.py     # ~1 min on an M-series Mac
   ```

4. Start the app with `python app.py` and open http://localhost:8000.

The embedding model `BAAI/bge-small-en-v1.5` and the reranker
`BAAI/bge-reranker-base` are downloaded automatically from Hugging Face on
first use. For a smaller and faster but less accurate setup use
`ollama pull qwen2.5:3b` and `export LLM_MODEL=qwen2.5:3b`.

### Language model

Any OpenAI-compatible endpoint works, configured with three environment variables:

| Variable       | Default                      |
|----------------|------------------------------|
| `LLM_BASE_URL` | `http://localhost:11434/v1`  |
| `LLM_MODEL`    | `qwen2.5:7b`                 |
| `LLM_API_KEY`  | falls back to `HF_TOKEN`     |

Hugging Face Inference Providers (used by the Docker image):

```bash
export LLM_BASE_URL=https://router.huggingface.co/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct HF_TOKEN=hf_...
```

## Run

```bash
python app.py                # or: uvicorn app:app --reload
```

Then open http://localhost:8000

- `GET /` – web page with an *Ask* and a *Quiz* tab
- `POST /ask` – `{"question": "Who forged Narsil?", "k": 5, "method": "rerank"}`
  (`method` is one of `bm25`, `dense`, `hybrid`, `rerank`)
  returns `answer`, `refused`, `citations` (title, section, URL, snippet) and
  the `retrieved` passages
- `GET /quiz?topic=Rohan` – a multiple-choice question with its source
- `GET /search?q=...&method=bm25` – retrieval only, no language model
- `GET /docs` – interactive API documentation

## Evaluation

The question set is `eval/questions.jsonl`: 48 answerable questions with a
hand-checked gold answer and gold wiki page(s), and 28 unanswerable questions.
The unanswerable ones are out of domain (*"Who won the 2018 FIFA World Cup?"*),
have a false premise (*"What was the name of Frodo's daughter?"*), or ask for a
detail the wiki does not give (*"What was the name of Gimli's mother?"*).
Every answer was checked against the wiki text. Optional `keywords` list the
strings that count as a correct answer in the automatic check.

```bash
python eval/evaluate.py         # retrieval only: hit@5 per method
python eval/evaluate.py --llm   # + refusal rate, false refusals, answer accuracy, latency
```

Raw model outputs are written to `eval/outputs/<model>/<method>.jsonl` – read them.

Results with Ollama on an M4 Pro (76 questions, k=5):

| Model      | Method | hit@5 | Refusal rate (unanswerable) | False refusals | Answer correct | Cites gold page | Median latency |
|------------|--------|-------|-----------------------------|----------------|----------------|-----------------|----------------|
| qwen2.5:3b | bm25   | 0.77  | 0.82                        | 0.25           | 0.58           | 0.44            | 1.0 s          |
| qwen2.5:3b | dense  | 0.92  | 0.96                        | 0.15           | 0.77           | 0.69            | 0.9 s          |
| qwen2.5:3b | hybrid | 0.88  | 0.93                        | 0.15           | 0.79           | 0.58            | 0.8 s          |
| qwen2.5:3b | rerank | 0.98  | 0.93                        | 0.17           | 0.81           | 0.67            | 1.4 s          |
| qwen2.5:7b | bm25   | 0.77  | 0.96                        | 0.21           | 0.65           | 0.48            | 1.3 s          |
| qwen2.5:7b | dense  | 0.92  | 0.96                        | 0.10           | 0.88           | 0.75            | 0.5 s          |
| qwen2.5:7b | hybrid | 0.88  | 1.00                        | 0.08           | 0.85           | 0.69            | 1.2 s          |
| qwen2.5:7b | rerank | 0.98  | 0.96                        | 0.06           | 0.94           | 0.79            | 2.6 s          |

Refusal works in two stages: if the best dense similarity is below 0.65 the
question is refused without calling the model; otherwise the model decides
(it must refuse when the passages do not contain the answer or say it is
unknown). With 0.65 no answerable question is blocked. A first threshold of
0.70, chosen on an earlier, smaller question set, blocked two answerable
questions once harder ones were added. The threshold is still chosen on the
same questions it is measured on, so new held-out questions are needed for an
unbiased number.

Latency is the median over all questions, including the ones refused by the
gate without a model call; it varies a lot between runs. Cost: 0 (local model).

*Answer correct* checks whether a gold keyword appears in the response, which
is only an approximation (e.g. "The passage does not provide a specific name …
It mentions Gothmog" counts as correct). *Cites gold page* is stricter: correct
answers that cite another valid page count as misses.

### Quiz check

`eval/evaluate_quiz.py` generates random quiz questions and asks each one, with
its options labelled A–D, to the RAG pipeline. If the RAG answer picks the same
letter as the quiz, the question is probably correct; disagreements are either
a wrong quiz question or a wrong RAG answer, so read them in
`eval/outputs/<model>/quiz.jsonl`.

```bash
python eval/evaluate_quiz.py --n 30
```

With `qwen2.5:7b`, 26 of 30 questions (0.87) agreed. Of the 4 disagreements,
at least one quiz question was wrong (*Asfaloth* "crossed the Ford after the
Nazgûl" instead of escaping with Frodo) and one was confusingly phrased
(*Corrigan*). Questions that mention "the passage" are rejected and generated
again, because the prompt rule alone was ignored. Some questions still come
from real-world pages (e.g. a documentary) that the wiki does not mark as such.

## Deployment

The `Dockerfile` runs on a Hugging Face Docker Space (port 7860). The index is
built during the image build. Set `HF_TOKEN` as a Space secret.

## Data

Corpus: [LOTR Fandom Wiki](https://lotr.fandom.com), licensed under
[CC BY-SA 3.0](https://www.fandom.com/licensing). The cleaned corpus is in
`data/raw/fandom.jsonl`: one article per line, split into sections, each with
its own URL (`…/wiki/Narsil#History`) for citations.

Every `data/raw/<name>.jsonl` without an underscore in its name is indexed, so
a second source in the same format (e.g. `tolkiengateway.jsonl`) is picked up
automatically after `python scripts/build_index.py`.

Rebuild the corpus:

```bash
python scripts/download.py            # uses cached wikitext if present
python scripts/download.py --refresh  # re-download from the wiki API
python scripts/download.py --limit 100  # quick test -> fandom_sample.jsonl
```

Optional: Tolkien Gateway (CC BY-SA 4.0) blocks automated access. Export pages
manually via `https://tolkiengateway.net/wiki/Special:Export`, then run
`python scripts/download.py --skip-fandom --tg-dump path/to/export.xml`.

### Tolkien Gateway scraper

`scripts/scrape_tolkien_gateway.py` downloads all ~13,700 Tolkien Gateway articles through
the MediaWiki API (one request per second, resumable, ~10 minutes) and writes
chunks with section URLs and book/chapter sources to `data/tolkien_gateway/`:

```bash
python scripts/scrape_tolkien_gateway.py all --contact you@example.com
python scripts/scrape_tolkien_gateway.py fetch --limit 200   # quick test
```

The last step (`corpus`, also part of `all`) writes `data/raw/tolkiengateway.jsonl`
in the same format as `fandom.jsonl`, so `python scripts/build_index.py` indexes it
next to the Fandom corpus. Re-create it from the downloaded pages without network
access with `python scripts/scrape_tolkien_gateway.py corpus`. Like the Fandom export it
leaves out adaptation, early-draft ("Other versions of the legendarium") and trivia
sections, adds the infobox as a "Key facts" section, sets `non_canon` for subjects
that only appear in adaptations and `real_world` for pages about books, people,
films, games and music. Each section also lists its book/chapter `sources`.

If the wiki's firewall answers with HTTP 403, the script pauses and retries; if
it keeps refusing, it stops and the same command resumes later.
Tests: `python -m unittest discover -s tests`.
