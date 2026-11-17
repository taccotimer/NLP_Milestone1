# NLP Milestone 1 – RAG over the Lord of the Rings wiki

Question answering with citations over a public Tolkien corpus.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Corpus: [LOTR Fandom Wiki](https://lotr.fandom.com), licensed under
[CC BY-SA 3.0](https://www.fandom.com/licensing). The cleaned corpus is in
`data/raw/fandom.jsonl`: one article per line, split into sections, each with
its own URL (`…/wiki/Narsil#History`) for citations.

Rebuild it:

```bash
python scripts/download.py            # uses cached wikitext if present
python scripts/download.py --refresh  # re-download from the wiki API
python scripts/download.py --limit 100  # quick test -> fandom_sample.jsonl
```

Optional: Tolkien Gateway (CC BY-SA 4.0) blocks automated access. Export pages
manually via `https://tolkiengateway.net/wiki/Special:Export`, then run
`python scripts/download.py --skip-fandom --tg-dump path/to/export.xml`.
