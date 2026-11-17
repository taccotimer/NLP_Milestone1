"""Download the Lord of the Rings corpus for the RAG pipeline.

Sources
-------
fandom    LOTR Fandom Wiki (https://lotr.fandom.com), CC BY-SA 3.0.
          Fetched via the public MediaWiki API.
tolkiengateway
          Tolkien Gateway (https://tolkiengateway.net), CC BY-SA 4.0.
          The site is behind a Cloudflare bot check, so it cannot be fetched
          by script. Export pages manually in the browser via
          https://tolkiengateway.net/wiki/Special:Export and pass the XML file
          with --tg-dump.

Output: one JSONL file per source in data/raw/. Each line is one article:
    {"source", "page_id", "title", "url", "license", "real_world", "non_canon",
     "sections": [{"heading", "url", "text"}, ...]}
Section URLs carry the anchor, so citations can point to the exact section.
`real_world` / `non_canon` mark pages about actors, games, publications etc.
and non-canonical material, so they can be filtered out later.

Templates: most templates (infoboxes, banners, citation-needed, ...) are
dropped. Title templates such as {{LotRlink|media=films}} render to running
text ("The Lord of the Rings film trilogy"), so for Fandom they are expanded
through the API (cached in data/raw/fandom_templates.json).

Usage
-----
    python scripts/download.py                         # Fandom, all articles
    python scripts/download.py --limit 200             # quick test
    python scripts/download.py --tg-dump data/tg_export.xml
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import mwparserfromhell
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

USER_AGENT = "NLP-Milestone1/0.1 (university RAG project; MediaWiki API client)"

SOURCES = {
    "fandom": {
        "api": "https://lotr.fandom.com/api.php",
        "wiki": "https://lotr.fandom.com/wiki/",
        "license": "CC BY-SA 3.0",
    },
    "tolkiengateway": {
        "wiki": "https://tolkiengateway.net/wiki/",
        "license": "CC BY-SA 4.0",
    },
}

# Link prefixes whose text is not article prose (images, categories, ...).
SKIP_LINK_PREFIXES = ("file:", "image:", "category:", "media:")
# Sections that hold no useful prose for question answering.
SKIP_SECTIONS = {
    "references", "notes", "external links", "external link", "see also",
    "sources", "gallery", "image gallery", "appearances", "translations",
    "footnotes", "bibliography", "portrayal in adaptations", "other versions",
    "trivia", "videos", "links", "references and notes", "notes and references",
}
MIN_ARTICLE_CHARS = 200

# Templates whose output is running text (book/film/episode titles, quotes,
# Wikipedia links, IPA). Rule: name ends in "link" (minus the banner/icon ones
# below) or is listed in EXTRA_TEXT_TEMPLATES.
NON_TEXT_LINK_TEMPLATES = {
    "dablink", "wikipedialink", "boardgamegeek link", "gamelink",
    "infobox album link", "infobox album/link",
}
EXTRA_TEXT_TEMPLATES = {
    "trop episode", "trop", "tropapp",      # Rings of Power titles/episodes
    "w", "wikipedia",                        # {{w|Florence}} -> "Florence"
    "ipa",                                   # pronunciations
    "quote", "blockquote",                   # quotations with attribution
}
EXPAND_SEPARATOR = "\n@@@TEMPLATE-SEPARATOR@@@\n"

# HTML-like tags that may survive when the wikitext is malformed.
_HTML_TAGS = (
    "ref|references|poem|br|hr|span|div|small|big|sup|sub|center|blockquote|"
    "gallery|nowiki|onlyinclude|includeonly|noinclude|tabber|font|p|abbr|code|"
    "pre|cite|u|s|i|b|tt|del|ins|mark|q"
)
_CLEANUP_RULES = [
    # leftovers of <ref>...</ref> and self-closing refs
    (re.compile(r"<ref\b[^>/]*/>", re.I), ""),
    (re.compile(r"<ref\b[^>]*>.*?</ref>", re.I | re.S), ""),
    # file/category links, also with nested links in the caption
    (re.compile(r"\[\[:?(?:file|image|category|media):[^\[\]]*"
                r"(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]", re.I), ""),
    # external links [http://x text] -> text, bare URLs -> removed
    (re.compile(r"\[https?://\S+\s+([^\]]+)\]"), r"\1"),
    (re.compile(r"\[?https?://[^\s\]]+\]?"), ""),
    (re.compile(r"__[A-Z]+__"), ""),                       # __NOTOC__ etc.
    (re.compile(rf"</?(?:{_HTML_TAGS})\b[^>]*/?>", re.I), ""),
    (re.compile(r"'{2,}"), ""),                            # ''italic'' '''bold'''
    (re.compile(r"^[*#:;]+\s*", re.M), ""),                # list/indent markers
    # lines that are residue of templates or tables: "|key = value", "{{X", "}}"
    (re.compile(r"^\s*(?:\{\{|\}\}|\{\||\|\}|\||!).*$", re.M), ""),
    (re.compile(r"\(\s*[,;:]?\s*\)"), ""),                 # empty parentheses
    (re.compile(r"\(\s+"), "("),
    (re.compile(r"[ \t]+([,.;:!?)])"), r"\1"),             # space before punct
    (re.compile(r",(?:\s*,)+"), ","),
]
_WIKILINK = re.compile(r"\[\[(?:[^|\[\]]*\|)?([^\[\]|]*)\]\]")
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")


def template_name(tpl) -> str:
    return str(tpl.name).strip().replace("_", " ").lower()


def is_text_template(tpl) -> bool:
    name = template_name(tpl)
    if name in NON_TEXT_LINK_TEMPLATES:
        return False
    return name.endswith("link") or name in EXTRA_TEXT_TEMPLATES


# --------------------------------------------------------------------------- #
# Wikitext -> clean sections
# --------------------------------------------------------------------------- #
def page_url(base: str, title: str, heading: str | None = None) -> str:
    url = base + quote(title.replace(" ", "_"), safe="/:()_,'!-.")
    if heading:
        url += "#" + quote(heading.replace(" ", "_"), safe="/:()_,'!-.")
    return url


def clean_wikitext(wikitext: str, expansions: dict[str, str] | None = None) -> str:
    """Turn wikitext into plain prose.

    Title templates found in `expansions` are replaced by their text; all other
    templates, refs, files and tables are dropped.
    """
    expansions = expansions or {}
    code = mwparserfromhell.parse(wikitext)

    for tag in code.filter_tags(recursive=False):
        if str(tag.tag).lower() in {"ref", "gallery", "table", "references", "div"}:
            _safe_remove(code, tag)
    for tpl in code.filter_templates(recursive=True):
        if is_text_template(tpl) and str(tpl) in expansions:
            try:
                code.replace(tpl, expansions[str(tpl)])
            except ValueError:
                pass  # inside a template that is dropped anyway
    for tpl in code.filter_templates(recursive=False):
        _safe_remove(code, tpl)
    for link in code.filter_wikilinks():
        if str(link.title).strip().lower().startswith(SKIP_LINK_PREFIXES):
            _safe_remove(code, link)

    text = html.unescape(code.strip_code(normalize=True, collapse=True))
    return regex_cleanup(text)


def regex_cleanup(text: str) -> str:
    """Second pass for markup the parser could not handle (malformed wikitext,
    e.g. italics overlapping a link or an unclosed template)."""
    for pattern, repl in _CLEANUP_RULES[:3]:      # refs + files before links
        text = pattern.sub(repl, text)
    for regex, repl in ((_WIKILINK, r"\1"), (_TEMPLATE, "")):
        previous = None
        while previous != text:                    # innermost first
            previous = text
            text = regex.sub(repl, text)
    for pattern, repl in _CLEANUP_RULES[3:]:
        text = pattern.sub(repl, text)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def render_expansion(wikitext: str) -> str:
    """Plain text of an expanded template: drop icons, keep the visible text.

    Icon-only templates such as {{TRoP}} render just an image whose link target
    is the title; in that case the link target is used as text.
    """
    code = mwparserfromhell.parse(wikitext)
    icon_targets = []
    for link in code.filter_wikilinks():
        if str(link.title).strip().lower().startswith(SKIP_LINK_PREFIXES):
            if link.text:
                for part in str(link.text).split("|"):
                    if part.strip().startswith("link="):
                        icon_targets.append(part.strip()[len("link="):])
            _safe_remove(code, link)
    for tag in code.filter_tags(recursive=False):
        if str(tag.tag).lower() in {"div", "table"}:
            _safe_remove(code, tag)
    text = regex_cleanup(html.unescape(code.strip_code(normalize=True, collapse=True)))
    if not text and icon_targets:
        text = icon_targets[0]
    return text


def _safe_remove(code, node) -> None:
    try:
        code.remove(node)
    except ValueError:
        pass  # already removed together with a parent node


def split_sections(wikitext: str) -> list[tuple[str | None, str]]:
    """Split an article into (heading, wikitext) pairs; lead section has None."""
    code = mwparserfromhell.parse(wikitext)
    sections = []
    for section in code.get_sections(flat=True, include_lead=True):
        headings = section.filter_headings(recursive=False)
        if headings:
            heading = html.unescape(headings[0].title.strip_code()).strip()
            section.remove(headings[0])
        else:
            heading = None
        sections.append((heading, str(section)))
    return sections


def build_article(source: str, page_id: int, title: str, wikitext: str,
                  expansions: dict[str, str] | None = None) -> dict | None:
    if wikitext.lstrip().lower().startswith("#redirect"):
        return None
    cfg = SOURCES[source]
    names = {template_name(t) for t in mwparserfromhell.parse(wikitext).filter_templates()}
    sections = []
    for heading, raw in split_sections(wikitext):
        if heading and heading.lower() in SKIP_SECTIONS:
            continue
        text = clean_wikitext(raw, expansions)
        if not text:
            continue
        sections.append({
            "heading": heading or "Introduction",
            "url": page_url(cfg["wiki"], title, heading),
            "text": text,
        })
    if sum(len(s["text"]) for s in sections) < MIN_ARTICLE_CHARS:
        return None
    return {
        "source": source,
        "page_id": page_id,
        "title": title,
        "url": page_url(cfg["wiki"], title),
        "license": cfg["license"],
        "real_world": "real" in names,
        "non_canon": "noncanon" in names,
        "sections": sections,
    }


# --------------------------------------------------------------------------- #
# Fandom: MediaWiki API
# --------------------------------------------------------------------------- #
def fetch_fandom(limit: int | None, delay: float, refresh: bool = False) -> list[dict]:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    # Raw wikitext is cached so the cleaning can be re-run without re-downloading.
    raw_path = RAW_DIR / "fandom_wikitext.jsonl"
    if raw_path.exists() and not refresh and not limit:
        with raw_path.open(encoding="utf-8") as f:
            pages = [tuple(json.loads(line)) for line in f]
        print(f"using cached wikitext ({len(pages)} pages, --refresh to re-download)")
    else:
        pages = fetch_fandom_pages(session, limit, delay)
        if not limit:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            with raw_path.open("w", encoding="utf-8") as f:
                for page in pages:
                    f.write(json.dumps(page, ensure_ascii=False) + "\n")

    cache_path = RAW_DIR / "fandom_templates.json"
    raw_expansions = expand_text_templates(session, pages, cache_path, delay)
    expansions = {tpl: render_expansion(out) for tpl, out in raw_expansions.items()}

    articles = []
    for page_id, title, wikitext in tqdm(pages, desc="cleaning", unit="page"):
        article = build_article("fandom", page_id, title, wikitext, expansions)
        if article:
            articles.append(article)
    return articles


def fetch_fandom_pages(session: requests.Session, limit: int | None,
                       delay: float) -> list[tuple[int, str, str]]:
    params = {
        "action": "query",
        "generator": "allpages",
        "gapnamespace": 0,
        "gapfilterredir": "nonredirects",
        "gaplimit": 50,
        "prop": "revisions",
        "rvprop": "content",
        "rvslots": "main",
        "format": "json",
        "formatversion": 2,
        "maxlag": 5,
    }
    pages: list[tuple[int, str, str]] = []
    progress = tqdm(desc="fandom pages", unit="page", total=limit)
    while True:
        data = _get_json(session, SOURCES["fandom"]["api"], params)
        for page in data.get("query", {}).get("pages", []):
            if "revisions" not in page:
                continue  # content did not fit into this response; comes again
            progress.update(1)
            wikitext = page["revisions"][0]["slots"]["main"]["content"]
            pages.append((page["pageid"], page["title"], wikitext))
            if limit and len(pages) >= limit:
                progress.close()
                return pages
        if "continue" not in data:
            break
        params.update(data["continue"])
        time.sleep(delay)
    progress.close()
    return pages


def expand_text_templates(session: requests.Session, pages: list[tuple[int, str, str]],
                          cache_path: Path, delay: float, batch_size: int = 50) -> dict[str, str]:
    """Expand every distinct text template once via the API.

    The cache stores the raw expanded wikitext; turning it into plain text
    happens in render_expansion(), so cleaning rules can change without
    re-querying the API.
    """
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    wanted = set()
    for _, _, wikitext in pages:
        for tpl in mwparserfromhell.parse(wikitext).filter_templates():
            if is_text_template(tpl):
                wanted.add(str(tpl))
    todo = sorted(wanted - cache.keys())

    for i in tqdm(range(0, len(todo), batch_size), desc="expanding templates", unit="batch"):
        batch = todo[i:i + batch_size]
        data = _post_json(session, SOURCES["fandom"]["api"], {
            "action": "expandtemplates",
            "prop": "wikitext",
            "text": EXPAND_SEPARATOR.join(batch),
            "format": "json",
            "formatversion": 2,
        })
        rendered = data["expandtemplates"]["wikitext"].split(EXPAND_SEPARATOR.strip())
        if len(rendered) != len(batch):
            tqdm.write(f"batch {i}: got {len(rendered)} results for {len(batch)} templates, skipping")
            continue
        for tpl, out in zip(batch, rendered):
            cache[tpl] = out.strip("\n")
        time.sleep(delay)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache


def _get_json(session: requests.Session, url: str, params: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=30)
            if resp.status_code == 429 or "maxlag" in resp.text[:200]:
                raise requests.HTTPError(f"throttled ({resp.status_code})")
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as err:
            wait = 2 ** attempt
            tqdm.write(f"request failed ({err}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up after {retries} attempts: {url}")


def _post_json(session: requests.Session, url: str, data: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        try:
            resp = session.post(url, data=data, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as err:
            wait = 2 ** attempt
            tqdm.write(f"request failed ({err}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up after {retries} attempts: {url}")


# --------------------------------------------------------------------------- #
# Tolkien Gateway: Special:Export XML dump
# --------------------------------------------------------------------------- #
def parse_mediawiki_dump(path: Path, source: str, limit: int | None) -> list[dict]:
    articles: list[dict] = []
    for _, elem in ET.iterparse(path, events=("end",)):
        if _local(elem.tag) != "page":
            continue
        ns = _child_text(elem, "ns")
        if ns == "0":
            title = _child_text(elem, "title")
            page_id = int(_child_text(elem, "id") or 0)
            wikitext = ""
            for rev in elem:
                if _local(rev.tag) == "revision":
                    wikitext = _child_text(rev, "text") or ""
            article = build_article(source, page_id, title, wikitext)
            if article:
                articles.append(article)
                if limit and len(articles) >= limit:
                    break
        elem.clear()
    return articles


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(elem, name: str) -> str | None:
    for child in elem:
        if _local(child.tag) == name:
            return child.text
    return None


# --------------------------------------------------------------------------- #
def write_jsonl(articles: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for article in articles:
            f.write(json.dumps(article, ensure_ascii=False) + "\n")
    n_sections = sum(len(a["sections"]) for a in articles)
    n_chars = sum(len(s["text"]) for a in articles for s in a["sections"])
    print(f"wrote {len(articles)} articles, {n_sections} sections, "
          f"{n_chars / 1e6:.1f}M chars -> {path.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-fandom", action="store_true",
                        help="do not download the Fandom wiki")
    parser.add_argument("--tg-dump", type=Path,
                        help="Tolkien Gateway XML export (Special:Export)")
    parser.add_argument("--limit", type=int,
                        help="max pages per source (for quick tests)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="seconds between API requests (default 0.5)")
    parser.add_argument("--refresh", action="store_true",
                        help="re-download the wikitext instead of using the cache")
    args = parser.parse_args()

    if not args.skip_fandom:
        articles = fetch_fandom(args.limit, args.delay, args.refresh)
        out = RAW_DIR / ("fandom_sample.jsonl" if args.limit else "fandom.jsonl")
        write_jsonl(articles, out)
    if args.tg_dump:
        articles = parse_mediawiki_dump(args.tg_dump, "tolkiengateway", args.limit)
        write_jsonl(articles, RAW_DIR / "tolkiengateway.jsonl")


if __name__ == "__main__":
    main()
