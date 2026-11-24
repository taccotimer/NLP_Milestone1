#!/usr/bin/env python3
"""Scrape Tolkien Gateway (https://tolkiengateway.net) into RAG-ready JSONL.

Three steps, run together with ``all`` or one at a time:

  fetch      Download the wikitext of every article through the MediaWiki API,
             50 articles per request. Resumable: run it again to continue.
  citations  Turn the citation templates used in footnotes into readable
             references with the wiki's own parser, e.g. {{FR|Council}} ->
             J.R.R. Tolkien, The Lord of the Rings, The Fellowship of the Ring,
             "The Council of Elrond". Cached and resumable.
  build      Offline: clean the wikitext, turn infoboxes into fact sheets and
             split every article into section-aware chunks that list the
             book/chapter sources they rely on.
  corpus     Offline: write the articles to data/raw/tolkiengateway.jsonl in
             the format of rag/corpus.py, so scripts/build_index.py indexes
             them next to the Fandom corpus.

Output (default ``data/tolkien_gateway/``):
  raw/pages.jsonl       raw wikitext + metadata, one article per line
  raw/citations.json    citation template -> readable citation
  pages.jsonl           cleaned articles (sections, infobox, sources)
  chunks.jsonl          one retrieval chunk per line, ready to embed
  build_stats.json      counts from the last build

Tolkien Gateway content is licensed CC BY-SA 4.0 by the Tolkien Gateway
contributors. Keep each chunk's ``url`` so answers can credit their source,
and release anything you redistribute under the same license.

Examples:
  python scripts/scrape_tolkien_gateway.py all --contact you@example.com
  python scripts/scrape_tolkien_gateway.py fetch --limit 200      # small test run
  python scripts/scrape_tolkien_gateway.py build --max-words 200 --overlap-words 40
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import quote

import mwparserfromhell
import requests
from mwparserfromhell.nodes import (
    ExternalLink,
    Heading,
    HTMLEntity,
    Tag,
    Template,
    Text,
    Wikilink,
)
from mwparserfromhell.wikicode import Wikicode

API_URL = "https://tolkiengateway.net/w/api.php"
WIKI_URL = "https://tolkiengateway.net/wiki/"
LICENSE = "CC BY-SA 4.0"
ATTRIBUTION = "Tolkien Gateway contributors"
ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in scripts/)
DEFAULT_OUT = ROOT / "data" / "tolkien_gateway"

log = logging.getLogger("tolkien_gateway")

# --------------------------------------------------------------------------
# Wiki-specific cleaning rules
# --------------------------------------------------------------------------

# Date templates: {{TA|3019}} -> "T.A. 3019", {{TA|3019|n}} -> "3019".
DATE_TEMPLATES = {
    "ta": "T.A.",
    "sa": "S.A.",
    "fa": "F.A.",
    "foa": "Fo.A.",
    "yt": "Y.T.",
    "ys": "Y.S.",
    "sr": "S.R.",  # Shire Reckoning
}
# Templates whose first argument is the text that should stay in the article.
PASSTHROUGH_TEMPLATES = {
    "ipa",
    "nowrap",
    "small",
    "lang",
    "sic",
    "abbr",
    "w",
    "wp",
}
# {{quote|text|source}} keeps the quotation with its source.
QUOTE_TEMPLATES = {"quote", "blockquote", "cquote", "quotation"}
# Infoboxes whose name does not contain "infobox" (books, film scenes,
# soundtrack songs, albums). Any other template with 4+ named parameters
# in the lead section is treated as an infobox too.
INFOBOX_TEMPLATES = {"book", "scene", "song", "album"}
# Templates rendered locally, never sent to the API for expansion.
# Web citations carry their parts as named fields, so they are formatted
# locally instead of being sent to the wiki: "Author, "Article", Website".
WEB_CITATION_TEMPLATES = {"webcite", "cite web", "citeweb", "cite news", "cite"}
LOCAL_TEMPLATES = (
    set(DATE_TEMPLATES) | PASSTHROUGH_TEMPLATES | QUOTE_TEMPLATES | WEB_CITATION_TEMPLATES | {"respell", "seq"}
)

# Sections that hold navigation or lists of links rather than lore.
SKIP_SECTIONS = {
    "references",
    "footnotes",
    "see also",
    "external links",
    "gallery",
    "further reading",
    "translations",
    "translations around the world",
}
# Tags whose content never belongs in the text.
DROP_TAGS = {
    "references",
    "gallery",
    "math",
    "timeline",
    "imagemap",
    "templatestyles",
    "syntaxhighlight",
    "source",
    "graph",
    "mapframe",
    "maplink",
    "inputbox",
    "categorytree",
    "youtube",
    "embedvideo",
    "spotify",
    "indicator",
}
# Infobox fields that describe the page layout, not the subject.
INFOBOX_SKIP_PREFIXES = ("image", "caption", "map", "timeline", "width", "float", "align", "amazon", "spotify")
INFOBOX_LABELS = {
    "othernames": "Other names",
    "birthlocation": "Birth place",
    "deathlocation": "Death place",
    "notablefor": "Notable for",
    "pronun": "Pronunciation",
    "realm": "Realm",
}

HIDDEN_LINK_NAMESPACES = {"file", "image", "media", "category"}
INTERLANGUAGE_PREFIX = re.compile(r"[a-z]{2,3}(?:-[a-z]{2,4})?")
MAGIC_WORD = re.compile(r"__[A-Z]+__")
LEFTOVER_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")

# Footnotes become invisible markers in the text so each chunk can list the
# citations it actually uses. They are removed before anything is written.
MARK_OPEN, MARK_CLOSE = "", ""
MARKER = re.compile(f"{MARK_OPEN}(\\d+){MARK_CLOSE}")

# Splits after ., ! or ? (optionally followed by a closing quote/bracket) or
# after a footnote marker, when the next word starts with a capital letter.
SENTENCE_BREAK = re.compile(
    r'(?:(?<=[.!?])|(?<=[.!?]["”’)\]])|(?<=' + MARK_CLOSE + r'))\s+(?=["“‘(\[]?[A-ZÀ-ÖØ-Þ])'
)
ABBREVIATION_END = re.compile(
    r"(?:\b[A-Z]|\b(?:Mr|Mrs|Dr|St|Mt|Ft|vol|Vol|no|No|p|pp|ca|c|cf|ed|eds|ch|Ch|e\.g|i\.e|viz|approx))\."
    r"(?:" + MARK_OPEN + r"\d+" + MARK_CLOSE + r")*$"
)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def strip_markers(text: str) -> str:
    return MARKER.sub("", text)


def fix_spacing(text: str) -> str:
    """Tidy the whitespace and punctuation left behind by removed markup."""
    text = text.replace("'''", "").replace("''", "")
    text = re.sub(r"[ \t ​]+", " ", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    text = re.sub(r"\( +", "(", text)
    text = re.sub(r" +\)", ")", text)
    text = re.sub(r"\(\s*[,;:]?\s*\)", "", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def clean_inline(text: str) -> str:
    """Collapse text to a single tidy line."""
    return fix_spacing(re.sub(r"\s+", " ", text))


def word_count(text: str) -> int:
    return len(strip_markers(text).split())


def template_name(tpl: Template) -> str:
    name = re.sub(r"\s+", " ", str(tpl.name).replace("_", " ")).strip()
    if name.lower().startswith("template:"):
        name = name[len("template:"):].strip()
    return name.lower()


def template_key(tpl: Template) -> str:
    """Canonical, re-expandable form of a template call, used as cache key."""
    parts = [str(tpl.name)] + [str(param) for param in tpl.params]
    return "{{" + "|".join(" ".join(part.split()) for part in parts) + "}}"


def get_arg(tpl: Template, *keys: str) -> Wikicode | None:
    """First parameter present among ``keys`` ("1" is the first positional)."""
    for key in keys:
        if tpl.has(key):
            return tpl.get(key).value
    return None


def tag_attr(tag: Tag, name: str) -> str | None:
    if not tag.has(name):
        return None
    value = tag.get(name).value
    return str(value).strip().strip("\"'") if value is not None else ""


def tag_name(tag: Tag) -> str:
    return str(tag.tag).strip().lower()


def fallback_citation(tpl: Template) -> str:
    """Readable stand-in for a citation template the API could not expand."""
    args = [clean_inline(str(p.value)) for p in tpl.params if not p.showkey]
    name = str(tpl.name).strip()
    return f"{name} ({', '.join(a for a in args if a)})" if any(args) else name


def infobox_label(key: str) -> str:
    return INFOBOX_LABELS.get(key) or key.replace("_", " ").strip().capitalize()


def load_json(path: Path, default):
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)
    return default


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    tmp.replace(path)


# --------------------------------------------------------------------------
# Wikitext -> plain text
# --------------------------------------------------------------------------


class Renderer:
    """Turns parsed wikitext into plain text.

    Citations in <ref> tags are left out of the text: each becomes an
    invisible marker pointing into ``self.sources``. Explanatory footnotes
    (<ref group="note">) are collected in ``self.notes`` instead.
    """

    def __init__(
        self,
        citations: dict[str, str],
        named_refs: dict[str, Wikicode] | None = None,
        unknown_templates: Counter | None = None,
    ):
        self.citations = citations
        self.named_refs = named_refs or {}
        self.unknown_templates = unknown_templates if unknown_templates is not None else Counter()
        self.sources: list[str] = []
        self._source_ids: dict[str, int] = {}
        self.notes: list[str] = []
        self.short_description = ""
        self.infobox: dict[str, str] = {}
        self.infobox_type = ""
        self.succession: list[str] = []  # {{seq}} boxes, gathered into one section
        self.adaptation_only = False  # {{adaptation}}: not in Tolkien's own works
        self.in_lead = True

    # -- generic ------------------------------------------------------------

    def render(self, code: Wikicode | None) -> str:
        if code is None:
            return ""
        return "".join(self.node(node) for node in code.nodes)

    def inline(self, code: Wikicode | None) -> str:
        return clean_inline(self.render(code))

    def node(self, node) -> str:
        if isinstance(node, Text):
            return str(node.value)
        if isinstance(node, Wikilink):
            return self.wikilink(node)
        if isinstance(node, Template):
            return self.template(node)
        if isinstance(node, Tag):
            return self.tag(node)
        if isinstance(node, HTMLEntity):
            return node.normalize()
        if isinstance(node, ExternalLink):
            return self.render(node.title) if node.brackets and node.title else ""
        if isinstance(node, Heading):
            return "\n\n" + self.render(node.title) + "\n\n"
        return ""  # comments, template arguments

    # -- links and tags -----------------------------------------------------

    def wikilink(self, link: Wikilink) -> str:
        title = str(link.title).strip()
        if title.startswith(":"):  # [[:Category:X|label]] is a plain link
            if link.text is not None:
                return self.render(link.text)
            return title[1:].split(":", 1)[-1]
        if ":" in title:
            prefix = title.split(":", 1)[0].strip()
            if prefix.lower() in HIDDEN_LINK_NAMESPACES or INTERLANGUAGE_PREFIX.fullmatch(prefix):
                return ""  # images, categories, interlanguage links
        if link.text is not None and str(link.text).strip():
            return self.render(link.text)
        return title.split("#", 1)[0] or title.lstrip("#")

    def tag(self, tag: Tag) -> str:
        name = tag_name(tag)
        if name == "ref":
            return self.ref(tag)
        if name in DROP_TAGS:
            return ""
        if name in ("br", "hr"):
            return "\n"
        inner = self.render(tag.contents) if tag.contents is not None else ""
        if name == "li":  # wiki "*"/"#" items have no contents; the text follows
            return "\n- " + inner if tag.contents is not None else "- "
        if name in ("p", "blockquote", "poem"):
            return f"\n\n{inner}\n\n"
        if name in ("div", "center", "table", "ul", "ol", "dl", "caption"):
            return f"\n{inner}\n"
        if name == "tr":
            return "\n" + inner
        if name in ("td", "th"):
            return f" {clean_inline(inner)} |"
        return inner  # b, i, span, small, sup, nowiki, dd, dt, ...

    # -- footnotes ----------------------------------------------------------

    def ref(self, tag: Tag) -> str:
        name = tag_attr(tag, "name")
        contents = tag.contents if tag.contents is not None and str(tag.contents).strip() else None
        if contents is None and name:
            contents = self.named_refs.get(name)
        if contents is None:
            return ""
        if tag_attr(tag, "group"):  # explanatory note, not a citation
            note = self.inline(contents)
            if note and note not in self.notes:
                self.notes.append(note)
            return ""
        citation = self.citation(contents)
        if not citation:
            return ""
        index = self._source_ids.get(citation)
        if index is None:
            index = self._source_ids[citation] = len(self.sources)
            self.sources.append(citation)
        return f"{MARK_OPEN}{index}{MARK_CLOSE}"

    def citation(self, contents: Wikicode) -> str:
        parts = []
        for node in contents.nodes:
            if isinstance(node, Template):
                resolved = self.citations.get(template_key(node))
                if resolved:
                    parts.append(resolved)
                elif template_name(node) in LOCAL_TEMPLATES:
                    parts.append(self.template(node))
                else:
                    parts.append(fallback_citation(node))
            elif isinstance(node, Tag) and tag_name(node) == "ref":
                continue
            else:
                parts.append(self.node(node))
        return strip_markers(clean_inline("".join(parts))).strip(" ,;")

    # -- templates ----------------------------------------------------------

    def template(self, tpl: Template) -> str:
        name = template_name(tpl)
        if name in DATE_TEMPLATES:
            prefix = DATE_TEMPLATES[name]
            year = self.inline(get_arg(tpl, "1"))
            if not year:
                return prefix
            if self.inline(get_arg(tpl, "2")).lower() == "n":
                return year
            return f"{prefix} {year}"
        if name in PASSTHROUGH_TEMPLATES:
            return self.render(get_arg(tpl, "1"))
        if name in WEB_CITATION_TEMPLATES:
            author = self.inline(get_arg(tpl, "author", "authors", "last"))
            article = self.inline(get_arg(tpl, "articlename", "title", "article"))
            site = self.inline(get_arg(tpl, "website", "work", "publisher", "site"))
            parts = [author, f'"{article}"' if article else "", site]
            return ", ".join(part for part in parts if part)
        if name in QUOTE_TEMPLATES:
            text = re.sub(r"\n\s*\n", "\n", self.render(get_arg(tpl, "1", "text", "quote"))).strip()
            source = self.inline(get_arg(tpl, "2", "source", "sign"))
            if not strip_markers(text).strip():
                return ""
            return f'\n\n"{text}"' + (f" — {source}" if source else "") + "\n\n"
        if name == "respell":  # {{respell|ah|ran-rooth}} -> "ah-ran-rooth"
            return "-".join(self.inline(p.value) for p in tpl.params if not p.showkey)
        if name == "seq":  # succession box: office, dates, predecessor, successor
            self.succession.append(self.succession_text(tpl))
            return ""
        if name == "adaptation":
            self.adaptation_only = True
            return ""
        if name == "short description":
            self.short_description = self.inline(get_arg(tpl, "1"))
            return ""
        named_params = sum(1 for p in tpl.params if p.showkey)
        if "infobox" in name or name in INFOBOX_TEMPLATES or (self.in_lead and named_params >= 4):
            if not self.infobox:
                self.infobox_type = name
                self.infobox = self.parse_infobox(tpl)
            return ""
        # Citation templates used outside <ref> (e.g. in notes) can still be
        # resolved from the cache; everything else (navboxes, maintenance
        # tags, disambiguation hatnotes, ...) is dropped.
        resolved = self.citations.get(template_key(tpl))
        if resolved:
            return resolved
        self.unknown_templates[name] += 1
        return ""

    def succession_text(self, tpl: Template) -> str:
        office = self.inline(get_arg(tpl, "list"))
        dates = self.inline(get_arg(tpl, "dates"))
        before = self.inline(get_arg(tpl, "prev"))
        after = self.inline(get_arg(tpl, "next"))
        text = office + (f" ({dates})" if dates else "")
        if before:
            text += f". Preceded by: {before}"
        if after:
            text += f". Followed by: {after}"
        return text.strip(". ") + "."

    def parse_infobox(self, tpl: Template) -> dict[str, str]:
        fields: dict[str, str] = {}
        for param in tpl.params:
            if not param.showkey:
                continue
            key = str(param.name).strip().lower()
            if key.startswith(INFOBOX_SKIP_PREFIXES):
                continue
            lines = (clean_inline(line) for line in self.render(param.value).splitlines())
            value = "; ".join(line for line in lines if strip_markers(line).strip(" ;,"))
            if value:
                fields[key] = value
        return fields


def collect_named_refs(code: Wikicode) -> dict[str, Wikicode]:
    """<ref name="x">...</ref> definitions, so that <ref name="x"/> can reuse them."""
    named = {}
    for tag in code.ifilter_tags(recursive=True):
        if tag_name(tag) != "ref" or tag.contents is None or not str(tag.contents).strip():
            continue
        name = tag_attr(tag, "name")
        if name and name not in named:
            named[name] = tag.contents
    return named


def citation_calls(wikitext: str) -> Iterator[str]:
    """Template calls inside <ref> tags that need the API to become readable."""
    code = mwparserfromhell.parse(wikitext)
    for tag in code.ifilter_tags(recursive=True):
        if tag_name(tag) != "ref" or tag.contents is None:
            continue
        for tpl in tag.contents.ifilter_templates(recursive=False):
            if template_name(tpl) not in LOCAL_TEMPLATES:
                yield template_key(tpl)


# --------------------------------------------------------------------------
# Articles -> sections -> chunks
# --------------------------------------------------------------------------


@dataclass
class Section:
    path: list[str]  # heading path, empty for the lead section
    paragraphs: list[str]
    on_page: bool = True  # False for sections assembled by the scraper (no anchor)


@dataclass
class Article:
    sections: list[Section]
    sources: list[str]
    infobox: dict[str, str]
    infobox_type: str
    short_description: str
    adaptation_only: bool


def split_paragraphs(text: str) -> list[str]:
    text = MAGIC_WORD.sub("", text.replace("\r", ""))
    text = re.sub(r"[ \t ​]+", " ", text)
    # Malformed templates on the wiki survive parsing as plain text; drop them.
    removed = 1
    while removed:
        text, removed = LEFTOVER_TEMPLATE.subn("", text)
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = []
        for line in block.split("\n"):
            if "{{" in line or "}}" in line:
                continue
            line = fix_spacing(line.strip().strip("|"))
            line = re.sub(r"^(?:- )+", "- ", line)
            if re.search(r"\w", strip_markers(line)):
                lines.append(line)
        if lines:
            paragraphs.append("\n".join(lines))
    return paragraphs


def parse_article(
    wikitext: str, citations: dict[str, str], unknown_templates: Counter | None = None
) -> Article:
    code = mwparserfromhell.parse(wikitext)
    renderer = Renderer(citations, collect_named_refs(code), unknown_templates)
    sections: list[Section] = []
    headings: list[tuple[int, str]] = []
    buffer: list = []

    def flush(path: list[str]) -> None:
        nodes = buffer[:]
        buffer.clear()
        renderer.in_lead = not path
        if any(heading.lower() in SKIP_SECTIONS for heading in path):
            for node in nodes:  # succession boxes often sit under "References"
                if isinstance(node, Template) and template_name(node) == "seq":
                    renderer.template(node)
            return
        renderer.notes = []
        paragraphs = split_paragraphs("".join(renderer.node(node) for node in nodes))
        paragraphs += [f"Note: {note}" for note in renderer.notes]
        if paragraphs:
            sections.append(Section(path, paragraphs))

    path: list[str] = []
    for node in code.nodes:
        if isinstance(node, Heading):
            flush(path)
            title = strip_markers(renderer.inline(node.title))
            while headings and headings[-1][0] >= node.level:
                headings.pop()
            headings.append((node.level, title))
            path = [heading for _, heading in headings]
        else:
            buffer.append(node)
    flush(path)
    if renderer.succession:
        sections.append(Section(["Succession"], renderer.succession, on_page=False))

    return Article(
        sections=sections,
        sources=renderer.sources,
        infobox=renderer.infobox,
        infobox_type=renderer.infobox_type,
        short_description=renderer.short_description,
        adaptation_only=renderer.adaptation_only,
    )


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for piece in SENTENCE_BREAK.split(text):
        if sentences and ABBREVIATION_END.search(sentences[-1]):
            sentences[-1] += " " + piece  # "J.R.R. Tolkien", "p. 12", ...
        else:
            sentences.append(piece)
    return [s.strip() for s in sentences if s.strip()]


def split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Break a paragraph that is too long into lines, then sentences, then words."""
    pieces = []
    for line in paragraph.split("\n"):
        for sentence in split_sentences(line):
            words = sentence.split()
            if len(words) <= max_words:
                pieces.append(sentence)
            else:
                pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return pieces


def chunk_paragraphs(paragraphs: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Pack paragraphs (or sentences of long ones) into chunks of <= max_words.

    A new chunk starts with the last units of the previous one, up to
    ``overlap_words`` words, so a thought that spans the boundary is not lost.
    """
    units: list[tuple[int, str]] = []  # (paragraph index, text)
    for index, paragraph in enumerate(paragraphs):
        if word_count(paragraph) <= max_words:
            units.append((index, paragraph))
        else:
            units += [(index, piece) for piece in split_long_paragraph(paragraph, max_words)]

    chunks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    size = 0
    for unit in units:
        words = word_count(unit[1])
        if current and size + words > max_words:
            chunks.append(current)
            tail: list[tuple[int, str]] = []
            tail_size = 0
            for previous in reversed(current):
                previous_words = word_count(previous[1])
                if tail_size + previous_words > overlap_words:
                    break
                tail.insert(0, previous)
                tail_size += previous_words
            current, size = tail, tail_size
        current.append(unit)
        size += words
    if current:
        chunks.append(current)

    joined = []
    for chunk in chunks:
        text = chunk[0][1]
        for (prev_index, _), (index, piece) in zip(chunk, chunk[1:]):
            text += (" " if index == prev_index else "\n\n") + piece
        joined.append(text)
    return joined


def section_url(base_url: str, path: list[str]) -> str:
    if not path:
        return base_url
    anchor = path[-1].replace(" ", "_")
    return f"{base_url}#{quote(anchor, safe='_-.:()!,;~')}"


def finish_text(text: str, sources: list[str]) -> tuple[str, list[str]]:
    """Remove footnote markers and return the sources they pointed to."""
    used = []
    for match in MARKER.finditer(text):
        source = sources[int(match.group(1))]
        if source not in used:
            used.append(source)
    clean = "\n".join(fix_spacing(line) for line in strip_markers(text).split("\n"))
    return clean.strip(), used


def article_chunks(
    page: dict, article: Article, max_words: int, overlap_words: int, min_words: int
) -> list[dict]:
    title = page["title"]
    base_url = page.get("url") or WIKI_URL + quote(title.replace(" ", "_"))
    common = {
        "page_id": page["pageid"],
        "title": title,
        "short_description": article.short_description,
        "categories": page.get("categories", []),
        "revision_id": page.get("revid"),
        "last_modified": page.get("timestamp"),
        "adaptation_only": article.adaptation_only,
        "license": LICENSE,
        "attribution": f'{ATTRIBUTION}, "{title}", {base_url}',
    }
    pieces: list[tuple[str, list[str], str, str]] = []  # (chunk type, path, url, text)
    if len(article.infobox) >= 2:
        facts = "\n".join(f"{infobox_label(k)}: {v}" for k, v in article.infobox.items())
        pieces.append(("infobox", ["Infobox"], base_url, facts))
    for section in article.sections:
        url = section_url(base_url, section.path) if section.on_page else base_url
        for text in chunk_paragraphs(section.paragraphs, max_words, overlap_words):
            pieces.append(("text", section.path, url, text))

    chunks = []
    for chunk_type, path, url, raw_text in pieces:
        text, sources = finish_text(raw_text, article.sources)
        if word_count(text) < min_words:
            continue
        section = " > ".join(path)
        header = f"{title} — {section}" if section else title
        chunks.append(
            {
                "id": f"tg-{page['pageid']}-{len(chunks):04d}",
                **common,
                "section": section,
                "chunk_type": chunk_type,
                "url": url,
                "text": text,
                "embed_text": f"{header}\n\n{text}",
                "word_count": word_count(text),
                "sources": sources,
            }
        )
    return chunks


def article_record(page: dict, article: Article) -> dict:
    """Whole cleaned article; citations appear as [n] pointing into ``sources``."""

    def numbered(text: str) -> str:
        text = MARKER.sub(lambda m: f"[{int(m.group(1)) + 1}]", text)
        return "\n".join(fix_spacing(line) for line in text.split("\n"))

    return {
        "page_id": page["pageid"],
        "title": page["title"],
        "url": page.get("url") or WIKI_URL + quote(page["title"].replace(" ", "_")),
        "short_description": article.short_description,
        "categories": page.get("categories", []),
        "revision_id": page.get("revid"),
        "last_modified": page.get("timestamp"),
        "adaptation_only": article.adaptation_only,
        "infobox": {infobox_label(k): numbered(v) for k, v in article.infobox.items()},
        "sections": [
            {"heading": " > ".join(s.path), "text": numbered("\n\n".join(s.paragraphs))}
            for s in article.sections
        ],
        "sources": article.sources,
        "license": LICENSE,
    }


# --------------------------------------------------------------------------
# MediaWiki API client
# --------------------------------------------------------------------------


def user_agent(contact: str | None) -> str:
    # An honest, descriptive client name. The library's own "python-requests/x"
    # token is left out: the wiki's Cloudflare setup answers any User-Agent
    # containing it with a challenge page (HTTP 403).
    info = f"contact: {contact}" if contact else "educational, non-commercial"
    return f"TolkienGatewayRAGScraper/1.0 ({info})"


def retry_after(resp: requests.Response, default: int) -> int:
    try:
        return min(int(resp.headers.get("Retry-After", default)), 300)
    except ValueError:
        return default


class WikiClient:
    """Polite API client: one request at a time, a pause between requests,
    ``maxlag`` so the server can push back, and backoff on 429/5xx."""

    def __init__(self, delay: float = 1.0, contact: str | None = None, max_retries: int = 6):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent(contact)
        self._last_request = 0.0

    def _wait_turn(self) -> None:
        wait = self._last_request + self.delay - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    def call(self, params: dict, post: bool = False) -> dict:
        params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
        for attempt in range(1, self.max_retries + 1):
            self._wait_turn()
            try:
                if post:
                    resp = self.session.post(API_URL, data=params, timeout=90)
                else:
                    resp = self.session.get(API_URL, params=params, timeout=90)
            except requests.RequestException as exc:
                wait = min(10 * attempt, 60)
                log.warning("request failed (%s); retry %d/%d in %ds", exc, attempt, self.max_retries, wait)
                time.sleep(wait)
                continue
            if resp.status_code == 403:
                # The wiki's firewall answers bursts of requests with a
                # temporary 403; it lifts again after a pause.
                wait = retry_after(resp, min(30 * attempt, 300))
                log.warning("HTTP 403 (wiki firewall throttling); retry %d/%d in %ds", attempt, self.max_retries, wait)
                time.sleep(wait)
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = retry_after(resp, min(15 * attempt, 120))
                log.warning("HTTP %d; retry %d/%d in %ds", resp.status_code, attempt, self.max_retries, wait)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            error = data.get("error")
            if error:
                if error.get("code") == "maxlag":
                    wait = retry_after(resp, 5)
                    log.info("server is busy (maxlag); waiting %ds", wait)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"API error {error.get('code')}: {error.get('info')}")
            return data
        raise RuntimeError(f"giving up after {self.max_retries} failed attempts")


# --------------------------------------------------------------------------
# Step 1: fetch
# --------------------------------------------------------------------------

FETCH_PARAMS = {
    "action": "query",
    "generator": "allpages",
    "gapnamespace": "0",  # articles only
    "gapfilterredir": "nonredirects",
    "prop": "revisions|categories|info|pageprops",
    "rvprop": "content|ids|timestamp",
    "rvslots": "main",
    "cllimit": "max",
    "clshow": "!hidden",  # skip maintenance categories
    "inprop": "url",
    "ppprop": "disambiguation",
}


def merge_page(batch: dict[int, dict], page: dict) -> None:
    """Add (possibly partial) page data from one API response to the batch."""
    if "pageid" not in page or page.get("missing"):
        return
    entry = batch.setdefault(
        page["pageid"],
        {"pageid": page["pageid"], "title": page["title"], "disambiguation": False, "categories": []},
    )
    if "fullurl" in page:
        entry["url"] = page["fullurl"]
    if "disambiguation" in page.get("pageprops", {}):
        entry["disambiguation"] = True
    for category in page.get("categories", []):
        name = category["title"].split(":", 1)[-1]
        if name not in entry["categories"]:
            entry["categories"].append(name)
    revisions = page.get("revisions")
    if revisions:
        revision = revisions[0]
        entry["revid"] = revision.get("revid")
        entry["timestamp"] = revision.get("timestamp")
        entry["wikitext"] = revision.get("slots", {}).get("main", {}).get("content", "")


def fetch(args: argparse.Namespace) -> None:
    raw_dir = args.out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pages_path = raw_dir / "pages.jsonl"
    state_path = raw_dir / "fetch_state.json"
    if args.restart:
        pages_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)

    state = load_json(state_path, {"continue": {}, "done": False, "pages": 0})
    if state["done"]:
        log.info("fetch already complete (%d articles); use --restart to download again", state["pages"])
        return

    params = dict(FETCH_PARAMS, gaplimit=str(args.batch_size))
    cont = state["continue"]
    if not cont and args.start_from:
        params["gapfrom"] = args.start_from
    client = WikiClient(args.delay, args.contact)
    log.info("fetching articles from %s (%s)", API_URL, "resuming" if cont else "starting")

    batch: dict[int, dict] = {}
    fetched_now = 0
    with pages_path.open("a", encoding="utf-8") as out:
        while True:
            data = client.call({**params, **cont})
            for page in data.get("query", {}).get("pages", []):
                merge_page(batch, page)
            cont = data.get("continue", {})
            if set(cont) - {"continue", "gapcontinue"}:
                continue  # same set of pages, more categories/revisions to collect
            for page in sorted(batch.values(), key=lambda p: p["title"]):
                out.write(json.dumps(page, ensure_ascii=False) + "\n")
            out.flush()
            fetched_now += len(batch)
            state["pages"] += len(batch)
            last_title = max((p["title"] for p in batch.values()), default="")
            batch = {}
            state["continue"] = cont
            state["done"] = not cont
            save_json(state_path, state)
            log.info("%6d articles  (up to %r)", state["pages"], last_title)
            if state["done"]:
                log.info("fetch complete: %d articles in %s", state["pages"], pages_path)
                return
            if args.limit and fetched_now >= args.limit:
                log.info("stopped after --limit %d; run fetch again to continue", args.limit)
                return


def read_raw_pages(path: Path) -> list[dict]:
    """Raw pages, de-duplicated by page id (an interrupted run may repeat some)."""
    if not path.exists():
        sys.exit(f"{path} not found; run the fetch step first")
    pages: dict[int, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                page = json.loads(line)
                pages[page["pageid"]] = page
    return list(pages.values())


# --------------------------------------------------------------------------
# Step 2: citations
# --------------------------------------------------------------------------

SPLIT_TOKEN = "TGCITATIONSPLIT7F3A"
SPLIT = f"\n\n{SPLIT_TOKEN}\n\n"


def expanded_to_text(wikitext: str) -> str:
    if "[[:Template:" in wikitext:  # template does not exist on the wiki
        return ""
    return clean_inline(Renderer({}).render(mwparserfromhell.parse(wikitext)))


def expand_calls(client: WikiClient, calls: list[str]) -> list[str]:
    """Expand many template calls in one request; split the batch on mismatch."""
    data = client.call(
        {"action": "expandtemplates", "prop": "wikitext", "title": "Citation", "text": SPLIT.join(calls)},
        post=True,
    )
    parts = data["expandtemplates"]["wikitext"].split(SPLIT_TOKEN)
    if len(parts) == len(calls):
        return [expanded_to_text(part) for part in parts]
    if len(calls) == 1:
        return [""]
    middle = len(calls) // 2
    return expand_calls(client, calls[:middle]) + expand_calls(client, calls[middle:])


def resolve_citations(args: argparse.Namespace) -> None:
    raw_dir = args.out / "raw"
    cache_path = raw_dir / "citations.json"
    cache: dict[str, str] = load_json(cache_path, {})

    calls: Counter = Counter()
    for page in read_raw_pages(raw_dir / "pages.jsonl"):
        if page.get("disambiguation"):
            continue
        try:
            calls.update(citation_calls(page.get("wikitext", "")))
        except Exception as exc:  # malformed page; build will report it too
            log.debug("could not parse %r: %s", page["title"], exc)
    todo = [call for call, _ in calls.most_common() if call not in cache]
    log.info("%d distinct citation templates, %d cached, %d to expand", len(calls), len(calls) - len(todo), len(todo))
    if not todo:
        return

    client = WikiClient(args.delay, args.contact)
    for start in range(0, len(todo), args.citation_batch_size):
        batch = todo[start:start + args.citation_batch_size]
        cache.update(zip(batch, expand_calls(client, batch)))
        save_json(cache_path, cache)
        log.info("%6d / %d citations expanded", min(start + len(batch), len(todo)), len(todo))
    unresolved = sum(1 for call in calls if not cache.get(call))
    log.info("citations done (%d could not be expanded and will be shown as template names)", unresolved)


# --------------------------------------------------------------------------
# Step 3: build
# --------------------------------------------------------------------------


def build(args: argparse.Namespace) -> None:
    raw_dir = args.out / "raw"
    pages = read_raw_pages(raw_dir / "pages.jsonl")
    citations: dict[str, str] = load_json(raw_dir / "citations.json", {})
    if not citations:
        log.warning("no citation cache found; sources will show template names (run the citations step)")

    stats: Counter = Counter()
    unknown_templates: Counter = Counter()
    chunk_words: list[int] = []
    with (args.out / "pages.jsonl").open("w", encoding="utf-8") as pages_out, (
        args.out / "chunks.jsonl"
    ).open("w", encoding="utf-8") as chunks_out:
        for page in pages:
            if page.get("disambiguation"):
                stats["skipped_disambiguation"] += 1
                continue
            try:
                article = parse_article(page.get("wikitext", ""), citations, unknown_templates)
                chunks = article_chunks(page, article, args.max_words, args.overlap_words, args.min_words)
            except Exception as exc:
                log.warning("skipping %r: %s", page["title"], exc)
                stats["skipped_error"] += 1
                continue
            if not chunks:
                stats["skipped_empty"] += 1
                continue
            pages_out.write(json.dumps(article_record(page, article), ensure_ascii=False) + "\n")
            for chunk in chunks:
                chunks_out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                chunk_words.append(chunk["word_count"])
            stats["articles"] += 1
            stats["chunks"] += len(chunks)
            stats["chunks_with_sources"] += sum(1 for c in chunks if c["sources"])

    summary = {
        **stats,
        "words_total": sum(chunk_words),
        "words_per_chunk_avg": round(sum(chunk_words) / len(chunk_words), 1) if chunk_words else 0,
        "words_per_chunk_max": max(chunk_words, default=0),
        "dropped_templates_top": dict(unknown_templates.most_common(40)),
        "settings": {"max_words": args.max_words, "overlap_words": args.overlap_words, "min_words": args.min_words},
    }
    save_json(args.out / "build_stats.json", summary)
    log.info(
        "built %d chunks from %d articles (avg %.0f words); skipped %d disambiguation, %d empty, %d errors",
        stats["chunks"],
        stats["articles"],
        summary["words_per_chunk_avg"],
        stats["skipped_disambiguation"],
        stats["skipped_empty"],
        stats["skipped_error"],
    )
    log.info("wrote %s and %s", args.out / "chunks.jsonl", args.out / "pages.jsonl")


# --------------------------------------------------------------------------
# Step 4: corpus (articles in the format of the RAG pipeline in rag/corpus.py)
# --------------------------------------------------------------------------

DEFAULT_CORPUS_FILE = ROOT / "data" / "raw" / "tolkiengateway.jsonl"
# Same choices as scripts/download.py makes for the Fandom corpus: no adaptations,
# early drafts or trivia in the question-answering text.
CORPUS_SKIP_SECTIONS = SKIP_SECTIONS | {
    "notes",
    "portrayal in adaptations",
    "other versions of the legendarium",
    "other versions",
    "trivia",
    "appearances",
    "bibliography",
    "sources",
    "videos",
    "links",
}
CORPUS_MIN_CHARS = 200
# Pages about the real world (books, people, films, games, music, journals).
REAL_WORLD_INFOBOXES = {
    "book", "letter infobox", "song", "amonhen", "event card", "actor", "scene",
    "person infobox", "video game infobox", "mythlore", "convention", "author infobox",
    "board game infobox", "mallorn", "band", "artist infobox", "vtbox", "film infobox",
    "album", "journal", "journal issue", "other hands", "company infobox", "seven",
}
REAL_WORLD_CATEGORY = re.compile(
    r"^(People by name|Publications by title|Actors and actresses|Authors|Artists|Translators"
    r"|Albums|Songs|Magazines|Websites|Board games|Event cards|Tolkien Societies|Game designers"
    r"|Years \(real-world\)|Calendars \(real-world\))$"
    r"| cast$| scenes$|^Songs by |^Video Game |video games$| \(journal\)$"
)


def is_real_world(page: dict, article: Article) -> bool:
    if article.infobox_type in REAL_WORLD_INFOBOXES:
        return True
    return any(REAL_WORLD_CATEGORY.search(category) for category in page.get("categories", []))


def corpus_record(page: dict, article: Article) -> dict | None:
    """One article as rag/corpus.py expects it, or None if it is too short."""
    title = page["title"]
    base_url = page.get("url") or WIKI_URL + quote(title.replace(" ", "_"))
    sections = []
    if len(article.infobox) >= 2:
        facts, sources = finish_text(
            "\n".join(f"{infobox_label(k)}: {v}" for k, v in article.infobox.items()), article.sources
        )
        sections.append({"heading": "Key facts", "url": base_url, "text": facts, "sources": sources})
    for section in article.sections:
        if any(heading.lower() in CORPUS_SKIP_SECTIONS for heading in section.path):
            continue
        text, sources = finish_text("\n".join(section.paragraphs), article.sources)
        if not text:
            continue
        sections.append(
            {
                # Last heading only, like the Fandom export: rag/quiz.py matches
                # headings such as "History" or "Early life" exactly.
                "heading": section.path[-1] if section.path else "Introduction",
                "url": section_url(base_url, section.path) if section.on_page else base_url,
                "text": text,
                "sources": sources,  # extra field, ignored by rag/corpus.py
            }
        )
    if sum(len(s["text"]) for s in sections) < CORPUS_MIN_CHARS:
        return None
    return {
        "source": "tolkiengateway",
        "page_id": page["pageid"],
        "title": title,
        "url": base_url,
        "license": LICENSE,
        "real_world": is_real_world(page, article),
        "non_canon": article.adaptation_only,
        "sections": sections,
    }


def export_corpus(args: argparse.Namespace) -> None:
    raw_dir = args.out / "raw"
    pages = read_raw_pages(raw_dir / "pages.jsonl")
    citations: dict[str, str] = load_json(raw_dir / "citations.json", {})
    path: Path = args.corpus_file
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: Counter = Counter()
    with path.open("w", encoding="utf-8") as out:
        for page in pages:
            if page.get("disambiguation"):
                continue
            try:
                record = corpus_record(page, parse_article(page.get("wikitext", ""), citations))
            except Exception as exc:
                log.warning("skipping %r: %s", page["title"], exc)
                continue
            if record is None:
                stats["too_short"] += 1
                continue
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats["articles"] += 1
            stats["real_world"] += record["real_world"]
            stats["non_canon"] += record["non_canon"]
    log.info(
        "wrote %d articles to %s (%d real-world, %d non-canon, %d too short to keep)",
        stats["articles"], path, stats["real_world"], stats["non_canon"], stats["too_short"],
    )
    log.info("run 'python scripts/build_index.py' to add them to the search index")


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")

    network = argparse.ArgumentParser(add_help=False)
    network.add_argument(
        "--delay", type=float, default=1.0, help="seconds between API requests (default: 1.0; please don't go lower)"
    )
    network.add_argument(
        "--contact",
        default=os.environ.get("TG_CONTACT"),
        help="email or URL added to the User-Agent so the wiki admins can reach you (or set TG_CONTACT)",
    )

    fetch_opts = argparse.ArgumentParser(add_help=False)
    fetch_opts.add_argument("--limit", type=int, default=0, help="stop after about N articles (for testing)")
    fetch_opts.add_argument("--restart", action="store_true", help="discard downloaded pages and start over")
    fetch_opts.add_argument("--start-from", metavar="TITLE", help="start a fresh download at this title")
    fetch_opts.add_argument(
        "--batch-size", type=int, default=50, choices=range(1, 51), metavar="1-50", help="articles per request"
    )

    citation_opts = argparse.ArgumentParser(add_help=False)
    citation_opts.add_argument(
        "--citation-batch-size", type=int, default=100, help="citations expanded per request (default: 100)"
    )

    build_opts = argparse.ArgumentParser(add_help=False)
    build_opts.add_argument("--max-words", type=int, default=300, help="maximum words per chunk (default: 300)")
    build_opts.add_argument(
        "--overlap-words", type=int, default=50, help="words repeated from the previous chunk (default: 50)"
    )
    build_opts.add_argument("--min-words", type=int, default=5, help="drop chunks shorter than this (default: 5)")

    corpus_opts = argparse.ArgumentParser(add_help=False)
    corpus_opts.add_argument(
        "--corpus-file",
        type=Path,
        default=DEFAULT_CORPUS_FILE,
        help="where to write the articles for the RAG index (default: data/raw/tolkiengateway.jsonl)",
    )

    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], epilog="Run '<command> --help' for the options of each step."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", parents=[common, network, fetch_opts], help="download article wikitext")
    sub.add_parser("citations", parents=[common, network, citation_opts], help="expand citation templates")
    sub.add_parser("build", parents=[common, build_opts], help="clean and chunk the articles (offline)")
    sub.add_parser(
        "corpus", parents=[common, corpus_opts], help="write articles for the RAG index in data/raw/ (offline)"
    )
    sub.add_parser(
        "all",
        parents=[common, network, fetch_opts, citation_opts, build_opts, corpus_opts],
        help="fetch, citations, build, corpus",
    )
    args = parser.parse_args(argv)
    if hasattr(args, "max_words") and not 0 <= args.overlap_words < args.max_words:
        parser.error("--overlap-words must be at least 0 and smaller than --max-words")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    try:
        if args.command in ("fetch", "all"):
            fetch(args)
        if args.command in ("citations", "all"):
            resolve_citations(args)
        if args.command in ("build", "all"):
            build(args)
        if args.command in ("corpus", "all"):
            export_corpus(args)
    except KeyboardInterrupt:
        log.info("interrupted; progress is saved, run the same command again to resume")
        return 130
    except (RuntimeError, requests.RequestException) as exc:
        log.error("%s", exc)
        log.error("progress is saved; wait a few minutes and run the same command again to resume")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
