"""Fetch and normalize long-form story text without third-party dependencies."""

from __future__ import annotations

import re
import urllib.request
from html.parser import HTMLParser


_BLOCK_TAGS = {
    "article",
    "blockquote",
    "br",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
    "li",
    "p",
    "section",
    "table",
    "td",
    "th",
    "tr",
}
_SKIP_TAGS = {"button", "form", "nav", "noscript", "script", "style", "svg"}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_SKIP_CLASSES = {
    "creditBottomRate",
    "creditButton",
    "creditRate",
    "footer-wikiwalk-nav",
    "licensebox",
    "page-rate-widget-box",
}


def normalize_story_text(text: str) -> str:
    """Normalize whitespace while retaining paragraph and table-row boundaries."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


class MainContentHTMLParser(HTMLParser):
    """Extract visible text from a page's main article container.

    Wikidot pages use ``id="page-content"``. Generic article/main elements are
    accepted as fallbacks so the same ingestion path can be used for pasted
    exports from other story sites.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._target_depth = 0
        self._skip_depth = 0
        self._found_explicit_target = False
        self._parts: list[str] = []

    @staticmethod
    def _attrs(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {key: value or "" for key, value in attrs}

    @staticmethod
    def _classes(value: str) -> set[str]:
        return {item for item in value.split() if item}

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        tag = tag.lower()
        attributes = self._attrs(attrs)
        classes = self._classes(attributes.get("class", ""))

        starts_target = attributes.get("id") == "page-content"
        if not self._found_explicit_target and tag in {"article", "main"}:
            starts_target = True
        if starts_target and self._target_depth == 0:
            self._found_explicit_target = attributes.get("id") == "page-content"
            self._target_depth = 1
        elif self._target_depth and tag not in _VOID_TAGS:
            self._target_depth += 1

        if self._target_depth:
            if self._skip_depth:
                self._skip_depth += 1
            elif tag in _SKIP_TAGS or classes.intersection(_SKIP_CLASSES):
                self._skip_depth = 1
            elif tag in _BLOCK_TAGS:
                self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if not self._target_depth:
            return
        if self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")
        self._target_depth -= 1

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        if self._target_depth and not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return normalize_story_text("".join(self._parts))


def extract_main_text(html: str) -> str:
    parser = MainContentHTMLParser()
    parser.feed(html)
    parser.close()
    text = parser.text()
    if not text:
        raise ValueError("HTML contains no #page-content, <article>, or <main> text")
    return text


def fetch_story_text(
    url: str,
    *,
    timeout_seconds: int = 30,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    """Download one HTML or plain-text document and return normalized story text."""

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "SCAPE-long-story-graph-experiment/1.0 "
                "(research; source attribution preserved)"
            )
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        payload = response.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise ValueError(f"source exceeds {max_bytes} bytes")
        content_type = response.headers.get_content_type()
        charset = response.headers.get_content_charset() or "utf-8"
    decoded = payload.decode(charset, errors="replace")
    if content_type in {"text/html", "application/xhtml+xml"}:
        return extract_main_text(decoded)
    return normalize_story_text(decoded)
