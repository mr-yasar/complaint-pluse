"""Stdlib-only email noise cleaner preserving IT diagnostic tokens and raw PII."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser

_KNOWN_HTML_TAGS: frozenset[str] = frozenset(
    {
        "html",
        "body",
        "div",
        "span",
        "p",
        "br",
        "a",
        "table",
        "tr",
        "td",
        "th",
        "thead",
        "tbody",
        "tfoot",
        "ul",
        "ol",
        "li",
        "style",
        "script",
        "head",
        "noscript",
        "meta",
        "link",
        "title",
        "b",
        "strong",
        "i",
        "em",
        "u",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "font",
        "img",
        "hr",
        "blockquote",
        "pre",
        "code",
        "header",
        "footer",
        "section",
        "article",
    }
)
_DISCARD_TAGS: frozenset[str] = frozenset({"script", "style", "head", "noscript"})
_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "hr",
        "pre",
        "header",
        "footer",
        "section",
        "article",
    }
)
_CELL_TAGS: frozenset[str] = frozenset({"td", "th"})

_KNOWN_HTML_TAG_RE = re.compile(
    r"</?(?:" + "|".join(sorted(_KNOWN_HTML_TAGS)) + r")(?:\s[^>]*)?>",
    re.IGNORECASE,
)
_HTML_ENTITY_RE = re.compile(r"&(?:[a-zA-Z]{2,10}|#\d+|#x[0-9a-fA-F]+);")

_OUTLOOK_DIVIDER_RE = re.compile(
    r"(?im)^(?:-{3,}\s*Original Message\s*-{3,}|_{5,}\s*)\s*$"
)
_OUTLOOK_HEADER_BLOCK_RE = re.compile(
    r"(?im)^From:\s+.+\n(?:Sent|Date):\s+.+\nTo:\s+.+"
)
_GMAIL_SINGLE_REPLY_RE = re.compile(
    r"(?im)^On\s+[^\n]{5,160}?\bwrote:\s*$"
)
_GMAIL_WRAPPED_REPLY_RE = re.compile(
    r"(?im)^On\s+[^\n]{5,120}\n[^\n]{0,100}?\bwrote:\s*$"
)
_QUOTED_LINE_RE = re.compile(r"(?m)^\s*>+.*(?:\n|$)")

_DISCLAIMER_RE = re.compile(
    r"(?im)^(?:[-=_*\s]*\n)?(?:"
    r"CONFIDENTIALITY\s+NOTICE\b"
    r"|This\s+(?:e-?mail|message)\s+and\s+any\s+attachments?\s+(?:are|is)\s+confidential\b"
    r"|DISCLAIMER:\s*The\s+information\s+contained\s+in\s+this\s+(?:e-?mail|message)\b"
    r"|Please\s+consider\s+the\s+environment\s+before\s+printing\b"
    r").*$"
)

_STRONG_SIGNOFF_RE = re.compile(
    r"(?i)^(?:"
    r"(?:best|kind|warm|with)\s+regards"
    r"|thanks\s+(?:and|&)\s+regards"
    r"|regards"
    r"|sincerely"
    r"|cheers"
    r"|yours\s+(?:truly|sincerely|faithfully)"
    r"|sent\s+from\s+(?:my\s+(?:iphone|ipad|android|mobile)|outlook)"
    r")[!,.:\s]*$|^--\s*$"
)
_SOFT_SIGNOFF_RE = re.compile(r"(?i)^(?:thanks|thank\s+you)[!,.:\s]*$")

_SUBJECT_PREFIX_RE = re.compile(r"^(?:(?:re|fw|fwd)\s*:\s*)+", re.IGNORECASE)
_INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u00ad]")


@dataclass(frozen=True)
class CleaningStats:
    """Audit flags and character lengths produced during email cleaning."""

    original_len: int
    cleaned_len: int
    html_stripped: bool
    reply_chain_removed: bool
    signature_removed: bool
    disclaimer_removed: bool


class _SafeEmailHTMLParser(HTMLParser):
    """HTMLParser that removes markup/scripts safely while keeping non-HTML <tokens>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._discard_depth: int = 0
        self._last_was_newline: bool = True

    def _emit_newline(self, force: bool = False) -> None:
        if self._discard_depth > 0:
            return
        if force or not self._last_was_newline:
            self._chunks.append("\n")
            self._last_was_newline = True

    def _emit_space(self) -> None:
        if self._discard_depth > 0:
            return
        if self._chunks and not self._chunks[-1].endswith((" ", "\n")):
            self._chunks.append(" ")
            self._last_was_newline = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in _DISCARD_TAGS:
            self._discard_depth += 1
            return
        if self._discard_depth > 0:
            return
        if low == "br":
            self._emit_newline(force=True)
        elif low in _BLOCK_TAGS:
            self._emit_newline()
        elif low in _CELL_TAGS:
            self._emit_space()
        elif low not in _KNOWN_HTML_TAGS:
            raw = self.get_starttag_text() or f"<{tag}>"
            self._chunks.append(raw)
            self._last_was_newline = False

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _DISCARD_TAGS:
            if self._discard_depth > 0:
                self._discard_depth -= 1
            return
        if self._discard_depth > 0:
            return
        if low in _BLOCK_TAGS:
            self._emit_newline()
        elif low in _CELL_TAGS:
            self._emit_space()
        elif low not in _KNOWN_HTML_TAGS:
            self._chunks.append(f"</{tag}>")
            self._last_was_newline = False

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if self._discard_depth > 0 or low in _DISCARD_TAGS:
            return
        if low in ("br", "hr"):
            self._emit_newline(force=low == "br")
        elif low not in _KNOWN_HTML_TAGS:
            raw = self.get_starttag_text() or f"<{tag}/>"
            self._chunks.append(raw)
            self._last_was_newline = False

    def handle_data(self, data: str) -> None:
        if self._discard_depth > 0 or not data:
            return
        cleaned = data.replace("\xa0", " ")
        self._chunks.append(cleaned)
        if cleaned:
            self._last_was_newline = cleaned.endswith("\n")

    def get_text(self) -> str:
        return "".join(self._chunks).strip()


def _strip_invisible(text: str) -> str:
    """Remove BOM/zero-width/soft-hyphen artifacts and normalize NBSP."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text).replace("\xa0", " ")
    return unicodedata.normalize("NFKC", cleaned).replace("\r\n", "\n").replace("\r", "\n")


def strip_html(text: str) -> tuple[str, bool]:
    """Strip real HTML tags/entities while preserving non-HTML angle-bracket tokens."""
    if not text:
        return "", False

    has_known_tags = bool(_KNOWN_HTML_TAG_RE.search(text))
    has_entities = bool(_HTML_ENTITY_RE.search(text))

    if not has_known_tags and not has_entities:
        return text, False

    if not has_known_tags:
        unescaped = html.unescape(text).replace("\xa0", " ")
        return unescaped, unescaped != text

    parser = _SafeEmailHTMLParser()
    parser.feed(text)
    parser.close()
    stripped = parser.get_text()
    return stripped, stripped != text


def strip_reply_chains(text: str) -> tuple[str, bool]:
    """Truncate Outlook/Gmail reply history and strip inline '>' quotes with empty-guard."""
    if not text:
        return "", False

    working = text
    earliest_idx: int | None = None
    for pattern in (
        _OUTLOOK_DIVIDER_RE,
        _OUTLOOK_HEADER_BLOCK_RE,
        _GMAIL_SINGLE_REPLY_RE,
        _GMAIL_WRAPPED_REPLY_RE,
    ):
        match = pattern.search(working)
        if match is not None:
            if earliest_idx is None or match.start() < earliest_idx:
                earliest_idx = match.start()

    changed = False
    if earliest_idx is not None:
        head = working[:earliest_idx]
        if head.strip():
            working = head
            changed = True

    without_quotes = _QUOTED_LINE_RE.sub("", working)
    if without_quotes != working:
        working = without_quotes
        changed = True

    return working.strip(), changed


def strip_disclaimers_and_signatures(text: str) -> tuple[str, bool, bool]:
    """Remove trailing legal disclaimers and tail-guarded sign-off blocks."""
    if not text:
        return "", False, False

    working = text
    disclaimer_removed = False
    signature_removed = False

    disc_match = _DISCLAIMER_RE.search(working)
    if disc_match is not None:
        candidate = working[: disc_match.start()].strip()
        if candidate:
            working = candidate
            disclaimer_removed = True

    lines = working.split("\n")
    n_lines = len(lines)
    strong_start = max(1, n_lines - 8)
    soft_start = max(1, n_lines - 5)

    cut_idx: int | None = None
    for idx in range(strong_start, n_lines):
        stripped_line = lines[idx].strip()
        if not stripped_line:
            continue
        if _STRONG_SIGNOFF_RE.match(stripped_line):
            cut_idx = idx
            break
        if idx >= soft_start and _SOFT_SIGNOFF_RE.match(stripped_line):
            cut_idx = idx
            break

    if cut_idx is not None:
        head = "\n".join(lines[:cut_idx]).strip()
        if head:
            working = head
            signature_removed = True

    return working, disclaimer_removed, signature_removed


def normalize_whitespace(text: str) -> str:
    """Normalize invisible Unicode chars, NFKC form, horizontal spaces, and blank lines."""
    if not text:
        return ""
    cleaned = _strip_invisible(text)
    normalized_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(normalized_lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", joined)
    return collapsed.strip()


def clean_email_text_with_stats(text: str | None) -> tuple[str, CleaningStats]:
    """Clean email body text and return (cleaned_text, CleaningStats)."""
    if text is None:
        return "", CleaningStats(0, 0, False, False, False, False)

    raw = str(text)
    original_len = len(raw)
    if not raw.strip():
        return "", CleaningStats(original_len, 0, False, False, False, False)

    pre_norm = _strip_invisible(raw)
    after_html, html_stripped = strip_html(pre_norm)
    after_replies, reply_removed = strip_reply_chains(after_html)
    after_sigs, disc_removed, sig_removed = strip_disclaimers_and_signatures(after_replies)
    final_text = normalize_whitespace(after_sigs)

    stats = CleaningStats(
        original_len=original_len,
        cleaned_len=len(final_text),
        html_stripped=html_stripped,
        reply_chain_removed=reply_removed,
        signature_removed=sig_removed,
        disclaimer_removed=disc_removed,
    )
    return final_text, stats


def clean_email_text(text: str | None) -> str:
    """Clean email body text using the full deterministic stdlib pipeline."""
    cleaned, _ = clean_email_text_with_stats(text)
    return cleaned


def clean_subject_and_body(subject: str | None, body: str | None) -> tuple[str, str]:
    """Clean and normalize email subject (single-line, Re:/Fwd: stripped) and body."""
    raw_subj = "" if subject is None else str(subject)
    subj_pre = _strip_invisible(raw_subj)
    subj_no_html, _ = strip_html(subj_pre)
    subj_single = re.sub(r"\s+", " ", subj_no_html).strip()
    subj_no_prefix = _SUBJECT_PREFIX_RE.sub("", subj_single).strip()
    clean_subj = subj_no_prefix if subj_no_prefix else subj_single
    clean_body = clean_email_text(body)
    return clean_subj, clean_body
