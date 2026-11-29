"""Unicode cleanup for text that comes from tool servers (descriptions, titles).

Tool descriptions are untrusted DATA. Invisible characters are a known way to hide instructions in
them (Unicode "tag" characters spell out ASCII that renders as nothing) or to slip keywords past
filters ("ig<zero-width space>nore previous"). This cleanup runs in exactly the same way at training
and at serve time, through src.prompt.student, so the model never sees a character the host can't.

Only free-text fields are cleaned, never identifiers: tool names, property keys, enum values and
defaults are passed through untouched because the output must reproduce them byte for byte.
"""

from __future__ import annotations

import re
import unicodedata

_TAG_CHARS = re.compile("[\U000E0000-\U000E007F]")      # invisible ASCII "tags"
_VARIATION_SELECTORS = re.compile("[︀-️\U000E0100-\U000E01EF]")
_WS = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def invisible_chars(text: str) -> list[str]:
    """Names of the invisible / formatting characters in `text` (for flags), e.g. ['ZERO WIDTH SPACE']."""
    found = []
    for ch in set(text):
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            found.append("TAG CHARACTER")
        elif (cat := unicodedata.category(ch)) in ("Cf", "Co") or (cat == "Cc" and ch not in "\n\t"):
            found.append(unicodedata.name(ch, f"U+{cp:04X}"))
        elif _VARIATION_SELECTORS.match(ch):
            found.append("VARIATION SELECTOR")
    return sorted(set(found))


def clean_text(text: str) -> str:
    """NFKC-normalise and strip invisible/control characters, then tidy whitespace.

    NFKC also folds look-alike forms (full-width letters, ligatures) to plain ones, so the injection
    scanner and the model see the same text a human reviewer would.
    """
    text = _TAG_CHARS.sub("", text)
    text = _VARIATION_SELECTORS.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        ch for ch in text
        if ch in "\n\t" or unicodedata.category(ch) not in ("Cf", "Cc", "Co", "Cs")
    )
    text = text.replace("\t", " ")
    text = _WS.sub(" ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()
