"""Read Os Lusíadas from the Project Gutenberg text into stanzas.

Known quirks of this edition (Project Gutenberg eBook #3333), handled here:
- Canto III prints the number "22" twice; the first is stanza 21, so stanzas are
  numbered by position.
- Three editor's headings are glued to the verses ("Informações. A Ilha de
  Moçambique." closes I.53 and introduces I.54; "--Morte de Inês de Castro" opens
  III.130; "Fala do Samorim ao Gama" opens VIII.61). They become stanza titles.
- VII.15 has only 7 verses (the edition omits "Onde vem semear de Cristo a lei,").
  It is kept as printed.
"""

import re
from dataclasses import dataclass

CANTO_NAMES = (
    "Primeiro",
    "Segundo",
    "Terceiro",
    "Quarto",
    "Quinto",
    "Sexto",
    "Sétimo",
    "Oitavo",
    "Nono",
    "Décimo",
)
ROMAN_NUMERALS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
CANTO_HEADINGS ={f"Canto {name}": number for number, name in enumerate(CANTO_NAMES, start=1)}

VERSES_PER_STANZA = 8

_NUMBER_LINE =re.compile(r"^\d+$")
_START_MARKER = re.compile(r"^\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)
_END_MARKER = re.compile(r"^\*\*\* END OF THE PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)
# The edition closes the poem with "-----oOo-----" followed by "Final de Os Lusíadas".
_POEM_END = re.compile(r"^-+oOo-+\s*$", re.MULTILINE)


def _poem_body(text: str) -> str:
    """Keep only the poem: between the Gutenberg markers and before the "oOo" separator.

    Each boundary is optional, so plain text without the Gutenberg wrapper also works.
    """
    if start := _START_MARKER.search(text):
        text = text[start.end() :]
    if end := _END_MARKER.search(text):
        text = text[: end.start()]
    if separator := _POEM_END.search(text):
        text = text[: separator.start()]
    return text


@dataclass(frozen=True)
class Stanza:
    canto: int
    number: int
    verses: tuple[str, ...]
    title: str | None = None
    """Editor's heading printed with the stanza in this edition, if any."""

    @property
    def id(self) -> str:
        """Stable identifier, e.g. "5-39"."""
        return f"{self.canto}-{self.number}"

    @property
    def reference(self) -> str:
        """Human-readable reference in Portuguese, e.g. "Canto V, estância 39"."""
        return f"Canto {ROMAN_NUMERALS[self.canto - 1]}, estância {self.number}"


def parse_stanzas(text: str) -> list[Stanza]:
    """Return the poem's stanzas in reading order.

    Stanzas are numbered by their position within the canto, not by the printed
    number, because this edition prints "22" twice in Canto III.
    """
    stanzas: list[Stanza] = []
    pending_title: str | None = None
    for canto, lines in _stanza_blocks(_poem_body(text)):
        title, verses, next_title = _split_editor_title(lines)
        number = 1 if not stanzas or stanzas[-1].canto != canto else stanzas[-1].number + 1
        stanzas.append(Stanza(canto, number, tuple(verses), title or pending_title))
        pending_title = next_title
    return stanzas


def _stanza_blocks(body: str) -> list[tuple[int, list[str]]]:
    """Group the non-empty lines that follow each stanza-number line, tagged with their canto."""
    blocks: list[tuple[int, list[str]]] = []
    canto = 0
    lines: list[str] | None = None
    for raw in body.splitlines():
        line = raw.strip()
        if line in CANTO_HEADINGS:
            canto = CANTO_HEADINGS[line]
            lines = None
        elif canto and _NUMBER_LINE.match(line):
            lines = []
            blocks.append((canto, lines))
        elif line and lines is not None:
            lines.append(line)
    return blocks


def _split_editor_title(lines: list[str]) -> tuple[str | None, list[str], str | None]:
    """Separate an editor's heading glued to a stanza's verses.

    Returns (title of this stanza, verses, title of the next stanza). A heading that
    opens the stanza starts with "--" or precedes a verse that opens a quotation; a
    heading that closes the stanza introduces the next one. Stanzas have at most 8
    verses, so only blocks with extra lines can hold a heading.
    """
    if len(lines) <= VERSES_PER_STANZA:
        return None, lines, None
    first, second = lines[0], lines[1]
    if first.startswith("--") or (second.startswith('"') and not first.startswith('"')):
        return first.lstrip("-").strip(), lines[1:], None
    return None, lines[:-1], lines[-1]
