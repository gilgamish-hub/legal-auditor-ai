import re
from src.utils.config import MIN_CLAUSE_CHARS

# A clause ends at a blank line, or at a full stop / semicolon that is followed by
# a new sentence. The lookbehind avoids splitting after initials such as "U.S."
BOUNDARY = re.compile(r"\n\s*\n|(?<![A-Z]\.)(?<=[.;])\s+(?=[A-Z0-9\"“])")


def clean_text(text):
    # Contracts are full of line breaks and runs of spaces from the original layout
    return " ".join(text.split())


def split_with_offsets(text):
    """Returns (start, end) positions of each clause in the original text."""
    pieces = []
    start = 0

    for match in BOUNDARY.finditer(text):
        pieces.append((start, match.start()))
        start = match.end()

    pieces.append((start, len(text)))

    return [(s, e) for s, e in pieces if len(clean_text(text[s:e])) > MIN_CLAUSE_CHARS]


def split_clauses(text):
    return [clean_text(text[s:e]) for s, e in split_with_offsets(text)]
