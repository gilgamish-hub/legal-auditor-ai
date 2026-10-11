"""Clause splitting: the offsets the reader relies on must point at the real text."""

from src.utils.text import clean_text, split_clauses, split_with_offsets
from src.utils.config import MIN_CLAUSE_CHARS

CONTRACT = (
    "This Agreement is governed by the laws of the State of New York. "
    "Either party may terminate this Agreement upon thirty (30) days notice.\n\n"
    "The Licensee shall not assign this Agreement without prior written consent. "
    "Payments are due within 45 days of invoice."
)


def test_offsets_point_at_the_clause_in_the_original_text():
    for start, end in split_with_offsets(CONTRACT):
        assert clean_text(CONTRACT[start:end]) in [c for c in split_clauses(CONTRACT)]


def test_offsets_are_ordered_and_do_not_overlap():
    spans = split_with_offsets(CONTRACT)

    assert spans == sorted(spans)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))


def test_a_blank_line_and_a_sentence_end_both_split():
    clauses = split_clauses(CONTRACT)

    assert len(clauses) == 4
    assert clauses[0].startswith("This Agreement is governed")
    assert clauses[2].startswith("The Licensee shall not assign")


def test_an_abbreviation_does_not_split_a_clause():
    text = ("The Supplier shall comply with all U.S. federal export regulations "
            "applicable to the Products delivered under this Agreement.")

    assert len(split_clauses(text)) == 1


def test_short_fragments_are_dropped():
    text = "Yes. " + "This clause is long enough to survive the minimum length filter."
    clauses = split_clauses(text)

    assert all(len(c) > MIN_CLAUSE_CHARS for c in clauses)
    assert len(clauses) == 1


def test_layout_whitespace_is_collapsed():
    assert clean_text("Line one\n   Line  two\t\tLine three") == "Line one Line two Line three"
