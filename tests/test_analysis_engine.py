"""Tests for the hierarchical linguistic analysis engine."""

from dataclasses import replace

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from rapidfuzz.distance import Levenshtein

from asr_error_toolkit.analysis import (
    count_alignment_operations,
    analyse_sequence,
    analyse_characters,
    analyse_words,
    analyse_word_details,
)

from asr_error_toolkit.analysis_types import ErrorCounts

from asr_error_toolkit.sequence_alignment import (
    AlignmentStep,
    align_sequences,
)


# Alignment operation counting


def test_count_all_operation_types():
    alignment = [
        AlignmentStep(
            reference="a",
            hypothesis="a",
            operation="equal",
            reference_index=0,
            hypothesis_index=0,
        ),
        AlignmentStep(
            reference="b",
            hypothesis="c",
            operation="substitute",
            reference_index=1,
            hypothesis_index=1,
        ),
        AlignmentStep(
            reference="d",
            hypothesis=None,
            operation="delete",
            reference_index=2,
            hypothesis_index=None,
        ),
        AlignmentStep(
            reference=None,
            hypothesis="e",
            operation="insert",
            reference_index=None,
            hypothesis_index=2,
        ),
    ]

    assert count_alignment_operations(
        alignment
    ) == ErrorCounts(
        substitutions=1,
        deletions=1,
        insertions=1,
        hits=1,
    )


def test_count_empty_alignment():
    assert count_alignment_operations(
        []
    ) == ErrorCounts()


def test_invalid_alignment_operation():
    step = AlignmentStep(
        reference="a",
        hypothesis="b",
        operation="invalid",
        reference_index=0,
        hypothesis_index=0,
    )

    with pytest.raises(
        ValueError,
        match="Unsupported alignment operation",
    ):
        count_alignment_operations([step])


# Generic sequence analysis


@pytest.mark.parametrize(
    "reference, hypothesis, expected",
    [
        (
            ["a", "b"],
            ["a", "b"],
            ErrorCounts(hits=2),
        ),
        (
            ["a", "b"],
            ["a", "c"],
            ErrorCounts(substitutions=1, hits=1),
        ),
        (
            ["a", "b"],
            ["b"],
            ErrorCounts(deletions=1, hits=1),
        ),
        (
            ["a"],
            ["a", "b"],
            ErrorCounts(insertions=1, hits=1),
        ),
        (
            [],
            ["a", "b"],
            ErrorCounts(insertions=2),
        ),
        (
            ["a", "b"],
            [],
            ErrorCounts(deletions=2),
        ),
        (
            [],
            [],
            ErrorCounts(),
        ),
        (
            [1, 2, 3],
            [1, 3],
            ErrorCounts(deletions=1, hits=2),
        ),
        (
            ["ngi", "ya", "ba", "thand", "a"],
            ["ngi", "ya", "m", "thand", "a"],
            ErrorCounts(substitutions=1, hits=4),
        ),
        (
            ["t\u02b0", "a"],
            ["t", "a"],
            ErrorCounts(substitutions=1, hits=1),
        ),
    ],
)
def test_generic_sequence_analysis(
    reference,
    hypothesis,
    expected,
):
    result = analyse_sequence(
        reference,
        hypothesis,
    )

    assert result.reference == tuple(reference)
    assert result.hypothesis == tuple(hypothesis)

    assert result.counts == expected

    assert result.alignment == tuple(
        align_sequences(
            reference,
            hypothesis,
        )
    )


def test_sequence_snapshots():
    reference = ["a", "b"]
    hypothesis = ["a", "c"]

    result = analyse_sequence(
        reference,
        hypothesis,
    )

    reference.append("d")
    hypothesis.clear()

    assert result.reference == ("a", "b")
    assert result.hypothesis == ("a", "c")


@pytest.mark.parametrize(
    "reference, hypothesis",
    [
        ([None], ["a"]),
        (["a"], [None]),
    ],
)
def test_none_tokens_rejected(
    reference,
    hypothesis,
):
    with pytest.raises(ValueError):
        analyse_sequence(
            reference,
            hypothesis,
        )


@pytest.mark.parametrize(
    "reference_units, hypothesis_units, message",
    [
        (
            2,
            1,
            "Reference token count",
        ),
        (
            1,
            2,
            "Hypothesis token count",
        ),
    ],
)
def test_alignment_count_integrity_guard(
    monkeypatch,
    reference_units,
    hypothesis_units,
    message,
):
    monkeypatch.setattr(
        "asr_error_toolkit.analysis.align_sequences",
        lambda reference, hypothesis: [
            AlignmentStep(
                reference="a",
                hypothesis="a",
                operation="equal",
                reference_index=0,
                hypothesis_index=0,
            )
        ],
    )

    with pytest.raises(
        RuntimeError,
        match=message,
    ):
        analyse_sequence(
            ["a"] * reference_units,
            ["a"] * hypothesis_units,
        )


# Character analysis


@pytest.mark.parametrize(
    "reference, hypothesis, expected",
    [
        (
            "umlando",
            "mlando",
            ErrorCounts(deletions=1, hits=6),
        ),
        (
            "umlando",
            "umlandu",
            ErrorCounts(substitutions=1, hits=6),
        ),
        (
            "umlando",
            "ummlando",
            ErrorCounts(insertions=1, hits=7),
        ),
        (
            "umlando",
            "mlnd",
            ErrorCounts(deletions=3, hits=4),
        ),
        (
            "umlando",
            "umlando",
            ErrorCounts(hits=7),
        ),
        (
            "umlando",
            "",
            ErrorCounts(deletions=7),
        ),
        (
            "",
            "umlando",
            ErrorCounts(insertions=7),
        ),
        (
            "",
            "",
            ErrorCounts(),
        ),
        (
            "a",
            "abcd",
            ErrorCounts(insertions=3, hits=1),
        ),
        (
            "MOLO",
            "molo",
            ErrorCounts(substitutions=4),
        ),
        (
            "\u01c0\u01c1\u01c3",
            "\u01c0\u01c1\u01c3",
            ErrorCounts(hits=3),
        ),
        (
            "e\u0301",
            "e",
            ErrorCounts(deletions=1, hits=1),
        ),
        (
            "t\u02b0",
            "t",
            ErrorCounts(deletions=1, hits=1),
        ),
    ],
)
def test_character_analysis(
    reference,
    hypothesis,
    expected,
):
    result = analyse_characters(
        reference,
        hypothesis,
    )

    assert result.reference == tuple(reference)
    assert result.hypothesis == tuple(hypothesis)
    assert result.counts == expected


def test_character_analysis_with_spaces():
    result = analyse_characters(
        "kwazulu natal",
        "kwazulunatal",
        include_spaces=True,
    )

    assert result.counts == ErrorCounts(
        deletions=1,
        hits=12,
    )

    assert result.error_rate == pytest.approx(
        1 / 13
    )


def test_character_analysis_without_spaces():
    result = analyse_characters(
        "kwazulu natal",
        "kwazulunatal",
        include_spaces=False,
    )

    assert result.counts == ErrorCounts(
        hits=12,
    )

    assert result.error_rate == 0.0


def test_only_ascii_spaces_removed():
    result = analyse_characters(
        "a \tb\n",
        "a\tb\n",
        include_spaces=False,
    )

    assert result.reference == tuple("a\tb\n")
    assert result.hypothesis == tuple("a\tb\n")

    assert result.counts == ErrorCounts(
        hits=4,
    )


def test_character_analysis_preserves_punctuation():
    result = analyse_characters(
        "molo!",
        "molo",
    )

    assert result.counts == ErrorCounts(
        deletions=1,
        hits=4,
    )


@pytest.mark.parametrize(
    "reference, hypothesis",
    [
        (None, "molo"),
        ("molo", None),
        (123, "molo"),
        ("molo", ["molo"]),
    ],
)
def test_invalid_character_inputs(
    reference,
    hypothesis,
):
    with pytest.raises(TypeError):
        analyse_characters(
            reference,
            hypothesis,
        )


@pytest.mark.parametrize(
    "include_spaces",
    [None, 1, 0, "False"],
)
def test_invalid_space_option(include_spaces):
    with pytest.raises(TypeError):
        analyse_characters(
            "molo",
            "molo",
            include_spaces=include_spaces,
        )


# Word analysis


@pytest.mark.parametrize(
    "reference, hypothesis, expected",
    [
        (
            "umlando omningi wezindawo",
            "mlando omningi wezindawu",
            ErrorCounts(substitutions=2, hits=1),
        ),
        (
            "umlando omningi wezindawo",
            "mlando omning wezindawu",
            ErrorCounts(substitutions=3),
        ),
        (
            "molo unjani namhlanje",
            "molo namhlanje",
            ErrorCounts(deletions=1, hits=2),
        ),
        (
            "molo namhlanje",
            "molo unjani namhlanje",
            ErrorCounts(insertions=1, hits=2),
        ),
        (
            "molo unjani",
            "molo unjani",
            ErrorCounts(hits=2),
        ),
        (
            "molo unjani",
            "",
            ErrorCounts(deletions=2),
        ),
        (
            "",
            "molo unjani",
            ErrorCounts(insertions=2),
        ),
        (
            "",
            "",
            ErrorCounts(),
        ),
        (
            "molo",
            "molo unjani namhlanje",
            ErrorCounts(insertions=2, hits=1),
        ),
        (
            "  molo\tunjani\nnamhlanje ",
            "molo unjani namhlanje",
            ErrorCounts(hits=3),
        ),
        (
            "MOLO",
            "molo",
            ErrorCounts(substitutions=1),
        ),
    ],
)
def test_word_analysis(
    reference,
    hypothesis,
    expected,
):
    result = analyse_words(
        reference,
        hypothesis,
    )

    assert result.reference == tuple(
        reference.split()
    )

    assert result.hypothesis == tuple(
        hypothesis.split()
    )

    assert result.counts == expected


def test_consecutive_substitutions_remain_individual():
    result = analyse_words(
        "umlando omningi wezindawo",
        "mlando omning wezindawu",
    )

    assert len(result.alignment) == 3

    assert all(
        step.operation == "substitute"
        for step in result.alignment
    )

    assert [
        step.reference_index
        for step in result.alignment
    ] == [0, 1, 2]

    assert [
        step.hypothesis_index
        for step in result.alignment
    ] == [0, 1, 2]


def test_word_deletion_indices():
    result = analyse_words(
        "molo unjani namhlanje",
        "molo namhlanje",
    )

    step = result.alignment[1]

    assert step.operation == "delete"
    assert step.reference == "unjani"
    assert step.hypothesis is None
    assert step.reference_index == 1
    assert step.hypothesis_index is None


def test_word_insertion_indices():
    result = analyse_words(
        "molo namhlanje",
        "molo unjani namhlanje",
    )

    step = result.alignment[1]

    assert step.operation == "insert"
    assert step.reference is None
    assert step.hypothesis == "unjani"
    assert step.reference_index is None
    assert step.hypothesis_index == 1


@pytest.mark.parametrize(
    "reference, hypothesis",
    [
        (None, "molo"),
        ("molo", None),
        (123, "molo"),
        ("molo", ["molo"]),
    ],
)
def test_invalid_word_inputs(
    reference,
    hypothesis,
):
    with pytest.raises(TypeError):
        analyse_words(
            reference,
            hypothesis,
        )


# Nested word and character analysis


def test_nested_individual_substitutions():
    words = analyse_words(
        "umlando omningi wezindawo",
        "mlando omningi wezindawu",
    )

    first, second, third = analyse_word_details(
        words
    )

    assert first.reference == "umlando"
    assert first.hypothesis == "mlando"

    assert first.character_analysis.counts == ErrorCounts(
        deletions=1,
        hits=6,
    )

    assert first.cer == pytest.approx(1 / 7)

    assert second.character_analysis.counts == ErrorCounts(
        hits=7,
    )

    assert second.cer == 0.0

    assert third.character_analysis.counts == ErrorCounts(
        substitutions=1,
        hits=8,
    )

    assert third.cer == pytest.approx(1 / 9)


def test_nested_deleted_word():
    words = analyse_words(
        "molo unjani namhlanje",
        "molo namhlanje",
    )

    detail = analyse_word_details(words)[1]

    assert detail.reference == "unjani"
    assert detail.hypothesis is None

    assert detail.character_analysis.counts == ErrorCounts(
        deletions=6,
    )

    assert detail.cer == 1.0


def test_nested_inserted_word():
    words = analyse_words(
        "molo namhlanje",
        "molo unjani namhlanje",
    )

    detail = analyse_word_details(words)[1]

    assert detail.reference is None
    assert detail.hypothesis == "unjani"

    assert detail.character_analysis.counts == ErrorCounts(
        insertions=6,
    )

    assert detail.cer is None


def test_nested_complete_deletion():
    words = analyse_words(
        "molo unjani",
        "",
    )

    details = analyse_word_details(words)

    assert len(details) == 2

    assert all(
        detail.cer == 1.0
        for detail in details
    )

    assert sum(
        detail.character_analysis.counts.deletions
        for detail in details
    ) == 10


def test_nested_empty_reference():
    words = analyse_words(
        "",
        "molo unjani",
    )

    details = analyse_word_details(words)

    assert len(details) == 2

    assert all(
        detail.cer is None
        for detail in details
    )

    assert sum(
        detail.character_analysis.counts.insertions
        for detail in details
    ) == 10


def test_nested_both_empty():
    words = analyse_words("", "")

    assert analyse_word_details(words) == ()


def test_nested_character_indices_are_local():
    words = analyse_words(
        "molo umlando",
        "molo mlando",
    )

    detail = analyse_word_details(words)[1]

    assert detail.word_alignment.reference_index == 1

    character_step = (
        detail.character_analysis.alignment[0]
    )

    assert character_step.reference == "u"
    assert character_step.operation == "delete"
    assert character_step.reference_index == 0


def test_invalid_nested_input():
    with pytest.raises(TypeError):
        analyse_word_details(None)


# Property-based tests


TOKEN = st.sampled_from([
    "a",
    "b",
    "c",
    "ngi",
    "thand",
    "umlando",
    "t\u02b0",
    "\u01c0",
    "\u01c1",
    "\u01c3",
])

TOKENS = st.lists(
    TOKEN,
    min_size=0,
    max_size=30,
)


@settings(max_examples=300)
@given(
    reference=TOKENS,
    hypothesis=TOKENS,
)
def test_sequence_counts_match_alignment_property(
    reference,
    hypothesis,
):
    result = analyse_sequence(
        reference,
        hypothesis,
    )

    counts = result.counts

    assert counts.reference_units == len(reference)
    assert counts.hypothesis_units == len(hypothesis)

    operations = [
        step.operation
        for step in result.alignment
    ]

    assert counts.hits == operations.count("equal")

    assert counts.substitutions == operations.count(
        "substitute"
    )

    assert counts.deletions == operations.count(
        "delete"
    )

    assert counts.insertions == operations.count(
        "insert"
    )


@settings(max_examples=300)
@given(
    reference=TOKENS,
    hypothesis=TOKENS,
)
def test_sequence_distance_matches_rapidfuzz_property(
    reference,
    hypothesis,
):
    result = analyse_sequence(
        reference,
        hypothesis,
    )

    expected = Levenshtein.distance(
        reference,
        hypothesis,
    )

    assert result.counts.total_errors == expected


@settings(max_examples=300)
@given(
    reference=TOKENS,
    hypothesis=TOKENS,
)
def test_sequence_error_rate_property(
    reference,
    hypothesis,
):
    result = analyse_sequence(
        reference,
        hypothesis,
    )

    if not reference:
        assert result.error_rate is None
    else:
        expected = Levenshtein.distance(
            reference,
            hypothesis,
        ) / len(reference)

        assert result.error_rate == pytest.approx(
            expected
        )


TEXT = st.text(
    alphabet="abcmolunjith \u01c0\u01c1\u01c3\u0301",
    min_size=0,
    max_size=50,
)


@settings(max_examples=300)
@given(
    reference=TEXT,
    hypothesis=TEXT,
)
def test_character_distance_property(
    reference,
    hypothesis,
):
    result = analyse_characters(
        reference,
        hypothesis,
    )

    assert result.counts.total_errors == (
        Levenshtein.distance(
            reference,
            hypothesis,
        )
    )


@settings(max_examples=300)
@given(
    reference=TEXT,
    hypothesis=TEXT,
)
def test_no_spaces_distance_property(
    reference,
    hypothesis,
):
    result = analyse_characters(
        reference,
        hypothesis,
        include_spaces=False,
    )

    expected_reference = reference.replace(" ", "")
    expected_hypothesis = hypothesis.replace(" ", "")

    assert result.reference == tuple(
        expected_reference
    )

    assert result.hypothesis == tuple(
        expected_hypothesis
    )

    assert result.counts.total_errors == (
        Levenshtein.distance(
            expected_reference,
            expected_hypothesis,
        )
    )


@settings(max_examples=300)
@given(
    reference=TOKENS,
    hypothesis=TOKENS,
)
def test_nested_alignment_preservation_property(
    reference,
    hypothesis,
):
    words = analyse_words(
        " ".join(reference),
        " ".join(hypothesis),
    )

    details = analyse_word_details(words)

    assert len(details) == len(words.alignment)

    assert tuple(
        detail.word_alignment
        for detail in details
    ) == words.alignment

    for detail in details:
        ref = detail.reference or ""
        hyp = detail.hypothesis or ""

        counts = detail.character_analysis.counts

        assert counts.reference_units == len(ref)
        assert counts.hypothesis_units == len(hyp)

        assert counts.total_errors == (
            Levenshtein.distance(ref, hyp)
        )


@settings(max_examples=300)
@given(
    reference=TOKENS,
    hypothesis=TOKENS,
)
def test_nested_character_conservation_property(
    reference,
    hypothesis,
):
    words = analyse_words(
        " ".join(reference),
        " ".join(hypothesis),
    )

    details = analyse_word_details(words)

    reference_units = sum(
        detail.character_analysis.counts.reference_units
        for detail in details
    )

    hypothesis_units = sum(
        detail.character_analysis.counts.hypothesis_units
        for detail in details
    )

    assert reference_units == sum(
        len(word)
        for word in reference
    )

    assert hypothesis_units == sum(
        len(word)
        for word in hypothesis
    )
