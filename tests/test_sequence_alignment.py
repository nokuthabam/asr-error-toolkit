"""Tests for generic linguistic sequence alignment."""

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st
from rapidfuzz.distance import Levenshtein

from asr_error_toolkit.sequence_alignment import (
    AlignmentStep,
    align_sequences,
)


def edit_count(alignment):
    """Count non-matching alignment operations."""

    return sum(
        step.operation != "equal"
        for step in alignment
    )


def test_identical_sequences():

    tokens = ["umlando", "omningi", "wezindawo"]

    alignment = align_sequences(tokens, tokens)

    assert len(alignment) == len(tokens)
    assert edit_count(alignment) == 0

    assert all(
        step.operation == "equal"
        for step in alignment
    )


def test_word_substitution():

    alignment = align_sequences(
        ["umlando", "omningi"],
        ["mlando", "omningi"],
    )

    assert alignment == [
        AlignmentStep(
            reference="umlando",
            hypothesis="mlando",
            operation="substitute",
            reference_index=0,
            hypothesis_index=0,
        ),
        AlignmentStep(
            reference="omningi",
            hypothesis="omningi",
            operation="equal",
            reference_index=1,
            hypothesis_index=1,
        ),
    ]


def test_character_deletion():

    alignment = align_sequences(
        list("umlando"),
        list("mlando"),
    )

    assert edit_count(alignment) == 1

    assert alignment[0] == AlignmentStep(
        reference="u",
        hypothesis=None,
        operation="delete",
        reference_index=0,
        hypothesis_index=None,
    )


def test_morpheme_tokens_remain_atomic():

    alignment = align_sequences(
        ["ngi", "ya", "ba", "thand", "a"],
        ["ngi", "ya", "m", "thand", "a"],
    )

    assert len(alignment) == 5
    assert edit_count(alignment) == 1

    assert alignment[2] == AlignmentStep(
        reference="ba",
        hypothesis="m",
        operation="substitute",
        reference_index=2,
        hypothesis_index=2,
    )


def test_phoneme_tokens_remain_atomic():

    alignment = align_sequences(
        ["k", "a", "t\u02b0", "a"],
        ["k", "a", "t", "a"],
    )

    assert len(alignment) == 4
    assert edit_count(alignment) == 1

    assert alignment[2] == AlignmentStep(
        reference="t\u02b0",
        hypothesis="t",
        operation="substitute",
        reference_index=2,
        hypothesis_index=2,
    )


def test_empty_hypothesis():

    alignment = align_sequences(
        ["molo", "unjani"],
        [],
    )

    assert len(alignment) == 2

    assert all(
        step.operation == "delete"
        and step.hypothesis is None
        and step.hypothesis_index is None
        for step in alignment
    )


def test_empty_reference():

    alignment = align_sequences(
        [],
        ["molo", "unjani"],
    )

    assert len(alignment) == 2

    assert all(
        step.operation == "insert"
        and step.reference is None
        and step.reference_index is None
        for step in alignment
    )


def test_both_sequences_empty():

    assert align_sequences([], []) == []


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        ([None], ["a"]),
        (["a"], [None]),
    ],
)
def test_none_tokens_rejected(reference, hypothesis):

    with pytest.raises(ValueError):
        align_sequences(reference, hypothesis)


def test_integer_tokens():

    alignment = align_sequences(
        [1, 2, 3],
        [1, 4, 3],
    )

    assert edit_count(alignment) == 1
    assert alignment[1].reference == 2
    assert alignment[1].hypothesis == 4


def test_traceback_tie_breaking():

    alignment = align_sequences(
        ["a", "b"],
        ["b", "a"],
    )

    assert [
        step.operation for step in alignment
    ] == ["substitute", "substitute"]


TOKEN_STRATEGY = st.sampled_from(
    [
        "a",
        "b",
        "c",
        "ngi",
        "thand",
        "t\u02b0",
        "\u01c0",
        "\u01c1",
        "\u01c3",
        "umlando",
    ]
)

SEQUENCE_STRATEGY = st.lists(
    TOKEN_STRATEGY,
    min_size=0,
    max_size=40,
)


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=500, deadline=None)
def test_minimum_edit_distance(reference, hypothesis):

    alignment = align_sequences(
        reference,
        hypothesis,
    )

    expected = Levenshtein.distance(
        reference,
        hypothesis,
    )

    assert edit_count(alignment) == expected


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=300, deadline=None)
def test_sequence_reconstruction(reference, hypothesis):

    alignment = align_sequences(
        reference,
        hypothesis,
    )

    reconstructed_reference = [
        step.reference
        for step in alignment
        if step.reference is not None
    ]

    reconstructed_hypothesis = [
        step.hypothesis
        for step in alignment
        if step.hypothesis is not None
    ]

    assert reconstructed_reference == reference
    assert reconstructed_hypothesis == hypothesis


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=300, deadline=None)
def test_index_integrity(reference, hypothesis):

    alignment = align_sequences(
        reference,
        hypothesis,
    )

    reference_indices = []
    hypothesis_indices = []

    for step in alignment:

        if step.reference_index is not None:

            assert (
                reference[step.reference_index]
                == step.reference
            )

            reference_indices.append(
                step.reference_index
            )

        if step.hypothesis_index is not None:

            assert (
                hypothesis[step.hypothesis_index]
                == step.hypothesis
            )

            hypothesis_indices.append(
                step.hypothesis_index
            )

    assert reference_indices == list(
        range(len(reference))
    )

    assert hypothesis_indices == list(
        range(len(hypothesis))
    )


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=300, deadline=None)
def test_operation_validity(reference, hypothesis):

    alignment = align_sequences(
        reference,
        hypothesis,
    )

    for step in alignment:

        if step.operation == "equal":

            assert step.reference is not None
            assert step.reference == step.hypothesis
            assert step.reference_index is not None
            assert step.hypothesis_index is not None

        elif step.operation == "substitute":

            assert step.reference is not None
            assert step.hypothesis is not None
            assert step.reference != step.hypothesis
            assert step.reference_index is not None
            assert step.hypothesis_index is not None

        elif step.operation == "delete":

            assert step.reference is not None
            assert step.hypothesis is None
            assert step.reference_index is not None
            assert step.hypothesis_index is None

        elif step.operation == "insert":

            assert step.reference is None
            assert step.hypothesis is not None
            assert step.reference_index is None
            assert step.hypothesis_index is not None

        else:

            pytest.fail(
                f"Invalid operation: {step.operation}"
            )


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=200, deadline=None)
def test_deterministic_alignment(reference, hypothesis):

    first = align_sequences(reference, hypothesis)
    second = align_sequences(reference, hypothesis)

    assert first == second


@given(
    reference=SEQUENCE_STRATEGY,
    hypothesis=SEQUENCE_STRATEGY,
)
@settings(max_examples=200, deadline=None)
def test_edit_distance_symmetry(reference, hypothesis):

    forward = align_sequences(
        reference,
        hypothesis,
    )

    backward = align_sequences(
        hypothesis,
        reference,
    )

    assert edit_count(forward) == edit_count(backward)


@given(tokens=SEQUENCE_STRATEGY)
@settings(max_examples=200, deadline=None)
def test_identity_property(tokens):

    alignment = align_sequences(tokens, tokens)

    assert edit_count(alignment) == 0
    assert len(alignment) == len(tokens)

