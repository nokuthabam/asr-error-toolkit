"""Permanent tests for detailed segmentation diagnostics."""

from dataclasses import replace
from itertools import product

import pytest

from rapidfuzz.distance import Levenshtein

from asr_error_toolkit.segmentation import (
    analyse_segmentation,
)

from asr_error_toolkit.segmentation_types import (
    SegmentationAnalysis,
)


def analyse(reference, hypothesis, limit=4):

    return analyse_segmentation(
        reference,
        hypothesis,
        profile="pre_normalised",
        max_group_size=limit,
    )


def counts_tuple(counts):

    return (
        counts.substitutions,
        counts.deletions,
        counts.insertions,
        counts.hits,
    )


# =========================================================
# Aggregate character diagnostics
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,counts,group_distance,global_distance",
    [
        ("", "", (0, 0, 0, 0), 0, 0),
        ("", "manje", (0, 0, 5, 0), 5, 5),
        ("namhlanje", "", (0, 9, 0, 0), 9, 9),
        ("umlando", "umlando", (0, 0, 0, 7), 0, 0),
        ("umlando", "mlando", (0, 1, 0, 6), 1, 1),
        ("wenkolo", "wenkholo", (0, 0, 1, 7), 1, 1),
        ("wokuqonda", "wokuxonda", (1, 0, 0, 8), 1, 1),
        (
            "kwazulu natal",
            "kwazulunatal",
            (0, 0, 0, 12), 0, 0,
        ),
        (
            "kwazulunatal",
            "kwazulu natal",
            (0, 0, 0, 12), 0, 0,
        ),
        (
            "lube sekhasini",
            "lubese khasini",
            (0, 0, 0, 13), 0, 0,
        ),
        (
            "uhlaka lube sekhasini",
            "uhlaka lubese khasini",
            (0, 0, 0, 19), 0, 0,
        ),
        ("a b c", "ab d", (1, 0, 0, 2), 1, 1),
        ("a a", "a", (0, 1, 0, 1), 1, 1),
        ("a", "a a", (0, 0, 1, 1), 1, 1),
        (
            "kwazulu natal",
            "kwazulunatali",
            (0, 5, 6, 7), 11, 1,
        ),
        (
            "\u01c0a \u01c1b",
            "\u01c0a\u01c1b",
            (0, 0, 0, 4), 0, 0,
        ),
        ("a", "a bcde", (0, 0, 4, 1), 4, 4),
    ],
)
def test_aggregate_character_diagnostics(
    reference,
    hypothesis,
    counts,
    group_distance,
    global_distance,
):

    result = analyse(reference, hypothesis)

    assert counts_tuple(result.character_counts) == counts

    assert result.character_counts.total_errors == group_distance

    assert result.character_alignment_excess == (
        group_distance - global_distance
    )

    denominator = len("".join(reference.split()))

    if denominator == 0:

        assert result.group_cer is None
        assert result.global_cer is None

    else:

        assert result.group_cer == pytest.approx(
            group_distance / denominator
        )

        assert result.global_cer == pytest.approx(
            global_distance / denominator
        )


# =========================================================
# Detailed operation-level analysis
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,operation,removed,introduced,errors",
    [
        ("a", "a", "equal", (), (), 0),
        ("a", "b", "substitute", None, None, 1),
        ("abc", "", "delete", None, None, 3),
        ("", "abc", "insert", None, None, 3),
        ("a bc", "abc", "merge", (1,), (), 0),
        ("abc", "a bc", "split", (), (1,), 0),
        ("a bc", "ab c", "redistribute", (1,), (2,), 0),
        (
            "lube sekhasini",
            "lubese khasini",
            "redistribute",
            (4,), (6,), 0,
        ),
        (
            "a b c d",
            "abcd",
            "merge",
            (1, 2, 3), (), 0,
        ),
        (
            "abcd",
            "a b c d",
            "split",
            (), (1, 2, 3), 0,
        ),
    ],
)
def test_detailed_alignment_operations(
    reference,
    hypothesis,
    operation,
    removed,
    introduced,
    errors,
):

    result = analyse(reference, hypothesis)

    assert len(result.alignment) == 1

    step = result.alignment[0]

    assert step.operation == operation

    assert step.reference == tuple(reference.split())
    assert step.hypothesis == tuple(hypothesis.split())

    assert step.reference_indices == tuple(
        range(len(step.reference))
    )

    assert step.hypothesis_indices == tuple(
        range(len(step.hypothesis))
    )

    assert step.character_analysis.counts.total_errors == errors

    assert step.character_analysis.reference == tuple(
        "".join(reference.split())
    )

    assert step.character_analysis.hypothesis == tuple(
        "".join(hypothesis.split())
    )

    if removed is None:

        assert step.boundary_analysis is None

    else:

        assert step.boundary_analysis is not None

        assert (
            step.boundary_analysis.removed_boundaries
            == removed
        )

        assert (
            step.boundary_analysis.introduced_boundaries
            == introduced
        )

        assert step.boundary_analysis.total_boundary_errors == (
            len(removed) + len(introduced)
        )


# =========================================================
# Actual ASR boundary redistribution
# =========================================================


def test_actual_asr_redistribution():

    result = analyse(
        "uhlaka lube sekhasini",
        "uhlaka lubese khasini",
    )

    assert tuple(
        step.operation
        for step in result.alignment
    ) == ("equal", "redistribute")

    first, second = result.alignment

    assert first.reference_indices == (0,)
    assert first.hypothesis_indices == (0,)

    assert second.reference_indices == (1, 2)
    assert second.hypothesis_indices == (1, 2)

    assert second.reference == ("lube", "sekhasini")
    assert second.hypothesis == ("lubese", "khasini")

    assert second.boundary_analysis.removed_boundaries == (4,)
    assert second.boundary_analysis.introduced_boundaries == (6,)

    assert result.ordinary_word_edit_count == 0
    assert result.segmentation_event_count == 1
    assert result.redistribution_count == 1

    assert result.removed_boundary_count == 1
    assert result.introduced_boundary_count == 1
    assert result.total_boundary_errors == 2

    assert result.reference_words_affected == 2
    assert result.hypothesis_words_affected == 2

    assert result.character_counts.total_errors == 0
    assert result.character_counts.hits == 19

    assert result.group_cer == 0
    assert result.global_cer == 0
    assert result.character_alignment_excess == 0

    assert result.has_multiple_optimal_alignments is False


# =========================================================
# Multiple segmentation events
# =========================================================


def test_independent_mergers():

    result = analyse("a b c d", "ab cd")

    assert result.merger_count == 2
    assert result.segmentation_event_count == 2

    assert result.removed_boundary_count == 2
    assert result.introduced_boundary_count == 0

    assert result.reference_words_affected == 4
    assert result.hypothesis_words_affected == 2

    assert result.character_counts.hits == 4
    assert result.character_counts.total_errors == 0


def test_merger_followed_by_substitution():

    result = analyse("a b c", "ab d")

    assert result.merger_count == 1
    assert result.substitution_count == 1

    assert result.segmentation_event_count == 1
    assert result.ordinary_word_edit_count == 1

    assert result.total_boundary_errors == 1

    assert result.character_counts.substitutions == 1
    assert result.character_counts.hits == 2

    assert result.character_alignment_excess == 0


# =========================================================
# Character alignment excess
# =========================================================


def test_mixed_character_and_boundary_difference():

    result = analyse(
        "kwazulu natal",
        "kwazulunatali",
    )

    assert result.segmentation_event_count == 0
    assert result.ordinary_word_edit_count == 2

    assert result.character_counts.total_errors == 11

    assert result.group_cer == pytest.approx(11 / 12)
    assert result.global_cer == pytest.approx(1 / 12)

    assert result.character_alignment_excess == 10

    assert result.has_multiple_optimal_alignments is False


def test_group_limit_can_create_character_excess():

    restricted = analyse("ab", "a b", limit=1)

    expanded = analyse("ab", "a b", limit=2)

    assert restricted.character_alignment_excess == 2
    assert expanded.character_alignment_excess == 0

    assert restricted.global_cer == 0
    assert expanded.global_cer == 0

    assert restricted.group_cer == 1
    assert expanded.group_cer == 0

    assert restricted.segmentation_event_count == 0
    assert expanded.split_count == 1


def test_zero_excess_does_not_imply_unique_alignment():

    result = analyse("a a", "a")

    assert result.character_alignment_excess == 0

    assert result.has_multiple_optimal_alignments is True


def test_positive_excess_does_not_imply_ambiguity():

    result = analyse(
        "kwazulu natal",
        "kwazulunatali",
    )

    assert result.character_alignment_excess > 0

    assert result.has_multiple_optimal_alignments is False


# =========================================================
# Undefined and unbounded error rates
# =========================================================


@pytest.mark.parametrize(
    "hypothesis",
    ["", "a", "abc def"],
)
def test_empty_reference_cer_is_undefined(hypothesis):

    result = analyse("", hypothesis)

    assert result.group_cer is None
    assert result.global_cer is None

    assert result.character_counts.reference_units == 0


def test_character_error_rate_can_exceed_one():

    result = analyse("a", "a bcde")

    assert result.group_cer == 4.0
    assert result.global_cer == 4.0

    assert result.character_alignment_excess == 0


# =========================================================
# Ambiguity propagation
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        ("", "", False),
        ("a", "a", False),
        ("a", "b", False),
        ("a a", "a", True),
        ("a", "a a", True),
        ("a a a", "a", True),
        ("x a a", "x a", True),
        ("a a x", "a x", True),
        ("a a a", "aa a", False),
        ("a b", "ab", False),
    ],
)
def test_ambiguity_propagation(
    reference,
    hypothesis,
    expected,
):

    result = analyse(reference, hypothesis)

    assert result.has_multiple_optimal_alignments is expected


def test_manual_result_unknown_ambiguity():

    result = SegmentationAnalysis(
        reference=(),
        hypothesis=(),
        alignment=(),
        max_group_size=4,
    )

    assert result.has_multiple_optimal_alignments is None


@pytest.mark.parametrize(
    "value",
    [0, 1, "True", "False", [], {}],
)
def test_invalid_ambiguity_values(value):

    result = analyse("a", "a")

    with pytest.raises(TypeError):

        replace(
            result,
            has_multiple_optimal_alignments=value,
        )


@pytest.mark.parametrize(
    "value",
    [None, True, False],
)
def test_valid_ambiguity_values(value):

    result = analyse("a", "a")

    updated = replace(
        result,
        has_multiple_optimal_alignments=value,
    )

    assert updated.has_multiple_optimal_alignments is value


# =========================================================
# Finite-domain diagnostic conservation
# =========================================================


def test_finite_domain_diagnostic_conservation():

    vocabulary = ("a", "b", "ab", "ba")

    sequences = [()]

    for length in (1, 2):

        sequences.extend(
            product(vocabulary, repeat=length)
        )

    configurations = 0
    positive_excess = 0
    ambiguous = 0

    for reference in sequences:

        for hypothesis in sequences:

            reference_text = " ".join(reference)
            hypothesis_text = " ".join(hypothesis)

            reference_characters = "".join(reference)
            hypothesis_characters = "".join(hypothesis)

            global_distance = Levenshtein.distance(
                reference_characters,
                hypothesis_characters,
            )

            for limit in (1, 2, 3):

                result = analyse(
                    reference_text,
                    hypothesis_text,
                    limit,
                )

                counts = result.character_counts

                assert counts.reference_units == len(
                    reference_characters
                )

                assert counts.hypothesis_units == len(
                    hypothesis_characters
                )

                assert counts.total_errors >= global_distance

                assert result.character_alignment_excess == (
                    counts.total_errors - global_distance
                )

                assert result.character_alignment_excess >= 0

                step_counts = [
                    step.character_analysis.counts
                    for step in result.alignment
                ]

                for field in (
                    "substitutions",
                    "deletions",
                    "insertions",
                    "hits",
                ):

                    assert getattr(counts, field) == sum(
                        getattr(item, field)
                        for item in step_counts
                    )

                assert result.total_boundary_errors == sum(
                    step.boundary_analysis.total_boundary_errors
                    for step in result.alignment
                    if step.boundary_analysis is not None
                )

                reconstructed_reference = tuple(
                    word
                    for step in result.alignment
                    for word in step.reference
                )

                reconstructed_hypothesis = tuple(
                    word
                    for step in result.alignment
                    for word in step.hypothesis
                )

                assert reconstructed_reference == reference
                assert reconstructed_hypothesis == hypothesis

                reference_indices = tuple(
                    index
                    for step in result.alignment
                    for index in step.reference_indices
                )

                hypothesis_indices = tuple(
                    index
                    for step in result.alignment
                    for index in step.hypothesis_indices
                )

                assert reference_indices == tuple(
                    range(len(reference))
                )

                assert hypothesis_indices == tuple(
                    range(len(hypothesis))
                )

                if reference_characters:

                    assert result.group_cer == pytest.approx(
                        counts.total_errors
                        / len(reference_characters)
                    )

                    assert result.global_cer == pytest.approx(
                        global_distance
                        / len(reference_characters)
                    )

                else:

                    assert result.group_cer is None
                    assert result.global_cer is None

                if result.character_alignment_excess > 0:
                    positive_excess += 1

                if result.has_multiple_optimal_alignments:
                    ambiguous += 1

                configurations += 1

    assert configurations == 1323

    # Preserve previously verified finite-domain results.
    assert positive_excess == 232
    assert ambiguous == 300

    print("\nFINITE-DOMAIN DIAGNOSTIC SUMMARY")
    print("Configurations:", configurations)
    print("Positive excess cases:", positive_excess)
    print("Ambiguous cases:", ambiguous)
    print("Character conservation: PASS")
    print("Boundary conservation: PASS")
    print("Index conservation: PASS")
    print("Aggregate diagnostic conservation: PASS")
