"""Permanent tests for the segmentation alignment engine."""

from dataclasses import FrozenInstanceError
from itertools import product

import pytest

from asr_error_toolkit.segmentation_alignment import (
    _find_optimal_alignment,
    _generate_transitions,
)

from asr_error_toolkit.segmentation_costs import (
    ZERO_COST,
    calculate_transition_cost,
    transition_priority,
)


# =========================================================
# Controlled optimal alignment scenarios
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,limit,operations,cost,ambiguous",
    [
        pytest.param(
            (), (), 4,
            (), (0, 0, 0, 0), False,
            id="empty-sequences",
        ),
        pytest.param(
            ("a",), ("a",), 4,
            ("equal",), (0, 0, 0, 0), False,
            id="exact-word",
        ),
        pytest.param(
            ("a", "a"), ("a", "a"), 4,
            ("equal", "equal"), (0, 0, 0, 0), False,
            id="exact-repeated-words",
        ),
        pytest.param(
            ("umlando",), ("mlando",), 4,
            ("substitute",), (1, 1, 0, 0), False,
            id="initial-vowel-deletion",
        ),
        pytest.param(
            ("a",), ("b",), 4,
            ("substitute",), (1, 1, 0, 0), False,
            id="character-substitution",
        ),
        pytest.param(
            ("a",), (), 4,
            ("delete",), (1, 1, 0, 0), False,
            id="word-deletion",
        ),
        pytest.param(
            (), ("a",), 4,
            ("insert",), (1, 1, 0, 0), False,
            id="word-insertion",
        ),
        pytest.param(
            ("kwazulu", "natal"), ("kwazulunatal",), 4,
            ("merge",), (0, 0, 1, 3), False,
            id="exact-merger",
        ),
        pytest.param(
            ("okunyekwakho",), ("okunye", "kwakho"), 4,
            ("split",), (0, 0, 1, 3), False,
            id="exact-split",
        ),
        pytest.param(
            ("lube", "sekhasini"), ("lubese", "khasini"), 4,
            ("redistribute",), (0, 0, 2, 4), False,
            id="boundary-redistribution",
        ),
        pytest.param(
            ("uhlaka", "lube", "sekhasini"),
            ("uhlaka", "lubese", "khasini"), 4,
            ("equal", "redistribute"),
            (0, 0, 2, 4), False,
            id="actual-asr-redistribution",
        ),
        pytest.param(
            ("a", "b", "c", "d"), ("ab", "cd"), 4,
            ("merge", "merge"), (0, 0, 2, 6), False,
            id="independent-mergers",
        ),
        pytest.param(
            ("a", "b", "c"), ("ab", "d"), 4,
            ("merge", "substitute"),
            (1, 1, 1, 3), False,
            id="merger-and-substitution",
        ),
        pytest.param(
            ("a", "a"), ("a",), 4,
            ("equal", "delete"), (1, 1, 0, 0), True,
            id="ambiguous-deletion",
        ),
        pytest.param(
            ("a",), ("a", "a"), 4,
            ("equal", "insert"), (1, 1, 0, 0), True,
            id="ambiguous-insertion",
        ),
        pytest.param(
            ("a", "a", "a"), ("a",), 4,
            ("equal", "delete", "delete"),
            (2, 2, 0, 0), True,
            id="three-optimal-deletion-positions",
        ),
        pytest.param(
            ("x", "a", "a"), ("x", "a"), 4,
            ("equal", "equal", "delete"),
            (1, 1, 0, 0), True,
            id="ambiguity-after-prefix",
        ),
        pytest.param(
            ("a", "a", "x"), ("a", "x"), 4,
            ("equal", "delete", "equal"),
            (1, 1, 0, 0), True,
            id="ambiguity-before-suffix",
        ),
        pytest.param(
            ("a", "a", "a"), ("aa", "a"), 4,
            ("merge", "equal"),
            (0, 0, 1, 3), False,
            id="unique-repeated-word-merger",
        ),
        pytest.param(
            ("ab",), ("a", "b"), 2,
            ("split",), (0, 0, 1, 3), False,
            id="expanded-group-limit",
        ),
        pytest.param(
            ("kwazulu", "natal"), ("kwazulunatali",), 4,
            ("substitute", "delete"),
            (2, 11, 0, 0), False,
            id="mixed-character-boundary-difference",
        ),
        pytest.param(
            ("a", "b"), ("b", "b", "ab"), 4,
            ("insert", "insert", "merge"),
            (2, 2, 1, 3), False,
            id="hybrid-objective-adversarial-case",
        ),
        pytest.param(
            ("\u01c0a", "\u01c1b"), ("\u01c0a\u01c1b",), 4,
            ("merge",), (0, 0, 1, 3), False,
            id="unicode-click-merger",
        ),
        pytest.param(
            ("a", "b", "c", "d", "e"), ("abcde",), 5,
            ("merge",), (0, 0, 4, 6), False,
            id="five-word-merger",
        ),
    ],
)
def test_controlled_optimal_alignment(
    reference,
    hypothesis,
    limit,
    operations,
    cost,
    ambiguous,
):
    result = _find_optimal_alignment(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    assert result.operations == operations
    assert result.cost.as_tuple == cost

    assert (
        result.has_multiple_optimal_alignments
        is ambiguous
    )


# =========================================================
# Transition generation
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        ((), (), ()),
        (("a",), (), ("delete",)),
        ((), ("a",), ("insert",)),
        (
            ("a",), ("a",),
            ("equal", "delete", "insert"),
        ),
        (
            ("a",), ("b",),
            ("substitute", "delete", "insert"),
        ),
        (
            ("a", "b"), ("ab",),
            ("merge", "substitute", "delete", "insert"),
        ),
        (
            ("ab",), ("a", "b"),
            ("split", "substitute", "delete", "insert"),
        ),
        (
            ("a", "bc"), ("ab", "c"),
            (
                "redistribute",
                "substitute",
                "delete",
                "insert",
            ),
        ),
    ],
)
def test_outgoing_transition_operations(
    reference,
    hypothesis,
    expected,
):
    transitions = _generate_transitions(
        reference,
        hypothesis,
        reference_start=0,
        hypothesis_start=0,
        max_group_size=4,
    )

    assert tuple(
        transition.operation
        for transition in transitions
    ) == expected


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_transition_group_limit(limit):
    transitions = _generate_transitions(
        ("a", "b", "c", "d"),
        ("abcd",),
        reference_start=0,
        hypothesis_start=0,
        max_group_size=limit,
    )

    mergers = [
        transition
        for transition in transitions
        if transition.operation == "merge"
    ]

    assert len(mergers) == int(limit >= 4)

    for transition in transitions:
        assert transition.reference_size <= limit
        assert transition.hypothesis_size <= limit


def test_transition_generation_at_nonzero_indices():
    transitions = _generate_transitions(
        ("prefix", "a", "b", "suffix"),
        ("prefix", "ab", "suffix"),
        reference_start=1,
        hypothesis_start=1,
        max_group_size=4,
    )

    merger = transitions[0]

    assert merger.operation == "merge"

    assert merger.reference == ("a", "b")
    assert merger.hypothesis == ("ab",)

    assert merger.reference_start == 1
    assert merger.hypothesis_start == 1

    assert merger.reference_end == 3
    assert merger.hypothesis_end == 2

    assert merger.cost.as_tuple == (0, 0, 1, 3)


def test_transition_generation_at_terminal_state():
    transitions = _generate_transitions(
        ("a",),
        ("b",),
        reference_start=1,
        hypothesis_start=1,
        max_group_size=4,
    )

    assert transitions == ()


# =========================================================
# Alignment conservation and determinism
# =========================================================


def assert_alignment_invariants(
    reference,
    hypothesis,
    limit,
    result,
):
    reference_position = 0
    hypothesis_position = 0

    reconstructed_reference = []
    reconstructed_hypothesis = []

    accumulated_cost = ZERO_COST

    assert isinstance(result.transitions, tuple)

    assert type(
        result.has_multiple_optimal_alignments
    ) is bool

    for transition in result.transitions:

        assert (
            transition.reference_start
            == reference_position
        )

        assert (
            transition.hypothesis_start
            == hypothesis_position
        )

        assert (
            transition.reference_size
            + transition.hypothesis_size
            > 0
        )

        assert transition.reference_size <= limit
        assert transition.hypothesis_size <= limit

        assert transition.reference == reference[
            transition.reference_start:
            transition.reference_end
        ]

        assert transition.hypothesis == hypothesis[
            transition.hypothesis_start:
            transition.hypothesis_end
        ]

        assert transition.cost == calculate_transition_cost(
            transition.reference,
            transition.hypothesis,
            transition.operation,
        )

        assert transition.priority == transition_priority(
            transition.operation
        )

        reconstructed_reference.extend(
            transition.reference
        )

        reconstructed_hypothesis.extend(
            transition.hypothesis
        )

        accumulated_cost += transition.cost

        reference_position = transition.reference_end
        hypothesis_position = transition.hypothesis_end

    assert reference_position == len(reference)
    assert hypothesis_position == len(hypothesis)

    assert tuple(reconstructed_reference) == reference
    assert tuple(reconstructed_hypothesis) == hypothesis

    assert accumulated_cost == result.cost


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        ((), ()),
        (("a",), ()),
        ((), ("b",)),
        (("a",), ("b",)),
        (("a", "a"), ("a",)),
        (("a",), ("a", "a")),
        (("a", "b"), ("ab",)),
        (("ab",), ("a", "b")),
        (("a", "bc"), ("ab", "c")),
        (
            ("uhlaka", "lube", "sekhasini"),
            ("uhlaka", "lubese", "khasini"),
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulunatali",),
        ),
    ],
)
@pytest.mark.parametrize("limit", [1, 2, 4])
def test_alignment_invariants(
    reference,
    hypothesis,
    limit,
):
    result = _find_optimal_alignment(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    assert_alignment_invariants(
        reference,
        hypothesis,
        limit,
        result,
    )

    repeated = _find_optimal_alignment(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    assert repeated == result


# =========================================================
# Group-size behaviour
# =========================================================


def test_restricted_group_limit():
    result = _find_optimal_alignment(
        ("ab",),
        ("a", "b"),
        max_group_size=1,
    )

    assert result.cost.as_tuple == (2, 2, 0, 0)

    assert result.has_multiple_optimal_alignments is True

    assert all(
        operation not in {
            "merge",
            "split",
            "redistribute",
        }
        for operation in result.operations
    )


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        (("a", "b", "c", "d"), ("abcd",)),
        (("abcd",), ("a", "b", "c", "d")),
        (("a", "bcd"), ("abc", "d")),
        (("a", "b"), ("b", "b", "ab")),
        (("a", "a"), ("a",)),
        (("a",), ("b",)),
    ],
)
def test_group_limit_cost_monotonicity(
    reference,
    hypothesis,
):
    results = [
        _find_optimal_alignment(
            reference,
            hypothesis,
            max_group_size=limit,
        )
        for limit in range(1, 6)
    ]

    for previous, current in zip(
        results,
        results[1:],
    ):
        assert current.cost <= previous.cost


# =========================================================
# Ambiguity saturation
# =========================================================


def test_large_combinatorial_ambiguity():
    reference = ("a",) * 40
    hypothesis = ("a",) * 20

    result = _find_optimal_alignment(
        reference,
        hypothesis,
        max_group_size=4,
    )

    assert result.cost.as_tuple == (20, 20, 0, 0)

    assert result.has_multiple_optimal_alignments is True

    assert result.operations == (
        ("equal",) * 20
        + ("delete",) * 20
    )

    assert_alignment_invariants(
        reference,
        hypothesis,
        4,
        result,
    )


# =========================================================
# Input validation
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,limit,exception",
    [
        (["a"], ("a",), 4, TypeError),
        (("a",), ["a"], 4, TypeError),
        ((""), ("a",), 4, TypeError),
        (("",), ("a",), 4, ValueError),
        (("a",), ("",), 4, ValueError),
        (("a b",), ("a",), 4, ValueError),
        (("a",), ("a\tb",), 4, ValueError),
        ((1,), ("a",), 4, TypeError),
        (("a",), (1,), 4, TypeError),
        (("a",), ("a",), 0, ValueError),
        (("a",), ("a",), -1, ValueError),
        (("a",), ("a",), True, TypeError),
        (("a",), ("a",), 2.5, TypeError),
        (("a",), ("a",), None, TypeError),
    ],
)
def test_invalid_alignment_inputs(
    reference,
    hypothesis,
    limit,
    exception,
):
    with pytest.raises(exception):
        _find_optimal_alignment(
            reference,
            hypothesis,
            max_group_size=limit,
        )


# =========================================================
# Immutable result objects
# =========================================================


def test_optimal_alignment_is_immutable():
    result = _find_optimal_alignment(
        ("a",),
        ("a",),
    )

    with pytest.raises(FrozenInstanceError):
        result.cost = ZERO_COST


def test_alignment_transition_is_immutable():
    result = _find_optimal_alignment(
        ("a",),
        ("a",),
    )

    with pytest.raises(FrozenInstanceError):
        result.transitions[0].reference_start = 1


# =========================================================
# Finite-domain structural validation
# =========================================================


def test_finite_domain_alignment_invariants():
    vocabulary = ("a", "b", "ab", "ba")

    sequences = [()]

    for length in (1, 2):
        sequences.extend(
            product(vocabulary, repeat=length)
        )

    configurations = 0

    for reference in sequences:

        for hypothesis in sequences:

            previous_cost = None

            for limit in (1, 2, 3):

                result = _find_optimal_alignment(
                    reference,
                    hypothesis,
                    max_group_size=limit,
                )

                assert_alignment_invariants(
                    reference,
                    hypothesis,
                    limit,
                    result,
                )

                assert result == _find_optimal_alignment(
                    reference,
                    hypothesis,
                    max_group_size=limit,
                )

                if previous_cost is not None:
                    assert result.cost <= previous_cost

                previous_cost = result.cost

                configurations += 1

    assert configurations == 1323
