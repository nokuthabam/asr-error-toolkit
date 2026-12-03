"""Independent exhaustive oracle for segmentation alignment.

The oracle deliberately avoids production candidate discovery,
boundary utilities, cost calculation, character distance,
dynamic programming alignment and ambiguity counting.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import pytest

from asr_error_toolkit.segmentation_alignment import (
    _find_optimal_alignment,
)


# =========================================================
# Independent mathematical specification
# =========================================================


ZERO = (0, 0, 0, 0)

PRIORITIES = {
    "equal": 0,
    "merge": 1,
    "split": 2,
    "redistribute": 3,
    "substitute": 4,
    "delete": 5,
    "insert": 6,
}


@dataclass(frozen=True)
class OracleTransition:

    reference: tuple
    hypothesis: tuple
    operation: str
    reference_start: int
    hypothesis_start: int
    reference_end: int
    hypothesis_end: int
    cost: tuple


@dataclass(frozen=True)
class OracleResult:

    cost: tuple
    transitions: tuple
    optimal_path_count: int
    complete_path_count: int


def add_cost(left, right):

    return tuple(
        a + b
        for a, b in zip(left, right)
    )


# =========================================================
# Independent character edit distance
# =========================================================


@lru_cache(maxsize=4096)
def character_distance(reference, hypothesis):

    previous = list(
        range(len(hypothesis) + 1)
    )

    for i, ref_character in enumerate(
        reference,
        start=1,
    ):

        current = [i]

        for j, hyp_character in enumerate(
            hypothesis,
            start=1,
        ):

            deletion = previous[j] + 1

            insertion = current[j - 1] + 1

            substitution = (
                previous[j - 1]
                + int(ref_character != hyp_character)
            )

            current.append(
                min(
                    deletion,
                    insertion,
                    substitution,
                )
            )

        previous = current

    return previous[-1]


# =========================================================
# Independent boundary calculation
# =========================================================


def boundary_positions(words):

    return {
        len("".join(words[:index]))
        for index in range(1, len(words))
    }


# =========================================================
# Independent transition classification
# =========================================================


def classify_group(reference, hypothesis):

    ref_size = len(reference)
    hyp_size = len(hypothesis)

    ref_text = "".join(reference)
    hyp_text = "".join(hypothesis)

    if ref_size == 0:

        if hyp_size == 1:
            return "insert"

        return None

    if hyp_size == 0:

        if ref_size == 1:
            return "delete"

        return None

    if ref_size == 1 and hyp_size == 1:

        if ref_text == hyp_text:
            return "equal"

        return "substitute"

    if ref_text != hyp_text:
        return None

    ref_boundaries = boundary_positions(reference)
    hyp_boundaries = boundary_positions(hypothesis)

    if ref_boundaries & hyp_boundaries:
        return None

    if ref_boundaries == hyp_boundaries:
        return None

    if ref_size > 1 and hyp_size == 1:
        return "merge"

    if ref_size == 1 and hyp_size > 1:
        return "split"

    return "redistribute"


# =========================================================
# Independent cost calculation
# =========================================================


def transition_cost(reference, hypothesis, operation):

    ref_text = "".join(reference)
    hyp_text = "".join(hypothesis)

    if operation == "equal":
        return ZERO

    if operation in {
        "substitute",
        "delete",
        "insert",
    }:

        return (
            1,
            character_distance(ref_text, hyp_text),
            0,
            0,
        )

    ref_boundaries = boundary_positions(reference)
    hyp_boundaries = boundary_positions(hypothesis)

    boundary_errors = len(
        ref_boundaries ^ hyp_boundaries
    )

    return (
        0,
        0,
        boundary_errors,
        len(reference) + len(hypothesis),
    )


# =========================================================
# Exhaustive candidate enumeration
# =========================================================


def outgoing_transitions(
    reference,
    hypothesis,
    i,
    j,
    limit,
):

    maximum_reference_size = min(
        limit,
        len(reference) - i,
    )

    maximum_hypothesis_size = min(
        limit,
        len(hypothesis) - j,
    )

    transitions = []

    for ref_size in range(
        maximum_reference_size + 1
    ):

        for hyp_size in range(
            maximum_hypothesis_size + 1
        ):

            if ref_size == 0 and hyp_size == 0:
                continue

            ref_group = reference[
                i:i + ref_size
            ]

            hyp_group = hypothesis[
                j:j + hyp_size
            ]

            operation = classify_group(
                ref_group,
                hyp_group,
            )

            if operation is None:
                continue

            transitions.append(
                OracleTransition(
                    reference=ref_group,
                    hypothesis=hyp_group,
                    operation=operation,
                    reference_start=i,
                    hypothesis_start=j,
                    reference_end=i + ref_size,
                    hypothesis_end=j + hyp_size,
                    cost=transition_cost(
                        ref_group,
                        hyp_group,
                        operation,
                    ),
                )
            )

    return tuple(transitions)


# =========================================================
# Exhaustive complete-path enumeration
# =========================================================


def enumerate_paths(reference, hypothesis, limit):

    # Cache only outgoing edges.
    # Every complete alignment path is still enumerated.
    # No optimal suffix costs or path counts are cached.

    @lru_cache(maxsize=None)
    def edges(i, j):

        return outgoing_transitions(
            reference,
            hypothesis,
            i,
            j,
            limit,
        )

    def visit(i, j, path, cost):

        if (
            i == len(reference)
            and j == len(hypothesis)
        ):

            yield path, cost
            return

        for transition in edges(i, j):

            yield from visit(
                transition.reference_end,
                transition.hypothesis_end,
                path + (transition,),
                add_cost(cost, transition.cost),
            )

    yield from visit(
        0,
        0,
        (),
        ZERO,
    )


def priority_key(path):

    return tuple(
        PRIORITIES[transition.operation]
        for transition in path
    )


def exhaustive_oracle(reference, hypothesis, limit):

    best_cost = None
    best_path = None
    best_priority = None

    optimal_path_count = 0
    complete_path_count = 0

    for path, cost in enumerate_paths(
        reference,
        hypothesis,
        limit,
    ):

        complete_path_count += 1

        if best_cost is None or cost < best_cost:

            best_cost = cost
            best_path = path
            best_priority = priority_key(path)

            optimal_path_count = 1

        elif cost == best_cost:

            optimal_path_count += 1

            current_priority = priority_key(path)

            if current_priority < best_priority:

                best_path = path
                best_priority = current_priority

    assert best_cost is not None
    assert best_path is not None
    assert optimal_path_count >= 1

    return OracleResult(
        cost=best_cost,
        transitions=best_path,
        optimal_path_count=optimal_path_count,
        complete_path_count=complete_path_count,
    )


# =========================================================
# Oracle self-validation
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        ("", "", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "abc", 0),
        ("abc", "abd", 1),
        ("kitten", "sitting", 3),
        ("umlando", "mlando", 1),
        ("ab", "ba", 2),
        ("\u01c0a", "\u01c1a", 1),
        ("a\u0301", "\u00e1", 2),
    ],
)
def test_oracle_character_distance(
    reference,
    hypothesis,
    expected,
):

    assert character_distance(
        reference,
        hypothesis,
    ) == expected


@pytest.mark.parametrize(
    "words,expected",
    [
        ((), set()),
        (("abc",), set()),
        (("a", "bc"), {1}),
        (("ab", "c", "def"), {2, 3}),
        (("a", "b", "c", "d"), {1, 2, 3}),
    ],
)
def test_oracle_boundary_positions(words, expected):

    assert boundary_positions(words) == expected


@pytest.mark.parametrize(
    "reference,hypothesis,limit,cost,operations,count",
    [
        (
            (), (), 4,
            ZERO, (), 1,
        ),
        (
            ("a",), ("a",), 4,
            ZERO, ("equal",), 1,
        ),
        (
            ("a",), ("b",), 4,
            (1, 1, 0, 0),
            ("substitute",), 1,
        ),
        (
            ("a", "b"), ("ab",), 4,
            (0, 0, 1, 3),
            ("merge",), 1,
        ),
        (
            ("ab",), ("a", "b"), 4,
            (0, 0, 1, 3),
            ("split",), 1,
        ),
        (
            ("a", "bc"), ("ab", "c"), 4,
            (0, 0, 2, 4),
            ("redistribute",), 1,
        ),
        (
            ("a", "a"), ("a",), 4,
            (1, 1, 0, 0),
            ("equal", "delete"), 2,
        ),
        (
            ("a", "a", "a"), ("a",), 4,
            (2, 2, 0, 0),
            ("equal", "delete", "delete"), 3,
        ),
        (
            ("a",), ("a", "a", "a"), 4,
            (2, 2, 0, 0),
            ("equal", "insert", "insert"), 3,
        ),
        (
            ("ab",), ("a", "b"), 1,
            (2, 2, 0, 0),
            ("substitute", "insert"), 2,
        ),
    ],
)
def test_oracle_known_optima(
    reference,
    hypothesis,
    limit,
    cost,
    operations,
    count,
):

    result = exhaustive_oracle(
        reference,
        hypothesis,
        limit,
    )

    assert result.cost == cost

    assert tuple(
        transition.operation
        for transition in result.transitions
    ) == operations

    assert result.optimal_path_count == count


# =========================================================
# Production/oracle comparison
# =========================================================


def transition_signature(transition, cost):

    return (
        transition.operation,
        transition.reference,
        transition.hypothesis,
        transition.reference_start,
        transition.hypothesis_start,
        transition.reference_end,
        transition.hypothesis_end,
        cost,
    )


def compare_with_oracle(
    reference,
    hypothesis,
    limit,
):

    expected = exhaustive_oracle(
        reference,
        hypothesis,
        limit,
    )

    actual = _find_optimal_alignment(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    context = (
        reference,
        hypothesis,
        limit,
    )

    assert actual.cost.as_tuple == expected.cost, (
        context,
        "Optimal cost mismatch",
        actual.cost.as_tuple,
        expected.cost,
    )

    assert actual.has_multiple_optimal_alignments == (
        expected.optimal_path_count > 1
    ), (
        context,
        "Ambiguity mismatch",
        expected.optimal_path_count,
    )

    actual_signature = tuple(
        transition_signature(
            transition,
            transition.cost.as_tuple,
        )
        for transition in actual.transitions
    )

    expected_signature = tuple(
        transition_signature(
            transition,
            transition.cost,
        )
        for transition in expected.transitions
    )

    assert actual_signature == expected_signature, (
        context,
        "Selected path mismatch",
        actual_signature,
        expected_signature,
    )

    return expected


# =========================================================
# Extended controlled comparisons
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,limit",
    [
        (
            ("uhlaka", "lube", "sekhasini"),
            ("uhlaka", "lubese", "khasini"),
            4,
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            4,
        ),
        (
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            4,
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulunatali",),
            4,
        ),
        (
            ("a", "b"),
            ("b", "b", "ab"),
            4,
        ),
        (
            ("a", "ab"),
            ("b", "ab", "abc"),
            4,
        ),
        (
            ("abc", "abd"),
            ("ab",),
            4,
        ),
        (
            ("abc", "xyz"),
            ("xyz", "abc"),
            4,
        ),
        (
            ("a", "b", "a"),
            ("a", "a", "b"),
            4,
        ),
        (
            ("a", "a", "a"),
            ("aa", "a"),
            4,
        ),
        (
            ("\u01c0a", "\u01c1b"),
            ("\u01c0a\u01c1b",),
            4,
        ),
        (
            ("a\u0301",),
            ("\u00e1",),
            4,
        ),
        (
            ("a", "b", "c", "d", "e"),
            ("abcde",),
            5,
        ),
        (
            ("abcde",),
            ("a", "b", "c", "d", "e"),
            5,
        ),
        (
            ("a", "bc", "d"),
            ("ab", "cd"),
            4,
        ),
        (
            ("a", "b", "c", "d"),
            ("ab", "cd"),
            4,
        ),
        (
            ("a",) * 6,
            ("a",) * 3,
            4,
        ),
    ],
)
def test_extended_oracle_comparison(
    reference,
    hypothesis,
    limit,
):

    compare_with_oracle(
        reference,
        hypothesis,
        limit,
    )


# =========================================================
# Exhaustive finite-domain comparison
# =========================================================


def test_exhaustive_finite_domain_oracle():

    vocabulary = (
        "a",
        "b",
        "ab",
        "ba",
    )

    sequences = [()]

    for length in (1, 2, 3):

        sequences.extend(
            product(
                vocabulary,
                repeat=length,
            )
        )

    configurations = 0
    complete_paths = 0
    optimal_paths = 0

    unique_cases = 0
    ambiguous_cases = 0

    maximum_optimal_paths = 0
    maximum_example = None

    for limit in (1, 2, 3):

        limit_configurations = 0
        limit_paths = 0
        limit_ambiguous = 0

        for reference in sequences:

            for hypothesis in sequences:

                result = compare_with_oracle(
                    reference,
                    hypothesis,
                    limit,
                )

                configurations += 1
                limit_configurations += 1

                complete_paths += (
                    result.complete_path_count
                )

                limit_paths += (
                    result.complete_path_count
                )

                optimal_paths += (
                    result.optimal_path_count
                )

                if result.optimal_path_count > 1:

                    ambiguous_cases += 1
                    limit_ambiguous += 1

                else:

                    unique_cases += 1

                if (
                    result.optimal_path_count
                    > maximum_optimal_paths
                ):

                    maximum_optimal_paths = (
                        result.optimal_path_count
                    )

                    maximum_example = (
                        reference,
                        hypothesis,
                        limit,
                    )

        print(
            f"\nGroup limit {limit}:"
            f" configurations={limit_configurations},"
            f" complete_paths={limit_paths},"
            f" ambiguous={limit_ambiguous}"
        )

    assert len(sequences) == 85

    assert configurations == 21675

    assert (
        unique_cases + ambiguous_cases
        == configurations
    )

    assert complete_paths >= optimal_paths

    assert optimal_paths >= configurations

    assert ambiguous_cases > 0
    assert unique_cases > 0

    print("\n" + "=" * 70)
    print("INDEPENDENT EXHAUSTIVE ORACLE SUMMARY")
    print("=" * 70)

    print("Sequences:", len(sequences))
    print("Configurations:", configurations)
    print("Complete paths enumerated:", complete_paths)
    print("Optimal paths counted:", optimal_paths)
    print("Unique alignment cases:", unique_cases)
    print("Ambiguous alignment cases:", ambiguous_cases)
    print("Maximum optimal paths:", maximum_optimal_paths)
    print("Maximum ambiguity example:", maximum_example)

    print("Independent candidate enumeration: PASS")
    print("Independent character distance: PASS")
    print("Independent boundary calculation: PASS")
    print("Optimal cost equivalence: PASS")
    print("Exact selected path equivalence: PASS")
    print("Ambiguity detection equivalence: PASS")
    print("Deterministic tie-breaking: PASS")
