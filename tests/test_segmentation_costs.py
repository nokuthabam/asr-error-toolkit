"""Tests for hybrid segmentation alignment costs."""

from dataclasses import FrozenInstanceError
from functools import reduce
from operator import add

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.segmentation_costs import (
    AlignmentCost,
    ZERO_COST,
    calculate_transition_cost,
    transition_priority,
)

from asr_error_toolkit.segmentation_candidates import (
    find_segmentation_candidates,
)

from asr_error_toolkit.segmentation_types import (
    SUPPORTED_SEGMENTATION_OPERATIONS,
)


# =========================================================
# 1. Alignment cost data model
# =========================================================


def test_default_cost():
    assert AlignmentCost().as_tuple == (0, 0, 0, 0)


def test_zero_cost():
    assert ZERO_COST == AlignmentCost()


def test_cost_fields():
    cost = AlignmentCost(1, 2, 3, 4)

    assert cost.ordinary_edits == 1
    assert cost.character_edits == 2
    assert cost.boundary_errors == 3
    assert cost.affected_words == 4


def test_tuple_representation():
    assert AlignmentCost(1, 2, 3, 4).as_tuple == (
        1, 2, 3, 4
    )


def test_cost_immutable():
    cost = AlignmentCost()

    with pytest.raises(FrozenInstanceError):
        cost.ordinary_edits = 1


def test_cost_hashable():
    first = AlignmentCost(1, 2, 3, 4)
    second = AlignmentCost(1, 2, 3, 4)

    assert first == second
    assert hash(first) == hash(second)
    assert len({first, second}) == 1


@pytest.mark.parametrize(
    "field",
    [
        "ordinary_edits",
        "character_edits",
        "boundary_errors",
        "affected_words",
    ],
)
@pytest.mark.parametrize(
    "value",
    [True, False, None, 1.5, "1", [], {}],
)
def test_invalid_cost_component_type(field, value):
    with pytest.raises(TypeError):
        AlignmentCost(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "ordinary_edits",
        "character_edits",
        "boundary_errors",
        "affected_words",
    ],
)
@pytest.mark.parametrize("value", [-1, -100])
def test_negative_cost_component(field, value):
    with pytest.raises(ValueError):
        AlignmentCost(**{field: value})


def test_large_integer_cost():
    value = 10 ** 30

    cost = AlignmentCost(
        value,
        value,
        value,
        value,
    )

    assert cost.as_tuple == (value,) * 4


# =========================================================
# 2. Lexicographic comparison
# =========================================================


@pytest.mark.parametrize(
    "lower,higher",
    [
        (
            (0, 100, 100, 100),
            (1, 0, 0, 0),
        ),
        (
            (1, 0, 100, 100),
            (1, 1, 0, 0),
        ),
        (
            (1, 1, 0, 100),
            (1, 1, 1, 0),
        ),
        (
            (1, 1, 1, 0),
            (1, 1, 1, 1),
        ),
    ],
)
def test_lexicographic_priority(lower, higher):
    first = AlignmentCost(*lower)
    second = AlignmentCost(*higher)

    assert first < second
    assert first <= second
    assert second > first
    assert second >= first
    assert first != second


def test_equal_cost_comparison():
    first = AlignmentCost(1, 2, 3, 4)
    second = AlignmentCost(1, 2, 3, 4)

    assert first == second
    assert first <= second
    assert first >= second
    assert not first < second
    assert not first > second


def test_zero_cost_is_minimum():
    assert ZERO_COST < AlignmentCost(0, 0, 0, 1)


# =========================================================
# 3. Cost addition
# =========================================================


def test_componentwise_addition():
    first = AlignmentCost(1, 2, 3, 4)
    second = AlignmentCost(5, 6, 7, 8)

    assert first + second == AlignmentCost(
        6, 8, 10, 12
    )


def test_addition_preserves_operands():
    first = AlignmentCost(1, 2, 3, 4)
    second = AlignmentCost(5, 6, 7, 8)

    result = first + second

    assert first.as_tuple == (1, 2, 3, 4)
    assert second.as_tuple == (5, 6, 7, 8)
    assert result.as_tuple == (6, 8, 10, 12)


def test_additive_identity():
    cost = AlignmentCost(1, 2, 3, 4)

    assert ZERO_COST + cost == cost
    assert cost + ZERO_COST == cost


@pytest.mark.parametrize(
    "invalid",
    [None, 1, 1.5, "cost", (), [], {}],
)
def test_invalid_addition(invalid):
    with pytest.raises(TypeError):
        _ = ZERO_COST + invalid


def test_empty_cost_accumulation():
    assert reduce(add, (), ZERO_COST) == ZERO_COST


def test_multiple_cost_accumulation():
    costs = (
        AlignmentCost(1, 1, 0, 0),
        AlignmentCost(0, 0, 1, 3),
        AlignmentCost(0, 0, 2, 4),
        AlignmentCost(1, 5, 0, 0),
    )

    assert reduce(
        add,
        costs,
        ZERO_COST,
    ).as_tuple == (2, 6, 3, 7)


# =========================================================
# 4. Valid transition costs
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,operation,expected",
    [
        (
            ("umlando",),
            ("umlando",),
            "equal",
            (0, 0, 0, 0),
        ),
        (
            ("umlando",),
            ("mlando",),
            "substitute",
            (1, 1, 0, 0),
        ),
        (
            ("abc",),
            ("xyz",),
            "substitute",
            (1, 3, 0, 0),
        ),
        (
            ("abc",),
            ("ab",),
            "substitute",
            (1, 1, 0, 0),
        ),
        (
            ("ab",),
            ("abc",),
            "substitute",
            (1, 1, 0, 0),
        ),
        (
            ("namhlanje",),
            (),
            "delete",
            (1, 9, 0, 0),
        ),
        (
            (),
            ("manje",),
            "insert",
            (1, 5, 0, 0),
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            "merge",
            (0, 0, 1, 3),
        ),
        (
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            "split",
            (0, 0, 1, 3),
        ),
        (
            ("lube", "sekhasini"),
            ("lubese", "khasini"),
            "redistribute",
            (0, 0, 2, 4),
        ),
        (
            ("ab", "cdef", "gh"),
            ("abc", "defgh"),
            "redistribute",
            (0, 0, 3, 5),
        ),
        (
            ("abc", "defgh"),
            ("ab", "cdef", "gh"),
            "redistribute",
            (0, 0, 3, 5),
        ),
        (
            ("a", "b", "c", "d"),
            ("abcd",),
            "merge",
            (0, 0, 3, 5),
        ),
        (
            ("abcd",),
            ("a", "b", "c", "d"),
            "split",
            (0, 0, 3, 5),
        ),
        (
            ("a", "b", "c", "d", "e"),
            ("abcde",),
            "merge",
            (0, 0, 4, 6),
        ),
        (
            ("abcde",),
            ("a", "b", "c", "d", "e"),
            "split",
            (0, 0, 4, 6),
        ),
    ],
)
def test_transition_cost(
    reference,
    hypothesis,
    operation,
    expected,
):
    cost = calculate_transition_cost(
        reference,
        hypothesis,
        operation,
    )

    assert isinstance(cost, AlignmentCost)
    assert cost.as_tuple == expected


def test_equal_returns_zero_cost():
    assert calculate_transition_cost(
        ("a",),
        ("a",),
        "equal",
    ) == ZERO_COST


def test_structurally_valid_nonminimal_group():
    """Minimality belongs to candidate detection."""

    cost = calculate_transition_cost(
        ("ab", "cd", "ef"),
        ("ab", "c", "def"),
        "redistribute",
    )

    assert cost.as_tuple == (0, 0, 2, 6)


def test_cost_module_has_no_group_size_limit():
    reference = tuple("abcdefghij")
    hypothesis = ("abcdefghij",)

    cost = calculate_transition_cost(
        reference,
        hypothesis,
        "merge",
    )

    assert cost.as_tuple == (0, 0, 9, 11)


# =========================================================
# 5. Invalid transition structures
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,operation",
    [
        ((), (), "equal"),
        (("a",), ("b",), "equal"),
        (("a", "b"), ("a", "b"), "equal"),
        (("a",), (), "equal"),
        (("a",), ("a",), "substitute"),
        ((), (), "substitute"),
        (("a", "b"), ("c",), "substitute"),
        (("a",), (), "substitute"),
        ((), ("a",), "substitute"),
        ((), (), "delete"),
        (("a",), ("b",), "delete"),
        (("a", "b"), (), "delete"),
        ((), (), "insert"),
        (("a",), ("b",), "insert"),
        ((), ("a", "b"), "insert"),
        (("a",), ("a",), "merge"),
        (("a", "b"), ("a", "b"), "merge"),
        (("a", "b"), (), "merge"),
        (("a",), ("a",), "split"),
        (("a", "b"), ("a", "b"), "split"),
        ((), ("a", "b"), "split"),
        (("a",), ("a",), "redistribute"),
        (("a", "b"), ("ab",), "redistribute"),
        (("ab",), ("a", "b"), "redistribute"),
        (("a", "b"), ("a", "b"), "redistribute"),
        (("a", "b"), ("ac",), "merge"),
        (("ab",), ("a", "c"), "split"),
        (("ab", "cd"), ("abc", "e"), "redistribute"),
    ],
)
def test_invalid_transition_structure(
    reference,
    hypothesis,
    operation,
):
    with pytest.raises(ValueError):
        calculate_transition_cost(
            reference,
            hypothesis,
            operation,
        )


@pytest.mark.parametrize(
    "operation",
    [
        "unknown",
        "MERGE",
        "",
        None,
        1,
        [],
    ],
)
def test_unsupported_transition_operation(operation):
    with pytest.raises(ValueError):
        calculate_transition_cost(
            ("a",),
            ("a",),
            operation,
        )


@pytest.mark.parametrize(
    "invalid,error_type",
    [
        (["a"], TypeError),
        ("a", TypeError),
        (None, TypeError),
        ((1,), TypeError),
        (("",), ValueError),
        (("a b",), ValueError),
        (("a\tb",), ValueError),
        (("a\nb",), ValueError),
        (("a\u00a0b",), ValueError),
    ],
)
@pytest.mark.parametrize(
    "side",
    ["reference", "hypothesis"],
)
def test_invalid_word_inputs(
    invalid,
    error_type,
    side,
):
    reference = ("a",)
    hypothesis = ("a",)

    if side == "reference":
        reference = invalid
    else:
        hypothesis = invalid

    with pytest.raises(error_type):
        calculate_transition_cost(
            reference,
            hypothesis,
            "equal",
        )


# =========================================================
# 6. Unicode character costs
# =========================================================


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        (
            ("\u01c0a",),
            ("\u01c1a",),
            1,
        ),
        (
            ("\u01c3a",),
            ("a",),
            1,
        ),
        (
            ("a\u0301",),
            ("a",),
            1,
        ),
        (
            ("a\u0301",),
            ("\u00e1",),
            2,
        ),
        (
            ("\U0001f600a",),
            ("a",),
            1,
        ),
        (
            ("A",),
            ("a",),
            1,
        ),
    ],
)
def test_unicode_substitution_cost(
    reference,
    hypothesis,
    expected,
):
    cost = calculate_transition_cost(
        reference,
        hypothesis,
        "substitute",
    )

    assert cost.as_tuple == (1, expected, 0, 0)


@pytest.mark.parametrize(
    "word,expected",
    [
        ("\u01c0a", 2),
        ("a\u0301", 2),
        ("\u00e1", 1),
        ("\U0001f600a", 2),
    ],
)
def test_unicode_insertion_deletion_cost(
    word,
    expected,
):
    deletion = calculate_transition_cost(
        (word,),
        (),
        "delete",
    )

    insertion = calculate_transition_cost(
        (),
        (word,),
        "insert",
    )

    assert deletion.as_tuple == (
        1, expected, 0, 0
    )

    assert insertion == deletion


def test_unicode_exact_segmentation_cost():
    cost = calculate_transition_cost(
        ("\u01c0a", "\u01c1b"),
        ("\u01c0a\u01c1b",),
        "merge",
    )

    assert cost.as_tuple == (0, 0, 1, 3)


# =========================================================
# 7. Deterministic transition priorities
# =========================================================


@pytest.mark.parametrize(
    "operation,expected",
    [
        ("equal", 0),
        ("merge", 1),
        ("split", 2),
        ("redistribute", 3),
        ("substitute", 4),
        ("delete", 5),
        ("insert", 6),
    ],
)
def test_transition_priority(operation, expected):
    assert transition_priority(operation) == expected


def test_priorities_cover_all_operations():
    priorities = [
        transition_priority(operation)
        for operation in SUPPORTED_SEGMENTATION_OPERATIONS
    ]

    assert len(priorities) == 7
    assert set(priorities) == set(range(7))


@pytest.mark.parametrize(
    "operation",
    ["unknown", "", None, 1, []],
)
def test_invalid_transition_priority(operation):
    with pytest.raises(ValueError):
        transition_priority(operation)


# =========================================================
# 8. Adversarial regression cases
# =========================================================


def path_cost(transitions):
    return reduce(
        add,
        (
            calculate_transition_cost(
                reference,
                hypothesis,
                operation,
            )
            for reference, hypothesis, operation
            in transitions
        ),
        ZERO_COST,
    )


def test_hybrid_prefers_character_preserving_merger():
    """Reference: a b; hypothesis: b b ab."""

    original_path = path_cost(
        (
            (("a",), ("b",), "substitute"),
            (("b",), ("b",), "equal"),
            ((), ("ab",), "insert"),
        )
    )

    hybrid_path = path_cost(
        (
            ((), ("b",), "insert"),
            ((), ("b",), "insert"),
            (("a", "b"), ("ab",), "merge"),
        )
    )

    assert original_path.as_tuple == (2, 3, 0, 0)
    assert hybrid_path.as_tuple == (2, 2, 1, 3)

    assert hybrid_path < original_path


def test_hybrid_preserves_word_edit_priority():
    """Reference: a ab; hypothesis: b ab abc."""

    hybrid_path = path_cost(
        (
            (("a",), ("b",), "substitute"),
            (("ab",), ("ab",), "equal"),
            ((), ("abc",), "insert"),
        )
    )

    character_first_path = path_cost(
        (
            ((), ("b",), "insert"),
            (("a",), ("ab",), "substitute"),
            (("ab",), ("abc",), "substitute"),
        )
    )

    assert hybrid_path.as_tuple == (2, 4, 0, 0)

    assert character_first_path.as_tuple == (
        3, 3, 0, 0
    )

    assert hybrid_path < character_first_path


def test_hybrid_resolves_character_correspondence():
    """Reference: a; hypothesis: b ab."""

    first = path_cost(
        (
            (("a",), ("b",), "substitute"),
            ((), ("ab",), "insert"),
        )
    )

    second = path_cost(
        (
            ((), ("b",), "insert"),
            (("a",), ("ab",), "substitute"),
        )
    )

    assert first.as_tuple == (2, 3, 0, 0)
    assert second.as_tuple == (2, 2, 0, 0)

    assert second < first


def test_mixed_character_boundary_error_limitation():
    """Exact grouping cannot absorb character differences."""

    first = path_cost(
        (
            (
                ("kwazulu",),
                ("kwazulunatali",),
                "substitute",
            ),
            (("natal",), (), "delete"),
        )
    )

    second = path_cost(
        (
            (("kwazulu",), (), "delete"),
            (
                ("natal",),
                ("kwazulunatali",),
                "substitute",
            ),
        )
    )

    assert first.as_tuple == (2, 11, 0, 0)
    assert second.as_tuple == (2, 15, 0, 0)

    assert first < second


# =========================================================
# 9. Independent character distance oracle
# =========================================================


def character_distance_oracle(reference, hypothesis):
    """Small independent unit-cost distance implementation."""

    previous = list(range(len(hypothesis) + 1))

    for i, reference_character in enumerate(
        reference,
        start=1,
    ):
        current = [i]

        for j, hypothesis_character in enumerate(
            hypothesis,
            start=1,
        ):
            substitution = (
                previous[j - 1]
                + int(
                    reference_character
                    != hypothesis_character
                )
            )

            deletion = previous[j] + 1
            insertion = current[j - 1] + 1

            current.append(
                min(
                    substitution,
                    deletion,
                    insertion,
                )
            )

        previous = current

    return previous[-1]


# =========================================================
# 10. Property-based mathematical verification
# =========================================================


COST_STRATEGY = st.builds(
    AlignmentCost,
    ordinary_edits=st.integers(0, 10000),
    character_edits=st.integers(0, 10000),
    boundary_errors=st.integers(0, 10000),
    affected_words=st.integers(0, 10000),
)


@given(first=COST_STRATEGY, second=COST_STRATEGY)
@settings(max_examples=300)
def test_property_tuple_order_equivalence(first, second):
    assert (first < second) == (
        first.as_tuple < second.as_tuple
    )

    assert (first == second) == (
        first.as_tuple == second.as_tuple
    )


@given(first=COST_STRATEGY, second=COST_STRATEGY)
@settings(max_examples=300)
def test_property_componentwise_addition(first, second):
    expected = tuple(
        left + right
        for left, right in zip(
            first.as_tuple,
            second.as_tuple,
        )
    )

    assert (first + second).as_tuple == expected


@given(cost=COST_STRATEGY)
@settings(max_examples=300)
def test_property_additive_identity(cost):
    assert ZERO_COST + cost == cost
    assert cost + ZERO_COST == cost


@given(first=COST_STRATEGY, second=COST_STRATEGY)
@settings(max_examples=300)
def test_property_commutativity(first, second):
    assert first + second == second + first


@given(
    first=COST_STRATEGY,
    second=COST_STRATEGY,
    third=COST_STRATEGY,
)
@settings(max_examples=300)
def test_property_associativity(first, second, third):
    assert (first + second) + third == (
        first + (second + third)
    )


@given(
    first=COST_STRATEGY,
    second=COST_STRATEGY,
    extension=COST_STRATEGY,
)
@settings(max_examples=500)
def test_property_translation_invariance(
    first,
    second,
    extension,
):
    assert (first < second) == (
        first + extension < second + extension
    )

    assert (first == second) == (
        first + extension == second + extension
    )


@given(
    cost=COST_STRATEGY,
    extension=COST_STRATEGY,
)
@settings(max_examples=300)
def test_property_nonnegative_extension(cost, extension):
    assert cost + extension >= cost


@given(
    costs=st.lists(
        COST_STRATEGY,
        min_size=0,
        max_size=30,
    )
)
@settings(max_examples=300)
def test_property_cost_accumulation(costs):
    expected = tuple(
        sum(
            cost.as_tuple[index]
            for cost in costs
        )
        for index in range(4)
    )

    actual = reduce(add, costs, ZERO_COST)

    assert actual.as_tuple == expected


# =========================================================
# 11. Property-based character cost verification
# =========================================================


ALPHABET = (
    list("abcd")
    + [
        "\u01c0",
        "\u01c1",
        "\u01c3",
        "\u0301",
        "\u00e1",
        "\U0001f600",
    ]
)


WORD_STRATEGY = st.text(
    alphabet=st.sampled_from(ALPHABET),
    min_size=1,
    max_size=30,
)


@given(
    reference=WORD_STRATEGY,
    hypothesis=WORD_STRATEGY,
)
@settings(max_examples=500)
def test_property_character_distance_oracle(
    reference,
    hypothesis,
):
    operation = (
        "equal"
        if reference == hypothesis
        else "substitute"
    )

    cost = calculate_transition_cost(
        (reference,),
        (hypothesis,),
        operation,
    )

    expected = character_distance_oracle(
        reference,
        hypothesis,
    )

    assert cost.character_edits == expected

    assert cost.ordinary_edits == int(
        reference != hypothesis
    )

    assert cost.boundary_errors == 0
    assert cost.affected_words == 0


@given(
    reference=WORD_STRATEGY,
    hypothesis=WORD_STRATEGY,
)
@settings(max_examples=300)
def test_property_substitution_symmetry(
    reference,
    hypothesis,
):
    operation = (
        "equal"
        if reference == hypothesis
        else "substitute"
    )

    forward = calculate_transition_cost(
        (reference,),
        (hypothesis,),
        operation,
    )

    reverse = calculate_transition_cost(
        (hypothesis,),
        (reference,),
        operation,
    )

    assert forward == reverse


@given(word=WORD_STRATEGY)
@settings(max_examples=300)
def test_property_insertion_deletion_symmetry(word):
    deletion = calculate_transition_cost(
        (word,),
        (),
        "delete",
    )

    insertion = calculate_transition_cost(
        (),
        (word,),
        "insert",
    )

    assert deletion == insertion

    assert deletion.as_tuple == (
        1, len(word), 0, 0
    )


# =========================================================
# 12. Property-based segmentation cost verification
# =========================================================


@given(
    words=st.lists(
        WORD_STRATEGY,
        min_size=2,
        max_size=8,
    ).map(tuple)
)
@settings(max_examples=300)
def test_property_merge_split_symmetry(words):
    combined = ("".join(words),)

    merger = calculate_transition_cost(
        words,
        combined,
        "merge",
    )

    split = calculate_transition_cost(
        combined,
        words,
        "split",
    )

    assert merger == split

    assert merger.as_tuple == (
        0,
        0,
        len(words) - 1,
        len(words) + 1,
    )


@st.composite
def exact_partition_pairs(draw):
    text = draw(
        st.text(
            alphabet=st.sampled_from(ALPHABET),
            min_size=2,
            max_size=30,
        )
    )

    positions = list(range(1, len(text)))

    assignments = draw(
        st.lists(
            st.integers(0, 2),
            min_size=len(positions),
            max_size=len(positions),
        )
    )

    reference_boundaries = {
        position
        for position, assignment in zip(
            positions,
            assignments,
        )
        if assignment == 1
    }

    hypothesis_boundaries = {
        position
        for position, assignment in zip(
            positions,
            assignments,
        )
        if assignment == 2
    }

    if not reference_boundaries and not hypothesis_boundaries:
        reference_boundaries.add(
            draw(st.sampled_from(positions))
        )

    def partition(boundaries):
        endpoints = (
            [0]
            + sorted(boundaries)
            + [len(text)]
        )

        return tuple(
            text[start:end]
            for start, end in zip(
                endpoints,
                endpoints[1:],
            )
        )

    return (
        partition(reference_boundaries),
        partition(hypothesis_boundaries),
        reference_boundaries,
        hypothesis_boundaries,
    )


@given(data=exact_partition_pairs())
@settings(max_examples=500)
def test_property_candidate_cost_consistency(data):
    reference, hypothesis, ref_boundaries, hyp_boundaries = data

    candidates = find_segmentation_candidates(
        reference,
        hypothesis,
        reference_start=0,
        hypothesis_start=0,
        max_group_size=max(
            len(reference),
            len(hypothesis),
        ),
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    cost = calculate_transition_cost(
        candidate.reference,
        candidate.hypothesis,
        candidate.operation,
    )

    expected_boundaries = len(
        ref_boundaries ^ hyp_boundaries
    )

    assert cost.as_tuple == (
        0,
        0,
        expected_boundaries,
        len(reference) + len(hypothesis),
    )

    assert cost.boundary_errors == (
        candidate.total_boundary_errors
    )


@given(data=exact_partition_pairs())
@settings(max_examples=300)
def test_property_segmentation_cost_symmetry(data):
    reference, hypothesis, _, _ = data

    limit = max(
        len(reference),
        len(hypothesis),
    )

    forward = find_segmentation_candidates(
        reference,
        hypothesis,
        reference_start=0,
        hypothesis_start=0,
        max_group_size=limit,
    )[0]

    reverse = find_segmentation_candidates(
        hypothesis,
        reference,
        reference_start=0,
        hypothesis_start=0,
        max_group_size=limit,
    )[0]

    forward_cost = calculate_transition_cost(
        forward.reference,
        forward.hypothesis,
        forward.operation,
    )

    reverse_cost = calculate_transition_cost(
        reverse.reference,
        reverse.hypothesis,
        reverse.operation,
    )

    assert forward_cost == reverse_cost
