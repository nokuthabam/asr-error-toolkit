"""Tests for exact segmentation candidate detection."""

from dataclasses import FrozenInstanceError, replace
from itertools import product

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.segmentation_candidates import (
    SegmentationCandidate,
    classify_segmentation_group,
    find_segmentation_candidates,
)

from asr_error_toolkit.segmentation_types import (
    BoundaryAnalysis,
)


def search(
    reference,
    hypothesis,
    reference_start=0,
    hypothesis_start=0,
    max_group_size=4,
):
    """Convenience wrapper around candidate discovery."""

    return find_segmentation_candidates(
        reference,
        hypothesis,
        reference_start=reference_start,
        hypothesis_start=hypothesis_start,
        max_group_size=max_group_size,
    )


# ---------------------------------------------------------
# Group classification
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "reference,hypothesis,expected",
    [
        (
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            "merge",
        ),
        (
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            "split",
        ),
        (
            ("lube", "sekhasini"),
            ("lubese", "khasini"),
            "redistribute",
        ),
        (
            ("ab", "cdef", "gh"),
            ("abc", "defgh"),
            "redistribute",
        ),
        (
            ("abc", "defgh"),
            ("ab", "cdef", "gh"),
            "redistribute",
        ),
        (
            ("a", "b", "c", "d"),
            ("abcd",),
            "merge",
        ),
        (
            ("abcd",),
            ("a", "b", "c", "d"),
            "split",
        ),
        (
            ("a",),
            ("a",),
            None,
        ),
        (
            ("a",),
            ("b",),
            None,
        ),
        (
            ("a", "b"),
            ("a", "b"),
            None,
        ),
        (
            ("ab", "cd", "ef"),
            ("ab", "c", "def"),
            None,
        ),
        (
            ("a", "b", "cd"),
            ("ab", "c", "d"),
            None,
        ),
        (
            ("a", "b"),
            ("ac",),
            None,
        ),
        (
            ("ab",),
            ("a", "c"),
            None,
        ),
        (
            ("ab", "cd"),
            ("abc", "e"),
            None,
        ),
        (
            (),
            (),
            None,
        ),
        (
            ("a",),
            (),
            None,
        ),
        (
            (),
            ("a",),
            None,
        ),
        (
            ("\u01c0a", "\u01c1b"),
            ("\u01c0a\u01c1b",),
            "merge",
        ),
        (
            ("a\u0301", "b"),
            ("a\u0301b",),
            "merge",
        ),
        (
            ("a\u0301", "b"),
            ("\u00e1b",),
            None,
        ),
        (
            ("KwaZulu", "Natal"),
            ("kwazulunatal",),
            None,
        ),
    ],
)
def test_classification(
    reference,
    hypothesis,
    expected,
):
    assert classify_segmentation_group(
        reference,
        hypothesis,
    ) == expected


# ---------------------------------------------------------
# Candidate discovery
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "reference,hypothesis,operation,removed,introduced",
    [
        (
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            "merge",
            (7,),
            (),
        ),
        (
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            "split",
            (),
            (6,),
        ),
        (
            ("lube", "sekhasini"),
            ("lubese", "khasini"),
            "redistribute",
            (4,),
            (6,),
        ),
        (
            ("ab", "cdef", "gh"),
            ("abc", "defgh"),
            "redistribute",
            (2, 6),
            (3,),
        ),
        (
            ("a", "b", "c", "d"),
            ("abcd",),
            "merge",
            (1, 2, 3),
            (),
        ),
        (
            ("abcd",),
            ("a", "b", "c", "d"),
            "split",
            (),
            (1, 2, 3),
        ),
    ],
)
def test_discover_candidate(
    reference,
    hypothesis,
    operation,
    removed,
    introduced,
):
    candidates = search(reference, hypothesis)

    assert isinstance(candidates, tuple)
    assert len(candidates) == 1

    candidate = candidates[0]

    assert isinstance(candidate, SegmentationCandidate)

    assert candidate.reference == reference
    assert candidate.hypothesis == hypothesis
    assert candidate.operation == operation

    assert candidate.reference_start == 0
    assert candidate.hypothesis_start == 0

    assert candidate.reference_size == len(reference)
    assert candidate.hypothesis_size == len(hypothesis)

    assert candidate.reference_end == len(reference)
    assert candidate.hypothesis_end == len(hypothesis)

    assert candidate.reference_indices == tuple(
        range(len(reference))
    )

    assert candidate.hypothesis_indices == tuple(
        range(len(hypothesis))
    )

    assert candidate.concatenated_text == "".join(reference)
    assert candidate.concatenated_text == "".join(hypothesis)

    assert candidate.boundary_analysis.preserved_boundaries == ()

    assert candidate.boundary_analysis.removed_boundaries == (
        removed
    )

    assert candidate.boundary_analysis.introduced_boundaries == (
        introduced
    )

    assert candidate.total_boundary_errors == (
        len(removed) + len(introduced)
    )


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        ((), ()),
        (("a",), ()),
        ((), ("a",)),
        (("a",), ("a",)),
        (("a",), ("b",)),
        (("a", "b"), ("a", "b")),
        (("a", "b"), ("ac",)),
        (("umlando",), ("mlando",)),
    ],
)
def test_no_candidate(reference, hypothesis):
    assert search(reference, hypothesis) == ()


def test_correct_neighbouring_words_excluded():
    reference = (
        "uhlaka",
        "lube",
        "sekhasini",
        "namhlanje",
    )

    hypothesis = (
        "uhlaka",
        "lubese",
        "khasini",
        "namhlanje",
    )

    assert search(reference, hypothesis) == ()

    candidates = search(
        reference,
        hypothesis,
        reference_start=1,
        hypothesis_start=1,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.operation == "redistribute"

    assert candidate.reference == (
        "lube", "sekhasini"
    )

    assert candidate.hypothesis == (
        "lubese", "khasini"
    )

    assert candidate.reference_indices == (1, 2)
    assert candidate.hypothesis_indices == (1, 2)

    assert candidate.reference_end == 3
    assert candidate.hypothesis_end == 3

    assert search(
        reference,
        hypothesis,
        reference_start=3,
        hypothesis_start=3,
    ) == ()


def test_independent_events_not_combined():
    reference = ("a", "b", "cd")
    hypothesis = ("ab", "c", "d")

    first = search(reference, hypothesis)

    assert len(first) == 1
    assert first[0].operation == "merge"

    second = search(
        reference,
        hypothesis,
        reference_start=first[0].reference_end,
        hypothesis_start=first[0].hypothesis_end,
    )

    assert len(second) == 1
    assert second[0].operation == "split"

    assert second[0].reference_end == len(reference)
    assert second[0].hypothesis_end == len(hypothesis)


def test_offset_starting_positions():
    reference = (
        "extra",
        "another",
        "kwazulu",
        "natal",
        "namhlanje",
    )

    hypothesis = (
        "kwazulunatal",
        "namhlanje",
    )

    candidates = search(
        reference,
        hypothesis,
        reference_start=2,
        hypothesis_start=0,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.reference_start == 2
    assert candidate.hypothesis_start == 0

    assert candidate.reference_indices == (2, 3)
    assert candidate.hypothesis_indices == (0,)

    assert candidate.reference_end == 4
    assert candidate.hypothesis_end == 1


def test_lwazi_prediction_example():
    reference = (
        "me",
        "amashum",
        "ama",
        "amane",
    )

    hypothesis = (
        "me",
        "amashumama",
        "amane",
    )

    candidates = search(
        reference,
        hypothesis,
        reference_start=1,
        hypothesis_start=1,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.operation == "merge"

    assert candidate.reference == ("amashum", "ama")
    assert candidate.hypothesis == ("amashumama",)

    assert candidate.boundary_analysis.removed_boundaries == (
        7,
    )

    assert candidate.reference_end == 3
    assert candidate.hypothesis_end == 2


# ---------------------------------------------------------
# Group-size limits and terminal positions
# ---------------------------------------------------------


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("reverse", [False, True])
def test_group_size_limit(limit, reverse):
    reference = ("a", "b", "c", "d", "e")
    hypothesis = ("abcde",)

    if reverse:
        reference, hypothesis = hypothesis, reference

    candidates = search(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    if limit < 5:
        assert candidates == ()
    else:
        assert len(candidates) == 1

        assert candidates[0].operation == (
            "split" if reverse else "merge"
        )


def test_default_group_size():
    assert len(
        search(
            ("a", "b", "c", "d"),
            ("abcd",),
        )
    ) == 1

    assert search(
        ("a", "b", "c", "d", "e"),
        ("abcde",),
    ) == ()


@pytest.mark.parametrize(
    "reference_start,hypothesis_start",
    [
        (2, 0),
        (0, 1),
        (2, 1),
    ],
)
def test_terminal_positions(
    reference_start,
    hypothesis_start,
):
    assert search(
        ("a", "b"),
        ("ab",),
        reference_start=reference_start,
        hypothesis_start=hypothesis_start,
    ) == ()


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------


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
    ],
)
@pytest.mark.parametrize(
    "side",
    ["reference", "hypothesis"],
)
def test_invalid_word_sequences(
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
        classify_segmentation_group(
            reference,
            hypothesis,
        )

    with pytest.raises(error_type):
        search(reference, hypothesis)


@pytest.mark.parametrize(
    "value,error_type",
    [
        (True, TypeError),
        (False, TypeError),
        (None, TypeError),
        (0.5, TypeError),
        ("0", TypeError),
        (-1, ValueError),
        (3, ValueError),
    ],
)
@pytest.mark.parametrize(
    "side",
    ["reference_start", "hypothesis_start"],
)
def test_invalid_start_indices(
    value,
    error_type,
    side,
):
    arguments = {
        "reference_start": 0,
        "hypothesis_start": 0,
    }

    arguments[side] = value

    with pytest.raises(error_type):
        search(
            ("a", "b"),
            ("ab",),
            **arguments,
        )


@pytest.mark.parametrize(
    "value,error_type",
    [
        (True, TypeError),
        (False, TypeError),
        (None, TypeError),
        (1.5, TypeError),
        ("4", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_invalid_group_size(value, error_type):
    with pytest.raises(error_type):
        search(
            ("a", "b"),
            ("ab",),
            max_group_size=value,
        )


# ---------------------------------------------------------
# Candidate object validation
# ---------------------------------------------------------


@pytest.fixture
def valid_candidate():
    return search(
        ("a", "b"),
        ("ab",),
    )[0]


def test_candidate_immutable(valid_candidate):
    with pytest.raises(FrozenInstanceError):
        valid_candidate.operation = "split"


@pytest.mark.parametrize(
    "operation",
    [
        "split",
        "redistribute",
        "equal",
        "unknown",
        None,
    ],
)
def test_invalid_candidate_operation(
    valid_candidate,
    operation,
):
    with pytest.raises(ValueError):
        replace(
            valid_candidate,
            operation=operation,
        )


@pytest.mark.parametrize(
    "value,error_type",
    [
        (-1, ValueError),
        (True, TypeError),
        (0.5, TypeError),
        (None, TypeError),
    ],
)
@pytest.mark.parametrize(
    "side",
    ["reference_start", "hypothesis_start"],
)
def test_invalid_candidate_start(
    valid_candidate,
    value,
    error_type,
    side,
):
    with pytest.raises(error_type):
        replace(
            valid_candidate,
            **{side: value},
        )


@pytest.mark.parametrize(
    "value",
    [None, {}, (), "boundaries"],
)
def test_invalid_candidate_boundary_type(
    valid_candidate,
    value,
):
    with pytest.raises(TypeError):
        replace(
            valid_candidate,
            boundary_analysis=value,
        )


def test_inconsistent_candidate_boundaries(
    valid_candidate,
):
    with pytest.raises(ValueError):
        replace(
            valid_candidate,
            boundary_analysis=BoundaryAnalysis(
                (2,), ()
            ),
        )


def test_nonminimal_candidate_rejected():
    with pytest.raises(ValueError):
        SegmentationCandidate(
            reference=("ab", "cd", "ef"),
            hypothesis=("ab", "c", "def"),
            operation="redistribute",
            reference_start=0,
            hypothesis_start=0,
            boundary_analysis=BoundaryAnalysis(
                (2, 4),
                (2, 3),
            ),
        )


def test_identical_candidate_rejected():
    with pytest.raises(ValueError):
        SegmentationCandidate(
            reference=("a", "b"),
            hypothesis=("a", "b"),
            operation="redistribute",
            reference_start=0,
            hypothesis_start=0,
            boundary_analysis=BoundaryAnalysis(
                (1,),
                (1,),
            ),
        )


# ---------------------------------------------------------
# Independent endpoint-based oracle
# ---------------------------------------------------------


def candidate_oracle(
    reference,
    hypothesis,
    reference_start,
    hypothesis_start,
    max_group_size,
):
    """Determine the minimal candidate using shared endpoints.

    This implementation does not use the production
    classifier, boundary extractor or candidate model.
    """

    def endpoints(words, start):
        result = {}
        characters = ""

        for index, word in enumerate(
            words[start:start + max_group_size],
            start=1,
        ):
            characters += word

            result[len(characters)] = (
                index,
                characters,
            )

        return result

    reference_endpoints = endpoints(
        reference,
        reference_start,
    )

    hypothesis_endpoints = endpoints(
        hypothesis,
        hypothesis_start,
    )

    shared = (
        reference_endpoints.keys()
        & hypothesis_endpoints.keys()
    )

    if not shared:
        return ()

    endpoint = min(shared)

    reference_size, reference_text = (
        reference_endpoints[endpoint]
    )

    hypothesis_size, hypothesis_text = (
        hypothesis_endpoints[endpoint]
    )

    if reference_text != hypothesis_text:
        return ()

    if reference_size == hypothesis_size == 1:
        return ()

    if hypothesis_size == 1:
        operation = "merge"
    elif reference_size == 1:
        operation = "split"
    else:
        operation = "redistribute"

    removed = tuple(
        sorted(
            position
            for position in reference_endpoints
            if position < endpoint
        )
    )

    introduced = tuple(
        sorted(
            position
            for position in hypothesis_endpoints
            if position < endpoint
        )
    )

    return (
        (
            operation,
            reference_size,
            hypothesis_size,
            removed,
            introduced,
        ),
    )


def candidate_signature(candidates):
    """Convert production candidates to oracle signatures."""

    return tuple(
        (
            candidate.operation,
            candidate.reference_size,
            candidate.hypothesis_size,
            candidate.boundary_analysis.removed_boundaries,
            candidate.boundary_analysis.introduced_boundaries,
        )
        for candidate in candidates
    )


# ---------------------------------------------------------
# Exhaustive finite-domain verification
# ---------------------------------------------------------


def test_exhaustive_small_sequences():
    vocabulary = ("a", "b", "ab", "ba")

    sequences = [
        words
        for size in range(4)
        for words in product(
            vocabulary,
            repeat=size,
        )
    ]

    comparisons = 0

    for reference in sequences:
        for hypothesis in sequences:
            for limit in (1, 2, 3):
                actual = search(
                    reference,
                    hypothesis,
                    max_group_size=limit,
                )

                expected = candidate_oracle(
                    reference,
                    hypothesis,
                    0,
                    0,
                    limit,
                )

                assert candidate_signature(actual) == expected, (
                    reference,
                    hypothesis,
                    limit,
                )

                assert len(actual) <= 1

                comparisons += 1

    assert comparisons == 21675


# ---------------------------------------------------------
# Property-based candidate discovery
# ---------------------------------------------------------


ALPHABET = (
    list("abcd")
    + [
        "\u01c0",
        "\u01c1",
        "\u01c3",
        "\u0301",
        "\u00e1",
    ]
)


WORD_STRATEGY = st.text(
    alphabet=st.sampled_from(ALPHABET),
    min_size=1,
    max_size=8,
)


WORDS_STRATEGY = st.lists(
    WORD_STRATEGY,
    min_size=0,
    max_size=10,
).map(tuple)


@st.composite
def search_cases(draw):
    reference = draw(WORDS_STRATEGY)
    hypothesis = draw(WORDS_STRATEGY)

    reference_start = draw(
        st.integers(
            min_value=0,
            max_value=len(reference),
        )
    )

    hypothesis_start = draw(
        st.integers(
            min_value=0,
            max_value=len(hypothesis),
        )
    )

    limit = draw(
        st.integers(
            min_value=1,
            max_value=8,
        )
    )

    return (
        reference,
        hypothesis,
        reference_start,
        hypothesis_start,
        limit,
    )


@given(case=search_cases())
@settings(max_examples=500)
def test_property_oracle_agreement(case):
    reference, hypothesis, ref_start, hyp_start, limit = case

    actual = search(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    expected = candidate_oracle(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    assert candidate_signature(actual) == expected


@given(case=search_cases())
@settings(max_examples=300)
def test_property_candidate_uniqueness(case):
    reference, hypothesis, ref_start, hyp_start, limit = case

    candidates = search(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    assert len(candidates) <= 1


@given(case=search_cases())
@settings(max_examples=300)
def test_property_candidate_soundness(case):
    reference, hypothesis, ref_start, hyp_start, limit = case

    candidates = search(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    for candidate in candidates:
        assert candidate.reference == reference[
            ref_start:candidate.reference_end
        ]

        assert candidate.hypothesis == hypothesis[
            hyp_start:candidate.hypothesis_end
        ]

        assert 1 <= candidate.reference_size <= limit
        assert 1 <= candidate.hypothesis_size <= limit

        assert "".join(candidate.reference) == (
            "".join(candidate.hypothesis)
        )

        assert candidate.reference != candidate.hypothesis

        assert candidate.boundary_analysis.preserved_boundaries == ()

        assert candidate.total_boundary_errors > 0

        assert candidate.reference_indices == tuple(
            range(ref_start, candidate.reference_end)
        )

        assert candidate.hypothesis_indices == tuple(
            range(hyp_start, candidate.hypothesis_end)
        )


@given(case=search_cases())
@settings(max_examples=300)
def test_property_determinism(case):
    reference, hypothesis, ref_start, hyp_start, limit = case

    first = search(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    second = search(
        reference,
        hypothesis,
        ref_start,
        hyp_start,
        limit,
    )

    assert first == second


# ---------------------------------------------------------
# Generated matching partitions
# ---------------------------------------------------------


@st.composite
def minimal_matching_groups(draw):
    """Generate exact groups without shared boundaries."""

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
            st.integers(min_value=0, max_value=2),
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

    reference = partition(reference_boundaries)
    hypothesis = partition(hypothesis_boundaries)

    return (
        reference,
        hypothesis,
        reference_boundaries,
        hypothesis_boundaries,
    )


@given(data=minimal_matching_groups())
@settings(max_examples=500)
def test_property_generated_candidate_completeness(data):
    reference, hypothesis, ref_boundaries, hyp_boundaries = data

    limit = max(
        len(reference),
        len(hypothesis),
    )

    candidates = search(
        reference,
        hypothesis,
        max_group_size=limit,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.reference == reference
    assert candidate.hypothesis == hypothesis

    assert set(
        candidate.boundary_analysis.removed_boundaries
    ) == ref_boundaries

    assert set(
        candidate.boundary_analysis.introduced_boundaries
    ) == hyp_boundaries

    assert candidate.total_boundary_errors == (
        len(ref_boundaries) + len(hyp_boundaries)
    )

    assert candidate_signature(candidates) == (
        candidate_oracle(
            reference,
            hypothesis,
            0,
            0,
            limit,
        )
    )


@given(data=minimal_matching_groups())
@settings(max_examples=300)
def test_property_candidate_symmetry(data):
    reference, hypothesis, _, _ = data

    limit = max(
        len(reference),
        len(hypothesis),
    )

    forward = search(
        reference,
        hypothesis,
        max_group_size=limit,
    )[0]

    reverse = search(
        hypothesis,
        reference,
        max_group_size=limit,
    )[0]

    reverse_operations = {
        "merge": "split",
        "split": "merge",
        "redistribute": "redistribute",
    }

    assert reverse.operation == (
        reverse_operations[forward.operation]
    )

    assert forward.reference == reverse.hypothesis
    assert forward.hypothesis == reverse.reference

    assert forward.boundary_analysis.removed_boundaries == (
        reverse.boundary_analysis.introduced_boundaries
    )

    assert forward.boundary_analysis.introduced_boundaries == (
        reverse.boundary_analysis.removed_boundaries
    )

    assert forward.total_boundary_errors == (
        reverse.total_boundary_errors
    )


@given(data=minimal_matching_groups())
@settings(max_examples=300)
def test_property_group_limit_exclusion(data):
    reference, hypothesis, _, _ = data

    required_limit = max(
        len(reference),
        len(hypothesis),
    )

    assert required_limit >= 2

    assert search(
        reference,
        hypothesis,
        max_group_size=required_limit - 1,
    ) == ()


@given(
    data=minimal_matching_groups(),
    reference_prefix=WORDS_STRATEGY,
    hypothesis_prefix=WORDS_STRATEGY,
    reference_suffix=WORDS_STRATEGY,
    hypothesis_suffix=WORDS_STRATEGY,
)
@settings(max_examples=300)
def test_property_candidate_locality(
    data,
    reference_prefix,
    hypothesis_prefix,
    reference_suffix,
    hypothesis_suffix,
):
    reference, hypothesis, _, _ = data

    limit = max(
        len(reference),
        len(hypothesis),
    )

    original = search(
        reference,
        hypothesis,
        max_group_size=limit,
    )[0]

    extended_reference = (
        reference_prefix
        + reference
        + reference_suffix
    )

    extended_hypothesis = (
        hypothesis_prefix
        + hypothesis
        + hypothesis_suffix
    )

    candidates = search(
        extended_reference,
        extended_hypothesis,
        reference_start=len(reference_prefix),
        hypothesis_start=len(hypothesis_prefix),
        max_group_size=limit,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.operation == original.operation
    assert candidate.reference == original.reference
    assert candidate.hypothesis == original.hypothesis

    assert candidate.boundary_analysis == (
        original.boundary_analysis
    )

    assert candidate.reference_start == len(
        reference_prefix
    )

    assert candidate.hypothesis_start == len(
        hypothesis_prefix
    )


@given(data=minimal_matching_groups())
@settings(max_examples=300)
def test_property_common_prefix_excluded(data):
    reference, hypothesis, _, _ = data

    reference = ("prefix",) + reference
    hypothesis = ("prefix",) + hypothesis

    limit = max(
        len(reference),
        len(hypothesis),
    )

    assert search(
        reference,
        hypothesis,
        max_group_size=limit,
    ) == ()


@given(data=minimal_matching_groups())
@settings(max_examples=300)
def test_property_boundary_word_count_conservation(data):
    reference, hypothesis, _, _ = data

    limit = max(
        len(reference),
        len(hypothesis),
    )

    candidate = search(
        reference,
        hypothesis,
        max_group_size=limit,
    )[0]

    boundaries = candidate.boundary_analysis

    assert (
        candidate.hypothesis_size
        - candidate.reference_size
    ) == (
        boundaries.introduced_boundary_count
        - boundaries.removed_boundary_count
    )
