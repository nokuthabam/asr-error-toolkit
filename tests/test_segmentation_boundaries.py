"""Tests for boundary extraction and comparison."""

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.segmentation_boundaries import (
    extract_boundaries,
    compare_boundaries,
)

from asr_error_toolkit.segmentation_types import (
    BoundaryAnalysis,
)


# ---------------------------------------------------------
# Boundary extraction
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "words,expected",
    [
        ((), ()),
        (("a",), ()),
        (("umlando",), ()),
        (("kwazulu", "natal"), (7,)),
        (("lube", "sekhasini"), (4,)),
        (("lubese", "khasini"), (6,)),
        (("a", "b", "c", "d"), (1, 2, 3)),
        (("ab", "cdef", "gh"), (2, 6)),
        (("abc", "d", "efghi"), (3, 4)),
        (("\u01c0a", "\u01c1b"), (2,)),
        (("a\u0301", "b"), (2,)),
        (("\U0001f600", "ab"), (1,)),
        (("\u00e1", "b"), (1,)),
    ],
)
def test_extract_boundaries(words, expected):
    assert extract_boundaries(words) == expected


@pytest.mark.parametrize(
    "words",
    [
        [],
        ["a", "b"],
        "abc",
        None,
        123,
        ("a", 1),
        ("a", None),
        ("a", True),
    ],
)
def test_extract_invalid_types(words):
    with pytest.raises(TypeError):
        extract_boundaries(words)


@pytest.mark.parametrize(
    "words",
    [
        ("",),
        ("a", ""),
        ("a b",),
        ("a\tb",),
        ("a\nb",),
        ("a\u00a0b",),
        (" ",),
    ],
)
def test_extract_invalid_tokens(words):
    with pytest.raises(ValueError):
        extract_boundaries(words)


# ---------------------------------------------------------
# Boundary comparison
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "reference,hypothesis,preserved,removed,introduced",
    [
        (
            (),
            (),
            (),
            (),
            (),
        ),
        (
            ("umlando",),
            ("umlando",),
            (),
            (),
            (),
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulu", "natal"),
            (7,),
            (),
            (),
        ),
        (
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            (),
            (7,),
            (),
        ),
        (
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            (),
            (),
            (6,),
        ),
        (
            ("lube", "sekhasini"),
            ("lubese", "khasini"),
            (),
            (4,),
            (6,),
        ),
        (
            ("ab", "cdef", "gh"),
            ("abc", "defgh"),
            (),
            (2, 6),
            (3,),
        ),
        (
            ("ab", "cd", "ef"),
            ("ab", "c", "def"),
            (2,),
            (4,),
            (3,),
        ),
        (
            ("a", "b", "c", "d"),
            ("abcd",),
            (),
            (1, 2, 3),
            (),
        ),
        (
            ("abcd",),
            ("a", "b", "c", "d"),
            (),
            (),
            (1, 2, 3),
        ),
        (
            ("\u01c0a", "\u01c1b"),
            ("\u01c0a\u01c1b",),
            (),
            (2,),
            (),
        ),
        (
            ("a\u0301", "b"),
            ("a\u0301b",),
            (),
            (2,),
            (),
        ),
    ],
)
def test_compare_boundaries(
    reference,
    hypothesis,
    preserved,
    removed,
    introduced,
):
    result = compare_boundaries(
        reference,
        hypothesis,
    )

    assert isinstance(result, BoundaryAnalysis)

    assert result.preserved_boundaries == preserved
    assert result.removed_boundaries == removed
    assert result.introduced_boundaries == introduced

    assert result.total_boundary_errors == (
        len(removed) + len(introduced)
    )

    assert result.has_boundary_errors == bool(
        removed or introduced
    )

    assert result.reference_boundary_count == max(
        len(reference) - 1, 0
    )

    assert result.hypothesis_boundary_count == max(
        len(hypothesis) - 1, 0
    )


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        (("umlando",), ("mlando",)),
        (("kwazulu", "natal"), ("kwazulunatali",)),
        (("ab",), ("ac",)),
        (("a",), ()),
        ((), ("a",)),
        (("abc",), ("cba",)),
        (("a", "b"), ("b", "a")),
    ],
)
def test_compare_rejects_character_differences(
    reference,
    hypothesis,
):
    with pytest.raises(
        ValueError,
        match="identical concatenated character sequences",
    ):
        compare_boundaries(reference, hypothesis)


@pytest.mark.parametrize(
    "reference,hypothesis",
    [
        (("Umlando",), ("umlando",)),
        (("a\u0301",), ("\u00e1",)),
        (("\ufb01",), ("fi",)),
        (("word!",), ("word",)),
        (("\uff41",), ("a",)),
        (("Stra\u00dfe",), ("strasse",)),
    ],
)
def test_compare_does_not_normalise(
    reference,
    hypothesis,
):
    with pytest.raises(ValueError):
        compare_boundaries(reference, hypothesis)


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
def test_compare_invalid_input(
    invalid,
    error_type,
    side,
):
    with pytest.raises(error_type):
        if side == "reference":
            compare_boundaries(invalid, ("a",))
        else:
            compare_boundaries(("a",), invalid)


# ---------------------------------------------------------
# Property-based extraction tests
# ---------------------------------------------------------


ALPHABET = (
    list("abcdefghijklmnopqrstuvwxyz")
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
    max_size=15,
)


WORDS_STRATEGY = st.lists(
    WORD_STRATEGY,
    min_size=0,
    max_size=20,
).map(tuple)


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_boundary_count(words):
    boundaries = extract_boundaries(words)

    assert len(boundaries) == max(
        len(words) - 1, 0
    )


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_cumulative_offsets(words):
    boundaries = extract_boundaries(words)

    expected = tuple(
        sum(len(word) for word in words[:index])
        for index in range(1, len(words))
    )

    assert boundaries == expected


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_boundary_order_and_range(words):
    boundaries = extract_boundaries(words)

    text_length = len("".join(words))

    assert boundaries == tuple(
        sorted(set(boundaries))
    )

    assert all(
        0 < position < text_length
        for position in boundaries
    )


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_partition_reconstruction(words):
    boundaries = extract_boundaries(words)

    text = "".join(words)

    if not words:
        assert boundaries == ()
        assert text == ""
        return

    positions = (
        (0,)
        + boundaries
        + (len(text),)
    )

    reconstructed = tuple(
        text[start:end]
        for start, end in zip(
            positions,
            positions[1:],
        )
    )

    assert reconstructed == words


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_identical_segmentation(words):
    result = compare_boundaries(words, words)

    assert result.reference_boundaries == (
        result.hypothesis_boundaries
    )

    assert result.preserved_boundaries == (
        extract_boundaries(words)
    )

    assert result.removed_boundaries == ()
    assert result.introduced_boundaries == ()
    assert result.total_boundary_errors == 0
    assert not result.has_boundary_errors


# ---------------------------------------------------------
# Generated character sequence partitions
# ---------------------------------------------------------


@st.composite
def partitioned_sequences(draw):
    """Generate two partitions of an identical sequence."""

    text = draw(
        st.text(
            alphabet=st.sampled_from(ALPHABET),
            min_size=1,
            max_size=60,
        )
    )

    available = list(range(1, len(text)))

    if available:
        reference_boundaries = draw(
            st.sets(
                st.sampled_from(available),
                max_size=min(12, len(available)),
            )
        )

        hypothesis_boundaries = draw(
            st.sets(
                st.sampled_from(available),
                max_size=min(12, len(available)),
            )
        )

    else:
        reference_boundaries = set()
        hypothesis_boundaries = set()

    def partition(boundaries):
        positions = (
            [0]
            + sorted(boundaries)
            + [len(text)]
        )

        return tuple(
            text[start:end]
            for start, end in zip(
                positions,
                positions[1:],
            )
        )

    return (
        text,
        partition(reference_boundaries),
        partition(hypothesis_boundaries),
        reference_boundaries,
        hypothesis_boundaries,
    )


@given(data=partitioned_sequences())
@settings(max_examples=300)
def test_property_generated_partitions(data):
    (
        text,
        reference,
        hypothesis,
        reference_boundaries,
        hypothesis_boundaries,
    ) = data

    assert "".join(reference) == text
    assert "".join(hypothesis) == text

    result = compare_boundaries(
        reference,
        hypothesis,
    )

    assert set(result.reference_boundaries) == (
        reference_boundaries
    )

    assert set(result.hypothesis_boundaries) == (
        hypothesis_boundaries
    )

    assert set(result.preserved_boundaries) == (
        reference_boundaries & hypothesis_boundaries
    )

    assert set(result.removed_boundaries) == (
        reference_boundaries - hypothesis_boundaries
    )

    assert set(result.introduced_boundaries) == (
        hypothesis_boundaries - reference_boundaries
    )

    assert result.total_boundary_errors == len(
        reference_boundaries ^ hypothesis_boundaries
    )


@given(data=partitioned_sequences())
@settings(max_examples=300)
def test_property_comparison_symmetry(data):
    _, reference, hypothesis, _, _ = data

    forward = compare_boundaries(
        reference,
        hypothesis,
    )

    reverse = compare_boundaries(
        hypothesis,
        reference,
    )

    assert forward.preserved_boundaries == (
        reverse.preserved_boundaries
    )

    assert forward.removed_boundaries == (
        reverse.introduced_boundaries
    )

    assert forward.introduced_boundaries == (
        reverse.removed_boundaries
    )

    assert forward.total_boundary_errors == (
        reverse.total_boundary_errors
    )


@given(data=partitioned_sequences())
@settings(max_examples=300)
def test_property_boundary_conservation(data):
    _, reference, hypothesis, _, _ = data

    result = compare_boundaries(
        reference,
        hypothesis,
    )

    assert result.reference_boundary_count == (
        result.preserved_boundary_count
        + result.removed_boundary_count
    )

    assert result.hypothesis_boundary_count == (
        result.preserved_boundary_count
        + result.introduced_boundary_count
    )

    assert result.hypothesis_boundary_count - (
        result.reference_boundary_count
    ) == (
        result.introduced_boundary_count
        - result.removed_boundary_count
    )

    assert len(hypothesis) - len(reference) == (
        result.introduced_boundary_count
        - result.removed_boundary_count
    )


@given(words=WORDS_STRATEGY)
@settings(max_examples=300)
def test_property_reject_changed_character_sequence(words):
    changed = words + ("z",)

    with pytest.raises(ValueError):
        compare_boundaries(words, changed)
