"""Tests for segmentation-aware linguistic analysis data models."""

from dataclasses import FrozenInstanceError, asdict, replace
import json

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.analysis import analyse_characters
from asr_error_toolkit.analysis_types import ErrorCounts

from asr_error_toolkit.segmentation_types import (
    BoundaryAnalysis,
    SegmentationAlignmentStep,
    SegmentationAnalysis,
    SUPPORTED_SEGMENTATION_OPERATIONS,
)


def make_step(
    reference,
    hypothesis,
    operation,
    reference_start=0,
    hypothesis_start=0,
):
    """Construct a valid alignment step for testing."""

    reference_text = "".join(reference)
    hypothesis_text = "".join(hypothesis)

    def positions(words):
        return tuple(
            len("".join(words[:index]))
            for index in range(1, len(words))
        )

    boundaries = None

    if reference_text == hypothesis_text:
        boundaries = BoundaryAnalysis(
            positions(reference),
            positions(hypothesis),
        )

    return SegmentationAlignmentStep(
        reference=reference,
        hypothesis=hypothesis,
        operation=operation,
        reference_indices=tuple(
            range(
                reference_start,
                reference_start + len(reference),
            )
        ),
        hypothesis_indices=tuple(
            range(
                hypothesis_start,
                hypothesis_start + len(hypothesis),
            )
        ),
        boundary_analysis=boundaries,
        character_analysis=analyse_characters(
            reference_text,
            hypothesis_text,
            include_spaces=False,
        ),
    )


# ---------------------------------------------------------
# BoundaryAnalysis
# ---------------------------------------------------------


class TestBoundaryAnalysis:

    def test_empty_boundaries(self):
        result = BoundaryAnalysis((), ())

        assert result.reference_boundary_count == 0
        assert result.hypothesis_boundary_count == 0
        assert result.preserved_boundaries == ()
        assert result.removed_boundaries == ()
        assert result.introduced_boundaries == ()
        assert result.total_boundary_errors == 0
        assert not result.has_boundary_errors

    def test_identical_boundaries(self):
        result = BoundaryAnalysis((2, 4), (2, 4))

        assert result.preserved_boundaries == (2, 4)
        assert result.preserved_boundary_count == 2
        assert result.removed_boundary_count == 0
        assert result.introduced_boundary_count == 0
        assert not result.has_boundary_errors

    def test_removed_boundaries(self):
        result = BoundaryAnalysis((2, 4, 6), ())

        assert result.removed_boundaries == (2, 4, 6)
        assert result.removed_boundary_count == 3
        assert result.total_boundary_errors == 3
        assert result.has_boundary_errors

    def test_introduced_boundaries(self):
        result = BoundaryAnalysis((), (2, 4, 6))

        assert result.introduced_boundaries == (2, 4, 6)
        assert result.introduced_boundary_count == 3
        assert result.total_boundary_errors == 3
        assert result.has_boundary_errors

    def test_partial_boundary_overlap(self):
        result = BoundaryAnalysis(
            (2, 4, 6),
            (2, 5, 6),
        )

        assert result.preserved_boundaries == (2, 6)
        assert result.removed_boundaries == (4,)
        assert result.introduced_boundaries == (5,)

        assert result.reference_boundary_count == 3
        assert result.hypothesis_boundary_count == 3
        assert result.preserved_boundary_count == 2
        assert result.total_boundary_errors == 2

    def test_displacement(self):
        result = BoundaryAnalysis((4,), (6,))

        assert result.removed_boundaries == (4,)
        assert result.introduced_boundaries == (6,)
        assert result.total_boundary_errors == 2

    def test_immutable(self):
        result = BoundaryAnalysis((4,), (6,))

        with pytest.raises(FrozenInstanceError):
            result.reference_boundaries = (5,)

    @pytest.mark.parametrize(
        "boundaries",
        [
            [1, 2],
            "12",
            None,
            2,
            (True,),
            (False,),
            (1.5,),
            ("2",),
        ],
    )
    @pytest.mark.parametrize(
        "side",
        ["reference", "hypothesis"],
    )
    def test_invalid_boundary_types(
        self,
        boundaries,
        side,
    ):
        with pytest.raises(TypeError):
            if side == "reference":
                BoundaryAnalysis(boundaries, ())
            else:
                BoundaryAnalysis((), boundaries)

    @pytest.mark.parametrize(
        "boundaries",
        [
            (0,),
            (-1,),
            (2, 2),
            (4, 2),
            (1, 3, 2),
        ],
    )
    @pytest.mark.parametrize(
        "side",
        ["reference", "hypothesis"],
    )
    def test_invalid_boundary_values(
        self,
        boundaries,
        side,
    ):
        with pytest.raises(ValueError):
            if side == "reference":
                BoundaryAnalysis(boundaries, ())
            else:
                BoundaryAnalysis((), boundaries)


# ---------------------------------------------------------
# SegmentationAlignmentStep
# ---------------------------------------------------------


class TestSegmentationAlignmentStep:

    def test_supported_operations(self):
        assert SUPPORTED_SEGMENTATION_OPERATIONS == (
            "equal",
            "substitute",
            "delete",
            "insert",
            "merge",
            "split",
            "redistribute",
        )

    @pytest.mark.parametrize(
        "reference,hypothesis,operation",
        [
            (("omningi",), ("omningi",), "equal"),
            (("umlando",), ("mlando",), "substitute"),
            (("umlando",), (), "delete"),
            ((), ("umlando",), "insert"),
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
        ],
    )
    def test_valid_operations(
        self,
        reference,
        hypothesis,
        operation,
    ):
        step = make_step(
            reference,
            hypothesis,
            operation,
        )

        assert step.operation == operation
        assert step.reference == reference
        assert step.hypothesis == hypothesis

        assert step.reference_text == "".join(reference)
        assert step.hypothesis_text == "".join(hypothesis)

        assert step.reference_word_count == len(reference)
        assert step.hypothesis_word_count == len(hypothesis)

        assert step.is_segmentation_error == (
            operation in ("merge", "split", "redistribute")
        )

        assert step.character_analysis.reference == tuple(
            "".join(reference)
        )

        assert step.character_analysis.hypothesis == tuple(
            "".join(hypothesis)
        )

        if operation in (
            "equal",
            "merge",
            "split",
            "redistribute",
        ):
            assert step.cer == 0
            assert step.boundary_analysis is not None
        else:
            assert step.boundary_analysis is None

    def test_substitution_cer(self):
        step = make_step(
            ("umlando",),
            ("mlando",),
            "substitute",
        )

        assert step.cer == pytest.approx(1 / 7)
        assert step.character_analysis.counts.deletions == 1

    def test_deletion_cer(self):
        step = make_step(
            ("umlando",),
            (),
            "delete",
        )

        assert step.cer == 1
        assert step.character_analysis.counts.deletions == 7

    def test_insertion_cer(self):
        step = make_step(
            (),
            ("umlando",),
            "insert",
        )

        assert step.cer is None
        assert step.character_analysis.counts.insertions == 7

    def test_large_merger(self):
        step = make_step(
            ("a", "b", "c", "d"),
            ("abcd",),
            "merge",
        )

        assert step.boundary_analysis.removed_boundaries == (
            1, 2, 3
        )

        assert step.cer == 0

    def test_large_split(self):
        step = make_step(
            ("abcd",),
            ("a", "b", "c", "d"),
            "split",
        )

        assert step.boundary_analysis.introduced_boundaries == (
            1, 2, 3
        )

        assert step.cer == 0

    def test_unequal_redistribution(self):
        step = make_step(
            ("ab", "cdef", "gh"),
            ("abc", "defgh"),
            "redistribute",
        )

        assert step.boundary_analysis.removed_boundaries == (
            2, 6
        )

        assert step.boundary_analysis.introduced_boundaries == (
            3,
        )

        assert step.boundary_analysis.total_boundary_errors == 3

    def test_nonzero_starting_indices(self):
        step = make_step(
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            "merge",
            reference_start=5,
            hypothesis_start=3,
        )

        assert step.reference_indices == (5, 6)
        assert step.hypothesis_indices == (3,)

    def test_unicode_code_point_boundaries(self):
        step = make_step(
            ("\u01c0a", "\u01c1b"),
            ("\u01c0a\u01c1b",),
            "merge",
        )

        assert step.reference_text == "\u01c0a\u01c1b"
        assert step.boundary_analysis.removed_boundaries == (2,)
        assert step.cer == 0

    def test_combining_character_boundaries(self):
        step = make_step(
            ("a\u0301", "b"),
            ("a\u0301b",),
            "merge",
        )

        assert step.boundary_analysis.removed_boundaries == (2,)
        assert step.cer == 0

    def test_immutable(self):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(FrozenInstanceError):
            step.operation = "substitute"

    def test_unsupported_operation(self):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(ValueError):
            replace(step, operation="unknown")

    @pytest.mark.parametrize(
        "reference,hypothesis,operation",
        [
            (("a",), ("b",), "equal"),
            (("a",), ("a",), "substitute"),
            ((), (), "equal"),
            ((), (), "delete"),
            ((), (), "insert"),
            (("a",), ("b",), "delete"),
            (("a",), ("b",), "insert"),
            (("a",), ("a",), "merge"),
            (("a", "b"), ("ac",), "merge"),
            (("ab",), ("a", "c"), "split"),
            (("ab",), ("ab",), "split"),
            (
                ("a", "b"),
                ("a", "b"),
                "redistribute",
            ),
            (
                ("a", "b"),
                ("a", "c"),
                "redistribute",
            ),
            (
                ("a", "b"),
                ("ab",),
                "redistribute",
            ),
        ],
    )
    def test_invalid_operation_constraints(
        self,
        reference,
        hypothesis,
        operation,
    ):
        with pytest.raises(ValueError):
            make_step(
                reference,
                hypothesis,
                operation,
            )

    @pytest.mark.parametrize(
        "words,error_type",
        [
            (["a"], TypeError),
            ("a", TypeError),
            (None, TypeError),
            ((1,), TypeError),
            ((None,), TypeError),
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
    def test_invalid_word_tokens(
        self,
        words,
        error_type,
        side,
    ):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(error_type):
            replace(step, **{side: words})

    @pytest.mark.parametrize(
        "indices,error_type",
        [
            ([0], TypeError),
            (None, TypeError),
            ((), ValueError),
            ((0, 1), ValueError),
            ((True,), TypeError),
            ((1.5,), TypeError),
            (("0",), TypeError),
            ((-1,), ValueError),
        ],
    )
    @pytest.mark.parametrize(
        "side",
        ["reference_indices", "hypothesis_indices"],
    )
    def test_invalid_indices(
        self,
        indices,
        error_type,
        side,
    ):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(error_type):
            replace(step, **{side: indices})

    @pytest.mark.parametrize(
        "indices",
        [
            (0, 2),
            (1, 0),
            (0, 0),
        ],
    )
    def test_noncontiguous_group_indices(self, indices):
        step = make_step(
            ("a", "b"),
            ("ab",),
            "merge",
        )

        with pytest.raises(ValueError):
            replace(
                step,
                reference_indices=indices,
            )

    def test_invalid_character_analysis_type(self):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(TypeError):
            replace(step, character_analysis=None)

    def test_mismatched_character_reference(self):
        step = make_step(("a",), ("b",), "substitute")

        with pytest.raises(ValueError):
            replace(
                step,
                character_analysis=analyse_characters(
                    "c", "b"
                ),
            )

    def test_mismatched_character_hypothesis(self):
        step = make_step(("a",), ("b",), "substitute")

        with pytest.raises(ValueError):
            replace(
                step,
                character_analysis=analyse_characters(
                    "a", "c"
                ),
            )

    def test_mismatched_reference_character_count(self):
        step = make_step(("a",), ("b",), "substitute")

        invalid_analysis = replace(
            step.character_analysis,
            counts=ErrorCounts(insertions=1),
        )

        with pytest.raises(ValueError):
            replace(
                step,
                character_analysis=invalid_analysis,
            )

    def test_mismatched_hypothesis_character_count(self):
        step = make_step(("a",), ("b",), "substitute")

        invalid_analysis = replace(
            step.character_analysis,
            counts=ErrorCounts(deletions=1),
        )

        with pytest.raises(ValueError):
            replace(
                step,
                character_analysis=invalid_analysis,
            )

    def test_identical_characters_with_nonzero_errors(self):
        step = make_step(("a",), ("a",), "equal")

        invalid_analysis = replace(
            step.character_analysis,
            counts=ErrorCounts(substitutions=1),
        )

        with pytest.raises(ValueError):
            replace(
                step,
                character_analysis=invalid_analysis,
            )

    def test_missing_boundary_analysis(self):
        step = make_step(
            ("a", "b"),
            ("ab",),
            "merge",
        )

        with pytest.raises(TypeError):
            replace(step, boundary_analysis=None)

    def test_invalid_boundary_analysis_type(self):
        step = make_step(("a",), ("a",), "equal")

        with pytest.raises(TypeError):
            replace(step, boundary_analysis={})

    def test_boundaries_on_nonidentical_characters(self):
        step = make_step(("a",), ("b",), "substitute")

        with pytest.raises(ValueError):
            replace(
                step,
                boundary_analysis=BoundaryAnalysis((), ()),
            )

    def test_incorrect_reference_boundary_positions(self):
        step = make_step(
            ("ab", "cd"),
            ("abcd",),
            "merge",
        )

        with pytest.raises(ValueError):
            replace(
                step,
                boundary_analysis=BoundaryAnalysis(
                    (1,), ()
                ),
            )

    def test_incorrect_hypothesis_boundary_positions(self):
        step = make_step(
            ("abcd",),
            ("ab", "cd"),
            "split",
        )

        with pytest.raises(ValueError):
            replace(
                step,
                boundary_analysis=BoundaryAnalysis(
                    (), (1,)
                ),
            )


# ---------------------------------------------------------
# SegmentationAnalysis
# ---------------------------------------------------------


@pytest.fixture
def mixed_analysis():
    """Construct a synthetic alignment using all operations."""

    steps = (
        make_step(
            ("uhlaka",),
            ("uhlaka",),
            "equal",
            0, 0,
        ),
        make_step(
            ("lube", "sekhasini"),
            ("lubese", "khasini"),
            "redistribute",
            1, 1,
        ),
        make_step(
            ("kwazulu", "natal"),
            ("kwazulunatal",),
            "merge",
            3, 3,
        ),
        make_step(
            ("okunyekwakho",),
            ("okunye", "kwakho"),
            "split",
            5, 4,
        ),
        make_step(
            ("umlando",),
            ("mlando",),
            "substitute",
            6, 6,
        ),
        make_step(
            ("namhlanje",),
            (),
            "delete",
            7, 7,
        ),
        make_step(
            (),
            ("manje",),
            "insert",
            8, 7,
        ),
    )

    reference = tuple(
        word
        for step in steps
        for word in step.reference
    )

    hypothesis = tuple(
        word
        for step in steps
        for word in step.hypothesis
    )

    return SegmentationAnalysis(
        reference=reference,
        hypothesis=hypothesis,
        alignment=steps,
        max_group_size=4,
    )


class TestSegmentationAnalysis:

    def test_mixed_operation_counts(self, mixed_analysis):
        result = mixed_analysis

        assert result.equal_count == 1
        assert result.substitution_count == 1
        assert result.deletion_count == 1
        assert result.insertion_count == 1
        assert result.merger_count == 1
        assert result.split_count == 1
        assert result.redistribution_count == 1

    def test_mixed_segmentation_counts(self, mixed_analysis):
        result = mixed_analysis

        assert result.segmentation_event_count == 3
        assert result.ordinary_word_edit_count == 3
        assert result.removed_boundary_count == 2
        assert result.introduced_boundary_count == 2
        assert result.total_boundary_errors == 4
        assert result.reference_words_affected == 5
        assert result.hypothesis_words_affected == 5
        assert result.has_segmentation_errors

    def test_sequence_reconstruction(self, mixed_analysis):
        result = mixed_analysis

        assert tuple(
            word
            for step in result.alignment
            for word in step.reference
        ) == result.reference

        assert tuple(
            word
            for step in result.alignment
            for word in step.hypothesis
        ) == result.hypothesis

    def test_index_conservation(self, mixed_analysis):
        result = mixed_analysis

        assert tuple(
            index
            for step in result.alignment
            for index in step.reference_indices
        ) == tuple(range(len(result.reference)))

        assert tuple(
            index
            for step in result.alignment
            for index in step.hypothesis_indices
        ) == tuple(range(len(result.hypothesis)))

    def test_empty_analysis(self):
        result = SegmentationAnalysis(
            reference=(),
            hypothesis=(),
            alignment=(),
            max_group_size=4,
        )

        assert result.equal_count == 0
        assert result.substitution_count == 0
        assert result.deletion_count == 0
        assert result.insertion_count == 0
        assert result.merger_count == 0
        assert result.split_count == 0
        assert result.redistribution_count == 0
        assert result.segmentation_event_count == 0
        assert result.ordinary_word_edit_count == 0
        assert result.removed_boundary_count == 0
        assert result.introduced_boundary_count == 0
        assert result.total_boundary_errors == 0
        assert result.reference_words_affected == 0
        assert result.hypothesis_words_affected == 0
        assert not result.has_segmentation_errors

    def test_group_size_one(self):
        result = SegmentationAnalysis(
            reference=("a",),
            hypothesis=("a",),
            alignment=(
                make_step(("a",), ("a",), "equal"),
            ),
            max_group_size=1,
        )

        assert result.equal_count == 1
        assert not result.has_segmentation_errors

    def test_reference_only(self):
        result = SegmentationAnalysis(
            reference=("a", "b"),
            hypothesis=(),
            alignment=(
                make_step(("a",), (), "delete", 0, 0),
                make_step(("b",), (), "delete", 1, 0),
            ),
            max_group_size=4,
        )

        assert result.deletion_count == 2
        assert result.ordinary_word_edit_count == 2
        assert not result.has_segmentation_errors

    def test_hypothesis_only(self):
        result = SegmentationAnalysis(
            reference=(),
            hypothesis=("a", "b"),
            alignment=(
                make_step((), ("a",), "insert", 0, 0),
                make_step((), ("b",), "insert", 0, 1),
            ),
            max_group_size=4,
        )

        assert result.insertion_count == 2
        assert result.ordinary_word_edit_count == 2
        assert not result.has_segmentation_errors

    def test_immutable(self, mixed_analysis):
        with pytest.raises(FrozenInstanceError):
            mixed_analysis.max_group_size = 8

    @pytest.mark.parametrize(
        "value",
        [True, False, None, 1.5, "4"],
    )
    def test_invalid_group_size_type(self, value):
        with pytest.raises(TypeError):
            SegmentationAnalysis(
                reference=(),
                hypothesis=(),
                alignment=(),
                max_group_size=value,
            )

    @pytest.mark.parametrize("value", [0, -1, -4])
    def test_invalid_group_size_value(self, value):
        with pytest.raises(ValueError):
            SegmentationAnalysis(
                reference=(),
                hypothesis=(),
                alignment=(),
                max_group_size=value,
            )

    def test_reference_group_exceeds_limit(self):
        step = make_step(
            ("a", "b", "c"),
            ("abc",),
            "merge",
        )

        with pytest.raises(ValueError):
            SegmentationAnalysis(
                reference=step.reference,
                hypothesis=step.hypothesis,
                alignment=(step,),
                max_group_size=2,
            )

    def test_hypothesis_group_exceeds_limit(self):
        step = make_step(
            ("abc",),
            ("a", "b", "c"),
            "split",
        )

        with pytest.raises(ValueError):
            SegmentationAnalysis(
                reference=step.reference,
                hypothesis=step.hypothesis,
                alignment=(step,),
                max_group_size=2,
            )

    def test_mutable_alignment_rejected(self, mixed_analysis):
        with pytest.raises(TypeError):
            replace(
                mixed_analysis,
                alignment=list(mixed_analysis.alignment),
            )

    def test_invalid_alignment_element(self, mixed_analysis):
        with pytest.raises(TypeError):
            replace(
                mixed_analysis,
                alignment=(None,),
            )

    def test_incomplete_reference_reconstruction(
        self,
        mixed_analysis,
    ):
        with pytest.raises(ValueError):
            replace(
                mixed_analysis,
                reference=mixed_analysis.reference + ("extra",),
            )

    def test_incomplete_hypothesis_reconstruction(
        self,
        mixed_analysis,
    ):
        with pytest.raises(ValueError):
            replace(
                mixed_analysis,
                hypothesis=mixed_analysis.hypothesis + ("extra",),
            )

    @pytest.mark.parametrize(
        "indices",
        [(0,), (2,)],
    )
    def test_inconsistent_reference_indices(self, indices):
        first = make_step(
            ("a",), ("a",), "equal", 0, 0
        )

        second = make_step(
            ("b",), ("b",), "equal", 1, 1
        )

        second = replace(
            second,
            reference_indices=indices,
        )

        with pytest.raises(ValueError):
            SegmentationAnalysis(
                reference=("a", "b"),
                hypothesis=("a", "b"),
                alignment=(first, second),
                max_group_size=4,
            )

    @pytest.mark.parametrize(
        "indices",
        [(0,), (2,)],
    )
    def test_inconsistent_hypothesis_indices(self, indices):
        first = make_step(
            ("a",), ("a",), "equal", 0, 0
        )

        second = make_step(
            ("b",), ("b",), "equal", 1, 1
        )

        second = replace(
            second,
            hypothesis_indices=indices,
        )

        with pytest.raises(ValueError):
            SegmentationAnalysis(
                reference=("a", "b"),
                hypothesis=("a", "b"),
                alignment=(first, second),
                max_group_size=4,
            )

    def test_json_serialisation(self, mixed_analysis):
        payload = asdict(mixed_analysis)

        payload["segmentation_event_count"] = (
            mixed_analysis.segmentation_event_count
        )

        payload["total_boundary_errors"] = (
            mixed_analysis.total_boundary_errors
        )

        restored = json.loads(
            json.dumps(payload, ensure_ascii=False)
        )

        assert restored["segmentation_event_count"] == 3
        assert restored["total_boundary_errors"] == 4
        assert len(restored["alignment"]) == 7
        assert restored["max_group_size"] == 4

        assert restored["alignment"][1]["operation"] == (
            "redistribute"
        )


# ---------------------------------------------------------
# Property-based boundary tests
# ---------------------------------------------------------


BOUNDARY_STRATEGY = st.sets(
    st.integers(min_value=1, max_value=200),
    max_size=30,
).map(lambda values: tuple(sorted(values)))


@given(
    reference=BOUNDARY_STRATEGY,
    hypothesis=BOUNDARY_STRATEGY,
)
@settings(max_examples=300)
def test_property_boundary_conservation(
    reference,
    hypothesis,
):
    result = BoundaryAnalysis(reference, hypothesis)

    assert result.reference_boundary_count == (
        result.preserved_boundary_count
        + result.removed_boundary_count
    )

    assert result.hypothesis_boundary_count == (
        result.preserved_boundary_count
        + result.introduced_boundary_count
    )


@given(
    reference=BOUNDARY_STRATEGY,
    hypothesis=BOUNDARY_STRATEGY,
)
@settings(max_examples=300)
def test_property_boundary_partition(
    reference,
    hypothesis,
):
    result = BoundaryAnalysis(reference, hypothesis)

    preserved = set(result.preserved_boundaries)
    removed = set(result.removed_boundaries)
    introduced = set(result.introduced_boundaries)

    assert preserved.isdisjoint(removed)
    assert preserved.isdisjoint(introduced)
    assert removed.isdisjoint(introduced)

    assert preserved | removed == set(reference)
    assert preserved | introduced == set(hypothesis)


@given(
    reference=BOUNDARY_STRATEGY,
    hypothesis=BOUNDARY_STRATEGY,
)
@settings(max_examples=300)
def test_property_boundary_symmetry(
    reference,
    hypothesis,
):
    forward = BoundaryAnalysis(reference, hypothesis)
    reverse = BoundaryAnalysis(hypothesis, reference)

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


@given(boundaries=BOUNDARY_STRATEGY)
@settings(max_examples=300)
def test_property_boundary_identity(boundaries):
    result = BoundaryAnalysis(boundaries, boundaries)

    assert result.preserved_boundaries == boundaries
    assert result.removed_boundaries == ()
    assert result.introduced_boundaries == ()
    assert result.total_boundary_errors == 0
    assert not result.has_boundary_errors


@given(
    reference=BOUNDARY_STRATEGY,
    hypothesis=BOUNDARY_STRATEGY,
)
@settings(max_examples=300)
def test_property_symmetric_difference(
    reference,
    hypothesis,
):
    result = BoundaryAnalysis(reference, hypothesis)

    expected = set(reference) ^ set(hypothesis)

    assert result.total_boundary_errors == len(expected)

    assert result.has_boundary_errors == bool(expected)


# ---------------------------------------------------------
# Property-based segmentation group tests
# ---------------------------------------------------------


WORD_STRATEGY = st.text(
    alphabet=st.sampled_from(
        list("abcdefghijklmnopqrstuvwxyz")
        + ["\u01c0", "\u01c1", "\u01c3", "\u0301"]
    ),
    min_size=1,
    max_size=12,
)


@given(
    words=st.lists(
        WORD_STRATEGY,
        min_size=2,
        max_size=8,
    ).map(tuple)
)
@settings(max_examples=300)
def test_property_exact_mergers(words):
    concatenated = "".join(words)

    step = make_step(
        words,
        (concatenated,),
        "merge",
    )

    assert step.reference_text == step.hypothesis_text
    assert step.cer == 0

    assert step.boundary_analysis.removed_boundary_count == (
        len(words) - 1
    )

    assert step.boundary_analysis.introduced_boundary_count == 0

    assert step.character_analysis.counts.hits == (
        len(concatenated)
    )

    assert step.is_segmentation_error


@given(
    words=st.lists(
        WORD_STRATEGY,
        min_size=2,
        max_size=8,
    ).map(tuple)
)
@settings(max_examples=300)
def test_property_exact_splits(words):
    concatenated = "".join(words)

    step = make_step(
        (concatenated,),
        words,
        "split",
    )

    assert step.reference_text == step.hypothesis_text
    assert step.cer == 0

    assert step.boundary_analysis.introduced_boundary_count == (
        len(words) - 1
    )

    assert step.boundary_analysis.removed_boundary_count == 0

    assert step.character_analysis.counts.hits == (
        len(concatenated)
    )

    assert step.is_segmentation_error


@st.composite
def redistribution_groups(draw):
    """Generate distinct multiword partitions of one sequence."""

    characters = draw(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz",
            min_size=3,
            max_size=40,
        )
    )

    available = list(range(1, len(characters)))

    reference_boundaries = draw(
        st.sets(
            st.sampled_from(available),
            min_size=1,
            max_size=min(7, len(available)),
        )
    )

    changed_position = draw(
        st.sampled_from(available)
    )

    hypothesis_boundaries = (
        reference_boundaries ^ {changed_position}
    )

    if not hypothesis_boundaries:
        alternative = draw(
            st.sampled_from(
                [
                    position
                    for position in available
                    if position != changed_position
                ]
            )
        )

        hypothesis_boundaries = {alternative}

    def partition(boundaries):
        positions = (
            [0]
            + sorted(boundaries)
            + [len(characters)]
        )

        return tuple(
            characters[start:end]
            for start, end in zip(
                positions,
                positions[1:],
            )
        )

    return (
        partition(reference_boundaries),
        partition(hypothesis_boundaries),
        reference_boundaries,
        hypothesis_boundaries,
    )


@given(groups=redistribution_groups())
@settings(max_examples=300)
def test_property_exact_redistribution(groups):
    reference, hypothesis, ref_boundaries, hyp_boundaries = groups

    step = make_step(
        reference,
        hypothesis,
        "redistribute",
    )

    assert step.reference_text == step.hypothesis_text
    assert step.cer == 0
    assert step.is_segmentation_error

    assert set(
        step.boundary_analysis.reference_boundaries
    ) == ref_boundaries

    assert set(
        step.boundary_analysis.hypothesis_boundaries
    ) == hyp_boundaries

    assert step.boundary_analysis.total_boundary_errors == len(
        ref_boundaries ^ hyp_boundaries
    )

    assert step.boundary_analysis.has_boundary_errors
