"""Tests for structured linguistic analysis data models."""

import json

from dataclasses import asdict, FrozenInstanceError

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.analysis_types import (
    ErrorCounts,
    SequenceAnalysis,
    WordAnalysis,
    TranscriptAnalysis,
)

from asr_error_toolkit.sequence_alignment import (
    align_sequences,
)


@pytest.mark.parametrize(
    "counts, errors, reference, hypothesis, rate",
    [
        (
            ErrorCounts(),
            0, 0, 0, None,
        ),
        (
            ErrorCounts(hits=7),
            0, 7, 7, 0.0,
        ),
        (
            ErrorCounts(deletions=1, hits=6),
            1, 7, 6, 1 / 7,
        ),
        (
            ErrorCounts(substitutions=1, hits=6),
            1, 7, 7, 1 / 7,
        ),
        (
            ErrorCounts(insertions=1, hits=7),
            1, 7, 8, 1 / 7,
        ),
        (
            ErrorCounts(deletions=7),
            7, 7, 0, 1.0,
        ),
        (
            ErrorCounts(insertions=7),
            7, 0, 7, None,
        ),
        (
            ErrorCounts(insertions=3, hits=1),
            3, 1, 4, 3.0,
        ),
        (
            ErrorCounts(
                substitutions=2,
                deletions=3,
                insertions=4,
                hits=5,
            ),
            9, 10, 11, 0.9,
        ),
    ],
)
def test_error_count_properties(
    counts,
    errors,
    reference,
    hypothesis,
    rate,
):
    assert counts.total_errors == errors
    assert counts.reference_units == reference
    assert counts.hypothesis_units == hypothesis

    if rate is None:
        assert counts.error_rate is None
    else:
        assert counts.error_rate == pytest.approx(rate)


@pytest.mark.parametrize(
    "field",
    [
        "substitutions",
        "deletions",
        "insertions",
        "hits",
    ],
)
def test_negative_counts_rejected(field):
    with pytest.raises(ValueError):
        ErrorCounts(**{field: -1})


@pytest.mark.parametrize(
    "field",
    [
        "substitutions",
        "deletions",
        "insertions",
        "hits",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        1.5,
        "1",
        None,
    ],
)
def test_non_integer_counts_rejected(field, value):
    with pytest.raises(TypeError):
        ErrorCounts(**{field: value})


def test_error_counts_immutable():
    counts = ErrorCounts(hits=3)

    with pytest.raises(FrozenInstanceError):
        counts.hits = 4


@pytest.fixture
def character_analysis():
    return SequenceAnalysis(
        reference=tuple("umlando"),
        hypothesis=tuple("mlando"),
        alignment=tuple(
            align_sequences("umlando", "mlando")
        ),
        counts=ErrorCounts(
            deletions=1,
            hits=6,
        ),
    )


@pytest.fixture
def word_analysis():
    return SequenceAnalysis(
        reference=("umlando",),
        hypothesis=("mlando",),
        alignment=tuple(
            align_sequences(
                ["umlando"],
                ["mlando"],
            )
        ),
        counts=ErrorCounts(
            substitutions=1,
        ),
    )


@pytest.fixture
def word_detail(
    word_analysis,
    character_analysis,
):
    return WordAnalysis(
        word_alignment=word_analysis.alignment[0],
        character_analysis=character_analysis,
    )


@pytest.fixture
def transcript_analysis(
    word_analysis,
    character_analysis,
    word_detail,
):
    return TranscriptAnalysis(
        reference_raw="Umlando.",
        hypothesis_raw="Mlando.",
        reference="umlando",
        hypothesis="mlando",
        profile="honours_v1",
        standard_word_counts=word_analysis.counts,
        standard_character_counts=(
            character_analysis.counts
        ),
        standard_character_no_spaces_counts=(
            character_analysis.counts
        ),
        word_analysis=word_analysis,
        character_analysis=character_analysis,
        character_no_spaces_analysis=(
            character_analysis
        ),
        word_details=(word_detail,),
    )


def test_sequence_analysis_error_rate(
    character_analysis,
):
    assert character_analysis.error_rate == pytest.approx(
        1 / 7
    )


def test_sequence_analysis_immutable(
    character_analysis,
):
    with pytest.raises(FrozenInstanceError):
        character_analysis.reference = ()


def test_generic_integer_tokens():
    result = SequenceAnalysis(
        reference=(1, 2, 3),
        hypothesis=(1, 3),
        alignment=tuple(
            align_sequences(
                [1, 2, 3],
                [1, 3],
            )
        ),
        counts=ErrorCounts(
            deletions=1,
            hits=2,
        ),
    )

    assert result.reference == (1, 2, 3)
    assert result.hypothesis == (1, 3)

    assert result.error_rate == pytest.approx(
        1 / 3
    )

    assert result.alignment[1].reference == 2
    assert result.alignment[1].operation == "delete"


def test_word_analysis_properties(word_detail):
    assert word_detail.reference == "umlando"
    assert word_detail.hypothesis == "mlando"

    assert word_detail.cer == pytest.approx(
        1 / 7
    )

    assert (
        word_detail.word_alignment.operation
        == "substitute"
    )


def test_word_analysis_immutable(word_detail):
    with pytest.raises(FrozenInstanceError):
        word_detail.character_analysis = None


def test_transcript_analysis_metrics(
    transcript_analysis,
):
    assert transcript_analysis.wer == 1.0

    assert transcript_analysis.cer == pytest.approx(
        1 / 7
    )

    assert (
        transcript_analysis.cer_no_spaces
        == pytest.approx(1 / 7)
    )


def test_transcript_analysis_preserves_raw_text(
    transcript_analysis,
):
    assert transcript_analysis.reference_raw == "Umlando."
    assert transcript_analysis.hypothesis_raw == "Mlando."

    assert transcript_analysis.reference == "umlando"
    assert transcript_analysis.hypothesis == "mlando"

    assert transcript_analysis.profile == "honours_v1"


def test_transcript_analysis_immutable(
    transcript_analysis,
):
    with pytest.raises(FrozenInstanceError):
        transcript_analysis.reference = "different"


def test_nested_json_serialisation(
    transcript_analysis,
):
    exported = asdict(transcript_analysis)

    serialised = json.dumps(
        exported,
        ensure_ascii=False,
        allow_nan=False,
    )

    restored = json.loads(serialised)

    assert restored["reference"] == "umlando"
    assert restored["hypothesis"] == "mlando"

    assert (
        restored["standard_word_counts"]["substitutions"]
        == 1
    )

    detail = restored["word_details"][0]

    assert (
        detail["word_alignment"]["operation"]
        == "substitute"
    )

    character_step = (
        detail["character_analysis"]["alignment"][0]
    )

    assert character_step["reference"] == "u"
    assert character_step["hypothesis"] is None
    assert character_step["operation"] == "delete"


def test_computed_properties_not_stored(
    transcript_analysis,
):
    exported = asdict(transcript_analysis)

    assert "wer" not in exported
    assert "cer" not in exported
    assert "cer_no_spaces" not in exported

    assert (
        "error_rate"
        not in exported["standard_word_counts"]
    )


COUNT = st.integers(
    min_value=0,
    max_value=100000,
)


@settings(max_examples=300)
@given(
    substitutions=COUNT,
    deletions=COUNT,
    insertions=COUNT,
    hits=COUNT,
)
def test_error_count_arithmetic_property(
    substitutions,
    deletions,
    insertions,
    hits,
):
    counts = ErrorCounts(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
    )

    assert counts.total_errors == (
        substitutions
        + deletions
        + insertions
    )

    assert counts.reference_units == (
        hits
        + substitutions
        + deletions
    )

    assert counts.hypothesis_units == (
        hits
        + substitutions
        + insertions
    )

    assert (
        counts.hypothesis_units
        - counts.reference_units
        == insertions - deletions
    )


@settings(max_examples=300)
@given(
    substitutions=COUNT,
    deletions=COUNT,
    insertions=COUNT,
    hits=COUNT,
)
def test_error_rate_property(
    substitutions,
    deletions,
    insertions,
    hits,
):
    counts = ErrorCounts(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
    )

    denominator = (
        hits
        + substitutions
        + deletions
    )

    if denominator == 0:
        assert counts.error_rate is None
    else:
        expected = (
            substitutions
            + deletions
            + insertions
        ) / denominator

        assert counts.error_rate == pytest.approx(
            expected
        )

        assert counts.error_rate >= 0


@settings(max_examples=200)
@given(insertions=COUNT)
def test_empty_reference_rate_property(insertions):
    counts = ErrorCounts(
        insertions=insertions,
    )

    assert counts.reference_units == 0
    assert counts.hypothesis_units == insertions
    assert counts.total_errors == insertions
    assert counts.error_rate is None
