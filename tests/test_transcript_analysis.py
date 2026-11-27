"""Integration tests for the public transcript analysis API."""

import json

from dataclasses import asdict

import jiwer
import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from rapidfuzz.distance import Levenshtein

from asr_error_toolkit.analysis import (
    analyse_transcripts,
)

from asr_error_toolkit.analysis_types import (
    ErrorCounts,
    TranscriptAnalysis,
)

from asr_error_toolkit.metrics import (
    calculate_wer,
    calculate_cer,
)

from asr_error_toolkit.normalisation import (
    normalise_text,
)


PROFILES = (
    "default",
    "honours_v1",
    "pre_normalised",
)


def assert_rate(actual, expected):
    """Compare defined and undefined error rates."""

    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def assert_jiwer_counts(actual, expected):
    """Compare stored counts against JiWER output."""

    assert actual.substitutions == expected.substitutions
    assert actual.deletions == expected.deletions
    assert actual.insertions == expected.insertions
    assert actual.hits == expected.hits


# Complete public API


def test_complete_hierarchical_analysis():
    result = analyse_transcripts(
        "Umlando omningi wezindawo.",
        "Mlando omningi wezindawu.",
        profile="honours_v1",
    )

    assert isinstance(result, TranscriptAnalysis)

    assert result.reference_raw == (
        "Umlando omningi wezindawo."
    )

    assert result.hypothesis_raw == (
        "Mlando omningi wezindawu."
    )

    assert result.reference == (
        "umlando omningi wezindawo"
    )

    assert result.hypothesis == (
        "mlando omningi wezindawu"
    )

    assert result.profile == "honours_v1"

    assert result.standard_word_counts == ErrorCounts(
        substitutions=2,
        hits=1,
    )

    assert result.standard_character_counts == ErrorCounts(
        substitutions=1,
        deletions=1,
        hits=23,
    )

    assert (
        result.standard_character_no_spaces_counts
        == ErrorCounts(
            substitutions=1,
            deletions=1,
            hits=21,
        )
    )

    assert result.wer == pytest.approx(2 / 3)
    assert result.cer == pytest.approx(2 / 25)
    assert result.cer_no_spaces == pytest.approx(2 / 23)

    assert len(result.word_details) == 3

    first, second, third = result.word_details

    assert first.reference == "umlando"
    assert first.hypothesis == "mlando"
    assert first.cer == pytest.approx(1 / 7)

    assert second.reference == "omningi"
    assert second.hypothesis == "omningi"
    assert second.cer == 0.0

    assert third.reference == "wezindawo"
    assert third.hypothesis == "wezindawu"
    assert third.cer == pytest.approx(1 / 9)


@pytest.mark.parametrize(
    "reference, hypothesis, wer, cer, cer_no_spaces",
    [
        (
            "umlando",
            "mlando",
            1.0,
            1 / 7,
            1 / 7,
        ),
        (
            "umlando",
            "umlando",
            0.0,
            0.0,
            0.0,
        ),
        (
            "umlando",
            "",
            1.0,
            1.0,
            1.0,
        ),
        (
            "",
            "umlando",
            None,
            None,
            None,
        ),
        (
            "",
            "",
            None,
            None,
            None,
        ),
        (
            "kwazulu natal",
            "kwazulunatal",
            1.0,
            1 / 13,
            0.0,
        ),
        (
            "a",
            "abcd",
            1.0,
            3.0,
            3.0,
        ),
        (
            "molo",
            "molo unjani namhlanje",
            2.0,
            17 / 4,
            15 / 4,
        ),
    ],
)
def test_public_api_metrics(
    reference,
    hypothesis,
    wer,
    cer,
    cer_no_spaces,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile="honours_v1",
    )

    assert_rate(result.wer, wer)
    assert_rate(result.cer, cer)
    assert_rate(
        result.cer_no_spaces,
        cer_no_spaces,
    )


# Normalisation and backward compatibility


@pytest.mark.parametrize("profile", PROFILES)
def test_existing_metric_api_parity(profile):
    reference = "Molo [noise] unjani?"
    hypothesis = "molo unjani"

    result = analyse_transcripts(
        reference,
        hypothesis,
        profile=profile,
    )

    assert result.wer == pytest.approx(
        calculate_wer(
            reference,
            hypothesis,
            profile=profile,
        )
    )

    assert result.cer == pytest.approx(
        calculate_cer(
            reference,
            hypothesis,
            profile=profile,
        )
    )


@pytest.mark.parametrize(
    "profile, expected_reference",
    [
        (
            "default",
            "molo noise unjani",
        ),
        (
            "honours_v1",
            "molo unjani",
        ),
        (
            "pre_normalised",
            "Molo [noise] unjani?",
        ),
    ],
)
def test_profile_application(
    profile,
    expected_reference,
):
    result = analyse_transcripts(
        "Molo [noise] unjani?",
        "molo unjani",
        profile=profile,
    )

    assert result.reference == expected_reference
    assert result.profile == profile

    assert result.reference_raw == (
        "Molo [noise] unjani?"
    )


def test_default_profile_is_backward_compatible():
    reference = "MOLO, UNJANI?"
    hypothesis = "molo unjani"

    implicit = analyse_transcripts(
        reference,
        hypothesis,
    )

    explicit = analyse_transcripts(
        reference,
        hypothesis,
        profile="default",
    )

    assert implicit == explicit


@pytest.mark.parametrize(
    "reference, hypothesis, profile",
    [
        (
            None,
            "molo",
            "default",
        ),
        (
            "molo",
            None,
            "default",
        ),
        (
            123,
            "molo",
            "default",
        ),
        (
            "molo",
            ["molo"],
            "default",
        ),
    ],
)
def test_invalid_transcript_types(
    reference,
    hypothesis,
    profile,
):
    with pytest.raises(TypeError):
        analyse_transcripts(
            reference,
            hypothesis,
            profile=profile,
        )


@pytest.mark.parametrize(
    "profile",
    [
        "invalid",
        "",
        None,
        "DEFAULT",
    ],
)
def test_invalid_normalisation_profile(profile):
    with pytest.raises(ValueError):
        analyse_transcripts(
            "molo",
            "molo",
            profile=profile,
        )


def test_empty_reference_after_normalisation():
    result = analyse_transcripts(
        "[noise]",
        "molo",
        profile="honours_v1",
    )

    assert result.reference == ""
    assert result.reference_raw == "[noise]"

    assert result.wer is None
    assert result.cer is None
    assert result.cer_no_spaces is None

    assert result.standard_word_counts == ErrorCounts(
        insertions=1,
    )

    assert result.standard_character_counts == ErrorCounts(
        insertions=4,
    )


def test_empty_hypothesis_after_normalisation():
    result = analyse_transcripts(
        "molo",
        "[silence]",
        profile="honours_v1",
    )

    assert result.hypothesis == ""
    assert result.hypothesis_raw == "[silence]"

    assert result.wer == 1.0
    assert result.cer == 1.0
    assert result.cer_no_spaces == 1.0


def test_both_empty_after_normalisation():
    result = analyse_transcripts(
        "[noise]",
        "[silence]",
        profile="honours_v1",
    )

    assert result.reference == ""
    assert result.hypothesis == ""

    assert result.wer is None
    assert result.cer is None
    assert result.cer_no_spaces is None

    assert result.standard_word_counts == ErrorCounts()
    assert result.word_details == ()


# Hierarchical consistency


def test_word_alignment_preserved_in_details():
    result = analyse_transcripts(
        "molo umlando omningi",
        "molo mlando",
    )

    assert tuple(
        detail.word_alignment
        for detail in result.word_details
    ) == result.word_analysis.alignment


def test_standard_metrics_use_standard_counts():
    result = analyse_transcripts(
        "umlando omningi",
        "mlando",
    )

    assert result.wer == (
        result.standard_word_counts.error_rate
    )

    assert result.cer == (
        result.standard_character_counts.error_rate
    )

    assert result.cer_no_spaces == (
        result.standard_character_no_spaces_counts.error_rate
    )


def test_nested_cer_is_not_utterance_cer():
    result = analyse_transcripts(
        "kwazulu natal",
        "kwazulunatal",
    )

    nested_errors = sum(
        detail.character_analysis.counts.total_errors
        for detail in result.word_details
    )

    assert result.cer_no_spaces == 0.0
    assert nested_errors > 0


def test_inserted_word_retains_undefined_nested_cer():
    result = analyse_transcripts(
        "molo namhlanje",
        "molo unjani namhlanje",
    )

    detail = next(
        detail
        for detail in result.word_details
        if detail.word_alignment.operation == "insert"
    )

    assert detail.reference is None
    assert detail.hypothesis == "unjani"
    assert detail.cer is None

    assert (
        detail.character_analysis.counts.insertions
        == 6
    )


# Whitespace policy


def test_pre_normalised_preserves_raw_whitespace():
    reference = "  molo\tunjani\n"
    hypothesis = "molo unjani"

    result = analyse_transcripts(
        reference,
        hypothesis,
        profile="pre_normalised",
    )

    assert result.reference == reference
    assert result.hypothesis == hypothesis

    assert result.word_analysis.reference == (
        "molo",
        "unjani",
    )

    assert result.word_analysis.error_rate == 0.0

    assert result.character_analysis.reference == tuple(
        reference
    )

    assert (
        result.character_no_spaces_analysis.reference
        == tuple(reference.replace(" ", ""))
    )

    assert_jiwer_counts(
        result.standard_word_counts,
        jiwer.process_words(reference, hypothesis),
    )

    assert_jiwer_counts(
        result.standard_character_counts,
        jiwer.process_characters(reference, hypothesis),
    )


def test_honours_profile_normalises_whitespace():
    result = analyse_transcripts(
        "  MOLO\tUNJANI\n",
        "molo unjani",
        profile="honours_v1",
    )

    assert result.reference == "molo unjani"

    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.cer_no_spaces == 0.0


# Serialisation


def test_complete_result_json_serialisation():
    result = analyse_transcripts(
        "umlando",
        "mlando",
    )

    restored = json.loads(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    assert restored["reference"] == "umlando"
    assert restored["hypothesis"] == "mlando"

    assert (
        restored["standard_word_counts"]["substitutions"]
        == 1
    )

    assert (
        restored["word_details"][0]["word_alignment"]["operation"]
        == "substitute"
    )

    assert (
        restored["word_details"][0]["character_analysis"]
        ["alignment"][0]["operation"]
        == "delete"
    )


def test_unicode_json_serialisation():
    result = analyse_transcripts(
        "\u01c0\u01c1\u01c3",
        "\u01c0\u01c1",
        profile="pre_normalised",
    )

    restored = json.loads(
        json.dumps(
            asdict(result),
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    assert restored["reference"] == "\u01c0\u01c1\u01c3"
    assert restored["hypothesis"] == "\u01c0\u01c1"


# Property-based integration tests


WORD = st.sampled_from([
    "molo",
    "unjani",
    "umlando",
    "mlando",
    "omningi",
    "wezindawo",
    "ngiyabathanda",
    "kwazulu",
    "natal",
    "c",
    "q",
    "x",
    "\u01c0",
    "\u01c1",
    "\u01c3",
])


TRANSCRIPT = st.lists(
    WORD,
    min_size=0,
    max_size=12,
).map(" ".join)


RAW_TEXT = st.text(
    alphabet=(
        "abcMOLOunjani "
        "\t\n.,!?[]-"
        "\u01c0\u01c1\u01c3"
        "\u0301"
    ),
    min_size=0,
    max_size=60,
)


PROFILE = st.sampled_from(PROFILES)


@settings(max_examples=300)
@given(
    reference=RAW_TEXT,
    hypothesis=RAW_TEXT,
    profile=PROFILE,
)
def test_normalisation_property(
    reference,
    hypothesis,
    profile,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile=profile,
    )

    assert result.reference_raw == reference
    assert result.hypothesis_raw == hypothesis

    assert result.reference == normalise_text(
        reference,
        profile=profile,
    )

    assert result.hypothesis == normalise_text(
        hypothesis,
        profile=profile,
    )


@settings(max_examples=300)
@given(
    reference=RAW_TEXT,
    hypothesis=RAW_TEXT,
    profile=PROFILE,
)
def test_exact_jiwer_counts_property(
    reference,
    hypothesis,
    profile,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile=profile,
    )

    ref = result.reference
    hyp = result.hypothesis

    assert_jiwer_counts(
        result.standard_word_counts,
        jiwer.process_words(ref, hyp),
    )

    assert_jiwer_counts(
        result.standard_character_counts,
        jiwer.process_characters(ref, hyp),
    )

    assert_jiwer_counts(
        result.standard_character_no_spaces_counts,
        jiwer.process_characters(
            ref.replace(" ", ""),
            hyp.replace(" ", ""),
        ),
    )


@settings(max_examples=300)
@given(
    reference=TRANSCRIPT,
    hypothesis=TRANSCRIPT,
)
def test_independent_standard_distance_property(
    reference,
    hypothesis,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile="pre_normalised",
    )

    assert result.standard_word_counts.total_errors == (
        Levenshtein.distance(
            reference.split(),
            hypothesis.split(),
        )
    )

    assert result.standard_character_counts.total_errors == (
        Levenshtein.distance(
            reference,
            hypothesis,
        )
    )

    assert (
        result.standard_character_no_spaces_counts.total_errors
        == Levenshtein.distance(
            reference.replace(" ", ""),
            hypothesis.replace(" ", ""),
        )
    )


@settings(max_examples=300)
@given(
    reference=TRANSCRIPT,
    hypothesis=TRANSCRIPT,
)
def test_standard_and_linguistic_distance_parity_property(
    reference,
    hypothesis,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile="pre_normalised",
    )

    pairs = [
        (
            result.standard_word_counts,
            result.word_analysis.counts,
        ),
        (
            result.standard_character_counts,
            result.character_analysis.counts,
        ),
        (
            result.standard_character_no_spaces_counts,
            result.character_no_spaces_analysis.counts,
        ),
    ]

    for standard, linguistic in pairs:
        assert standard.total_errors == (
            linguistic.total_errors
        )

        assert standard.reference_units == (
            linguistic.reference_units
        )

        assert standard.hypothesis_units == (
            linguistic.hypothesis_units
        )

        assert_rate(
            standard.error_rate,
            linguistic.error_rate,
        )


@settings(max_examples=300)
@given(
    reference=TRANSCRIPT,
    hypothesis=TRANSCRIPT,
)
def test_nested_character_conservation_property(
    reference,
    hypothesis,
):
    result = analyse_transcripts(
        reference,
        hypothesis,
        profile="pre_normalised",
    )

    reference_units = sum(
        detail.character_analysis.counts.reference_units
        for detail in result.word_details
    )

    hypothesis_units = sum(
        detail.character_analysis.counts.hypothesis_units
        for detail in result.word_details
    )

    assert reference_units == len(
        reference.replace(" ", "")
    )

    assert hypothesis_units == len(
        hypothesis.replace(" ", "")
    )

    assert tuple(
        detail.word_alignment
        for detail in result.word_details
    ) == result.word_analysis.alignment


@settings(max_examples=200)
@given(
    reference=RAW_TEXT,
    hypothesis=RAW_TEXT,
    profile=PROFILE,
)
def test_deterministic_transcript_analysis_property(
    reference,
    hypothesis,
    profile,
):
    first = analyse_transcripts(
        reference,
        hypothesis,
        profile=profile,
    )

    second = analyse_transcripts(
        reference,
        hypothesis,
        profile=profile,
    )

    assert first == second


@settings(max_examples=200)
@given(
    transcript=TRANSCRIPT,
)
def test_identity_property(transcript):
    result = analyse_transcripts(
        transcript,
        transcript,
        profile="pre_normalised",
    )

    assert result.standard_word_counts.total_errors == 0

    assert (
        result.standard_character_counts.total_errors
        == 0
    )

    assert (
        result.standard_character_no_spaces_counts.total_errors
        == 0
    )

    expected_rate = 0.0 if transcript else None

    assert_rate(result.wer, expected_rate)
    assert_rate(result.cer, expected_rate)
    assert_rate(
        result.cer_no_spaces,
        expected_rate,
    )

    assert all(
        detail.word_alignment.operation == "equal"
        for detail in result.word_details
    )


@settings(max_examples=200)
@given(
    hypothesis=TRANSCRIPT,
)
def test_empty_reference_property(hypothesis):
    result = analyse_transcripts(
        "",
        hypothesis,
        profile="pre_normalised",
    )

    assert result.wer is None
    assert result.cer is None
    assert result.cer_no_spaces is None

    assert result.standard_word_counts.insertions == len(
        hypothesis.split()
    )

    assert result.standard_character_counts.insertions == len(
        hypothesis
    )

    assert (
        result.standard_character_no_spaces_counts.insertions
        == len(hypothesis.replace(" ", ""))
    )
