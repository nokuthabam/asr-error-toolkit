import pytest

from asr_error_toolkit.alignment import align_transcripts
from asr_error_toolkit.metrics import calculate_cer, calculate_wer
from asr_error_toolkit.normalisation import normalise_text


REFERENCE = "Molo [noise] unjani?"
HYPOTHESIS = "molo unjani"


@pytest.mark.parametrize(
    "profile, expected",
    [
        ("default", 1 / 3),
        ("honours_v1", 0.0),
        ("pre_normalised", 1.0),
    ],
)
def test_wer_profiles(profile, expected):
    assert calculate_wer(
        REFERENCE,
        HYPOTHESIS,
        profile=profile,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "profile, expected",
    [
        ("default", 6 / 17),
        ("honours_v1", 0.0),
        ("pre_normalised", 0.5),
    ],
)
def test_cer_profiles(profile, expected):
    assert calculate_cer(
        REFERENCE,
        HYPOTHESIS,
        profile=profile,
    ) == pytest.approx(expected)


def test_default_alignment_retains_annotation_content():
    assert align_transcripts(
        REFERENCE,
        HYPOTHESIS,
        profile="default",
    ) == [
        {
            "reference": "molo",
            "hypothesis": "molo",
            "operation": "equal",
        },
        {
            "reference": "noise",
            "hypothesis": "",
            "operation": "delete",
        },
        {
            "reference": "unjani",
            "hypothesis": "unjani",
            "operation": "equal",
        },
    ]


def test_honours_alignment_removes_annotations():
    assert align_transcripts(
        REFERENCE,
        HYPOTHESIS,
        profile="honours_v1",
    ) == [
        {
            "reference": "molo",
            "hypothesis": "molo",
            "operation": "equal",
        },
        {
            "reference": "unjani",
            "hypothesis": "unjani",
            "operation": "equal",
        },
    ]


def test_pre_normalised_alignment_preserves_case():
    assert align_transcripts(
        "MOLO",
        "molo",
        profile="pre_normalised",
    ) == [
        {
            "reference": "MOLO",
            "hypothesis": "molo",
            "operation": "substitute",
        },
    ]


@pytest.mark.parametrize(
    "function",
    [
        calculate_wer,
        calculate_cer,
        align_transcripts,
    ],
)
def test_default_profile_backward_compatibility(function):
    assert function(
        REFERENCE,
        HYPOTHESIS,
    ) == function(
        REFERENCE,
        HYPOTHESIS,
        profile="default",
    )


@pytest.mark.parametrize(
    "function",
    [
        calculate_wer,
        calculate_cer,
        align_transcripts,
    ],
)
def test_invalid_profile_rejected(function):
    with pytest.raises(ValueError):
        function(
            REFERENCE,
            HYPOTHESIS,
            profile="invalid",
        )


@pytest.mark.parametrize(
    "function",
    [
        calculate_wer,
        calculate_cer,
        align_transcripts,
    ],
)
def test_reference_empty_after_normalisation(function):
    with pytest.raises(ValueError):
        function(
            "[noise]",
            "molo",
            profile="honours_v1",
        )


@pytest.mark.parametrize(
    "function",
    [
        calculate_wer,
        calculate_cer,
    ],
)
def test_hypothesis_empty_after_normalisation(function):
    assert function(
        "molo",
        "[noise]",
        profile="honours_v1",
    ) == pytest.approx(1.0)


def test_legacy_alignment_empty_hypothesis_policy():
    with pytest.raises(ValueError):
        align_transcripts(
            "molo",
            "[noise]",
            profile="honours_v1",
        )


def test_nested_annotation_removal_order():
    assert normalise_text(
        "molo [[n]] unjani",
        profile="honours_v1",
    ) == "molo unjani"


@pytest.mark.parametrize(
    "function",
    [
        calculate_wer,
        calculate_cer,
        align_transcripts,
    ],
)
def test_pre_normalised_matches_explicit_normalisation(function):
    reference = normalise_text(
        REFERENCE,
        profile="honours_v1",
    )

    hypothesis = normalise_text(
        HYPOTHESIS,
        profile="honours_v1",
    )

    assert function(
        REFERENCE,
        HYPOTHESIS,
        profile="honours_v1",
    ) == function(
        reference,
        hypothesis,
        profile="pre_normalised",
    )
