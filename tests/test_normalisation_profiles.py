"""Tests for configurable transcript normalisation profiles."""

import pytest

from hypothesis import given, settings
from hypothesis import strategies as st

from asr_error_toolkit.normalisation import (
    SUPPORTED_PROFILES,
    normalise_text,
)


def test_supported_profiles():
    assert SUPPORTED_PROFILES == (
        "default",
        "honours_v1",
        "pre_normalised",
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("MOLO", "molo"),
        ("Molo, unjani?", "molo unjani"),
        ("  molo   unjani  ", "molo unjani"),
        ("Molo [noise] unjani?", "molo noise unjani"),
        ("Stra\u00dfe", "strasse"),
        ("\uff11\uff12\uff13", "123"),
        ("e\u0301", "\u00e9"),
        ("", ""),
    ],
)
def test_default_profile(text, expected):
    assert normalise_text(text) == expected

    assert normalise_text(
        text,
        profile="default",
    ) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Umlando, omningi wezindawo.",
            "umlando omningi wezindawo",
        ),
        (
            "Molo [noise] unjani?",
            "molo unjani",
        ),
        (
            "[noise] Molo [laughter] unjani [silence]",
            "molo unjani",
        ),
        (
            "molo[noise]unjani",
            "molo unjani",
        ),
        ("Stra\u00dfe", "stra\u00dfe"),
        ("\uff11\uff12\uff13", "\uff11\uff12\uff13"),
        ("e\u0301", "\u00e9"),
        ("  MOLO\tUNJANI\n  ", "molo unjani"),
        ("uR 1.7 billion", "ur 1 7 billion"),
        ("50%", "50"),
        ("kwa-zulu", "kwa zulu"),
        ("ngiyabathanda", "ngiyabathanda"),
        ("", ""),
        ("   \t\n ", ""),
        ("[noise]", ""),
        ("?!...", ""),
    ],
)
def test_honours_profile(text, expected):
    assert normalise_text(
        text,
        profile="honours_v1",
    ) == expected


def test_unicode_compatibility_difference():
    text = "\uff21\uff22\uff23"

    assert normalise_text(
        text,
        profile="default",
    ) == "abc"

    assert normalise_text(
        text,
        profile="honours_v1",
    ) == "\uff41\uff42\uff43"


def test_unicode_punctuation_difference():
    text = "molo\u2014unjani"

    assert normalise_text(
        text,
        profile="default",
    ) == "molo unjani"

    assert normalise_text(
        text,
        profile="honours_v1",
    ) == text


@pytest.mark.parametrize(
    "text",
    [
        "  MOLO   UNJANI  ",
        "Molo [noise] unjani?",
        "e\u0301",
        "\uff11\uff12\uff13",
        "\u01c0\u01c1\u01c3",
        "t\u02b0",
        "a\u02d0",
        "",
        "\t\n ",
    ],
)
def test_pre_normalised_passthrough(text):
    assert normalise_text(
        text,
        profile="pre_normalised",
    ) == text


@pytest.mark.parametrize(
    "profile",
    SUPPORTED_PROFILES,
)
@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}],
)
def test_invalid_input_types(profile, value):
    with pytest.raises(
        TypeError,
        match="Input must be a string",
    ):
        normalise_text(
            value,
            profile=profile,
        )


@pytest.mark.parametrize(
    "profile",
    ["invalid", "", None, "DEFAULT"],
)
def test_unsupported_profiles(profile):
    with pytest.raises(
        ValueError,
        match="Unsupported normalisation profile",
    ):
        normalise_text(
            "molo",
            profile=profile,
        )


@pytest.mark.parametrize(
    "profile",
    SUPPORTED_PROFILES,
)
def test_nguni_orthographic_click_letters(profile):
    text = "c q x gc gq gx nc nq nx"

    assert normalise_text(
        text,
        profile=profile,
    ) == text


def test_ipa_length_marker_policy():
    text = "a\u02d0"

    assert normalise_text(
        text,
        profile="default",
    ) == text

    assert normalise_text(
        text,
        profile="honours_v1",
    ) == "a"

    assert normalise_text(
        text,
        profile="pre_normalised",
    ) == text


@given(st.text(max_size=200))
@settings(max_examples=500)
def test_passthrough_property(text):
    assert normalise_text(
        text,
        profile="pre_normalised",
    ) == text


@given(st.text(max_size=200))
@settings(max_examples=500)
def test_default_backward_compatibility_property(text):
    assert normalise_text(text) == normalise_text(
        text,
        profile="default",
    )


@given(
    text=st.text(max_size=200),
    profile=st.sampled_from(
        ["default", "honours_v1"]
    ),
)
@settings(max_examples=500)
def test_whitespace_normalisation_property(text, profile):
    result = normalise_text(
        text,
        profile=profile,
    )

    assert result == " ".join(result.split())


@given(
    text=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        max_size=200,
    ),
    profile=st.sampled_from(SUPPORTED_PROFILES),
)
@settings(max_examples=300)
def test_plain_text_idempotence_property(text, profile):
    first = normalise_text(
        text,
        profile=profile,
    )

    second = normalise_text(
        first,
        profile=profile,
    )

    assert first == second
