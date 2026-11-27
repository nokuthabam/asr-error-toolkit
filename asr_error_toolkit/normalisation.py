"""Configurable transcript normalisation for ASR evaluation."""

import re
import unicodedata
from typing import Literal


NormalisationProfile = Literal[
    "default",
    "honours_v1",
    "pre_normalised",
]

SUPPORTED_PROFILES = (
    "default",
    "honours_v1",
    "pre_normalised",
)


# Explicit punctuation policy used by the Masters inference pipeline.
HONOURS_CHARS_TO_REMOVE_REGEX = (
    r"""[,\?\.\!\-\;\:"\u201c%\u2018\u201d'"""
    r"""\u2026\u2022\u00b0\(\)=\*/`\u02d0\u2019]"""
)


def _normalise_default(text: str) -> str:
    """Preserve the original toolkit normalisation behaviour."""

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text
    )

    return re.sub(r"\s+", " ", text).strip()


def _normalise_honours_v1(text: str) -> str:
    """Apply the Masters inference transcript normalisation policy."""

    text = unicodedata.normalize("NFC", text)
    text = text.lower().strip()

    # Remove explicitly recognised annotation tags first.
    text = re.sub(
        r"\[(n|s|um|uh|sos|silence)\]",
        " ",
        text,
    )

    # Remove bracketed annotations.
    text = re.sub(r"\[[^\]]*\]", " ", text)

    # Replace explicitly configured punctuation with spaces.
    text = re.sub(HONOURS_CHARS_TO_REMOVE_REGEX, " ", text)

    return re.sub(r"\s+", " ", text).strip()


def normalise_text(
    text: str,
    *,
    profile: NormalisationProfile = "default",
) -> str:
    """
    Normalise a transcript using a named processing profile.

    Parameters
    ----------
    text:
        Transcript to process.

    profile:
        default:
            Original toolkit behaviour using NFKC, casefolding,
            Unicode punctuation removal and whitespace consolidation.

        honours_v1:
            Masters inference policy using NFC, lowercase conversion,
            bracketed annotation removal and explicit punctuation removal.

        pre_normalised:
            Return the input unchanged. Intended for transcripts
            that have already been normalised externally.

    Returns
    -------
    str
        Processed transcript.

    Raises
    ------
    TypeError
        If the transcript is not a string.

    ValueError
        If the requested normalisation profile is unsupported.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if profile == "default":
        return _normalise_default(text)

    if profile == "honours_v1":
        return _normalise_honours_v1(text)

    if profile == "pre_normalised":
        return text

    raise ValueError(
        f"Unsupported normalisation profile: {profile!r}. "
        f"Supported profiles: {', '.join(SUPPORTED_PROFILES)}."
    )
