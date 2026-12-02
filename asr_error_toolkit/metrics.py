"""Standard ASR error metrics."""

from jiwer import wer, cer

from .normalisation import NormalisationProfile, normalise_text


def calculate_wer(
    reference: str,
    hypothesis: str,
    *,
    profile: NormalisationProfile = "default",
) -> float:
    """
    Calculate Word Error Rate using the selected
    transcript normalisation profile.
    """

    reference = normalise_text(reference, profile=profile)
    hypothesis = normalise_text(hypothesis, profile=profile)

    if not reference:
        raise ValueError(
            "Reference cannot be empty when calculating WER."
        )

    return wer(reference, hypothesis)


def calculate_cer(
    reference: str,
    hypothesis: str,
    *,
    profile: NormalisationProfile = "default",
) -> float:
    """
    Calculate Character Error Rate using the selected
    transcript normalisation profile.
    """

    reference = normalise_text(reference, profile=profile)
    hypothesis = normalise_text(hypothesis, profile=profile)

    if not reference:
        raise ValueError(
            "Reference cannot be empty when calculating CER."
        )

    return cer(reference, hypothesis)
