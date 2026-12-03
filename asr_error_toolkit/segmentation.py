"""Public segmentation-aware transcript analysis."""

from .normalisation import (
    NormalisationProfile,
    normalise_text,
)

from .segmentation_alignment import (
    _build_detailed_alignment,
    _find_optimal_alignment,
)

from .segmentation_types import (
    SegmentationAnalysis,
    _validate_max_group_size,
)


def _analyse_normalised_segmentation(
    reference: str,
    hypothesis: str,
    *,
    reference_raw: str,
    hypothesis_raw: str,
    profile: NormalisationProfile,
    max_group_size: int,
) -> SegmentationAnalysis:
    """Analyse already-normalised text with its provenance."""

    reference_words = tuple(reference.split())
    hypothesis_words = tuple(hypothesis.split())

    optimal = _find_optimal_alignment(
        reference_words,
        hypothesis_words,
        max_group_size=max_group_size,
    )

    steps = _build_detailed_alignment(optimal)

    return SegmentationAnalysis(
        reference=reference_words,
        hypothesis=hypothesis_words,
        alignment=steps,
        max_group_size=max_group_size,
        has_multiple_optimal_alignments=(
            optimal.has_multiple_optimal_alignments
        ),
        reference_raw=reference_raw,
        hypothesis_raw=hypothesis_raw,
        reference_normalised=reference,
        hypothesis_normalised=hypothesis,
        profile=profile,
    )


def analyse_segmentation(
    reference: str,
    hypothesis: str,
    *,
    profile: NormalisationProfile = "default",
    max_group_size: int = 4,
) -> SegmentationAnalysis:
    """Analyse transcript errors using word-group alignment.

    Both transcripts are normalised using the selected
    normalisation profile before whitespace tokenisation.

    Exact mergers, splits and boundary redistributions
    are distinguished from ordinary word edits.

    The alignment is selected using the hybrid
    lexicographic objective and deterministic operation
    priority.

    Character analysis excludes word boundaries.

    Empty transcripts are supported. Character error
    rates are undefined when the reference contains
    no characters.

    Parameters
    ----------
    reference:
        Reference transcript.

    hypothesis:
        Hypothesised transcript.

    profile:
        Existing toolkit normalisation profile.

    max_group_size:
        Maximum number of words permitted on either
        side of an alignment group.

    Returns
    -------
    SegmentationAnalysis
        Detailed segmentation-aware alignment,
        aggregate diagnostics and verified optimal-path
        ambiguity information.

    Notes
    -----
    This analysis supplements conventional WER and CER.
    Its ordinary word edit count is not a replacement
    for the conventional WER numerator.

    Segmentation candidates require exact concatenated
    character equality. Mixed character and boundary
    differences are not classified as exact segmentation
    events.
    """

    if not isinstance(reference, str):
        raise TypeError(
            "reference must be a string."
        )

    if not isinstance(hypothesis, str):
        raise TypeError(
            "hypothesis must be a string."
        )

    _validate_max_group_size(max_group_size)

    normalised_reference = normalise_text(
        reference,
        profile=profile,
    )

    normalised_hypothesis = normalise_text(
        hypothesis,
        profile=profile,
    )

    return _analyse_normalised_segmentation(
        normalised_reference,
        normalised_hypothesis,
        reference_raw=reference,
        hypothesis_raw=hypothesis,
        profile=profile,
        max_group_size=max_group_size,
    )
