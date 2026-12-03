"""Boundary extraction and comparison for segmentation analysis.

Boundary positions are measured in Unicode code points
within concatenated word sequences. External boundaries
are excluded.

Boundary comparisons require identical concatenated
character sequences.
"""

from .segmentation_types import (
    BoundaryAnalysis,
    _boundary_positions,
    _validate_words,
)


def extract_boundaries(
    words: tuple[str, ...],
) -> tuple[int, ...]:
    """Extract internal word boundary positions.

    Parameters
    ----------
    words:
        A tuple of non-empty word tokens without whitespace.

    Returns
    -------
    tuple[int, ...]
        Strictly increasing internal boundary positions,
        measured in Unicode code points.

        Empty sequences and single-word sequences have
        no internal boundaries.

    Raises
    ------
    TypeError
        If words is not a tuple or contains non-string tokens.

    ValueError
        If a token is empty or contains whitespace.
    """

    _validate_words(words, "words")

    return _boundary_positions(words)


def compare_boundaries(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
) -> BoundaryAnalysis:
    """Compare boundaries in identical character sequences.

    The reference and hypothesis may contain different
    numbers of words and different boundary positions,
    but their concatenated character sequences must match
    exactly.

    No text normalisation or approximate character
    matching is performed.

    Parameters
    ----------
    reference:
        Reference word tokens.

    hypothesis:
        Hypothesis word tokens.

    Returns
    -------
    BoundaryAnalysis
        Internal reference and hypothesis boundaries,
        with computed preserved, removed and introduced
        boundary positions.

    Raises
    ------
    TypeError
        If either word sequence has an invalid type.

    ValueError
        If either sequence contains invalid tokens or
        their concatenated character sequences differ.
    """

    reference_boundaries = extract_boundaries(reference)

    hypothesis_boundaries = extract_boundaries(hypothesis)

    reference_text = "".join(reference)

    hypothesis_text = "".join(hypothesis)

    if reference_text != hypothesis_text:
        raise ValueError(
            "Boundary comparison requires identical "
            "concatenated character sequences."
        )

    return BoundaryAnalysis(
        reference_boundaries=reference_boundaries,
        hypothesis_boundaries=hypothesis_boundaries,
    )
