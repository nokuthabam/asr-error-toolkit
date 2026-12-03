"""Hierarchical linguistic error analysis."""

from collections.abc import Sequence
from typing import TypeVar

import jiwer

from .analysis_types import (
    ErrorCounts,
    SequenceAnalysis,
    TranscriptAnalysis,
    WordAnalysis,
)

from .normalisation import (
    NormalisationProfile,
    normalise_text,
)

from .sequence_alignment import (
    AlignmentStep,
    align_sequences,
)


Token = TypeVar("Token")


def count_alignment_operations(
    alignment: Sequence[AlignmentStep[Token]],
) -> ErrorCounts:
    """Derive error counts from a sequence alignment."""

    substitutions = 0
    deletions = 0
    insertions = 0
    hits = 0

    for step in alignment:
        if step.operation == "equal":
            hits += 1

        elif step.operation == "substitute":
            substitutions += 1

        elif step.operation == "delete":
            deletions += 1

        elif step.operation == "insert":
            insertions += 1

        else:
            raise ValueError(
                f"Unsupported alignment operation: "
                f"{step.operation!r}"
            )

    return ErrorCounts(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
    )


def analyse_sequence(
    reference: Sequence[Token],
    hypothesis: Sequence[Token],
) -> SequenceAnalysis[Token]:
    """
    Analyse arbitrary sequences using unit-cost
    Levenshtein alignment.

    No transcript normalisation or tokenisation
    is performed.
    """

    reference_tokens = tuple(reference)
    hypothesis_tokens = tuple(hypothesis)

    alignment = tuple(
        align_sequences(
            reference_tokens,
            hypothesis_tokens,
        )
    )

    counts = count_alignment_operations(alignment)

    if counts.reference_units != len(reference_tokens):
        raise RuntimeError(
            "Reference token count does not match alignment."
        )

    if counts.hypothesis_units != len(hypothesis_tokens):
        raise RuntimeError(
            "Hypothesis token count does not match alignment."
        )

    return SequenceAnalysis(
        reference=reference_tokens,
        hypothesis=hypothesis_tokens,
        alignment=alignment,
        counts=counts,
    )


def analyse_characters(
    reference: str,
    hypothesis: str,
    *,
    include_spaces: bool = True,
) -> SequenceAnalysis[str]:
    """
    Analyse Unicode code points in two transcripts.

    Input strings are analysed as supplied, without
    case conversion or transcript normalisation.

    When include_spaces is False, ASCII spaces
    are removed before alignment.
    """

    if not isinstance(reference, str):
        raise TypeError("Reference must be a string.")

    if not isinstance(hypothesis, str):
        raise TypeError("Hypothesis must be a string.")

    if not isinstance(include_spaces, bool):
        raise TypeError("include_spaces must be a boolean.")

    if not include_spaces:
        reference = reference.replace(" ", "")
        hypothesis = hypothesis.replace(" ", "")

    return analyse_sequence(
        reference,
        hypothesis,
    )


def analyse_words(
    reference: str,
    hypothesis: str,
) -> SequenceAnalysis[str]:
    """
    Analyse individual whitespace-delimited word tokens.

    Input transcripts are analysed as supplied.
    No case conversion or transcript normalisation
    is performed.

    Each alignment step represents an individual
    word match, substitution, deletion or insertion.

    Empty reference and hypothesis strings are supported.
    """

    if not isinstance(reference, str):
        raise TypeError("Reference must be a string.")

    if not isinstance(hypothesis, str):
        raise TypeError("Hypothesis must be a string.")

    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    return analyse_sequence(
        reference_words,
        hypothesis_words,
    )


def analyse_word_details(
    word_analysis: SequenceAnalysis[str],
) -> tuple[WordAnalysis, ...]:
    """
    Generate nested character analysis for each aligned word.

    Every word alignment operation is retained, including
    matches, substitutions, deletions and insertions.

    Missing reference or hypothesis words are represented
    as empty character sequences for character analysis.

    Character indices are local to each aligned word.
    Word indices retain their original token positions.

    No additional transcript normalisation is performed.
    """

    if not isinstance(word_analysis, SequenceAnalysis):
        raise TypeError(
            "word_analysis must be a SequenceAnalysis instance."
        )

    details = []

    for step in word_analysis.alignment:
        reference = (
            step.reference
            if step.reference is not None
            else ""
        )

        hypothesis = (
            step.hypothesis
            if step.hypothesis is not None
            else ""
        )

        character_analysis = analyse_characters(
            reference,
            hypothesis,
        )

        details.append(
            WordAnalysis(
                word_alignment=step,
                character_analysis=character_analysis,
            )
        )

    return tuple(details)


def _counts_from_jiwer(result) -> ErrorCounts:
    """Convert JiWER processing results into standard counts."""

    return ErrorCounts(
        substitutions=result.substitutions,
        deletions=result.deletions,
        insertions=result.insertions,
        hits=result.hits,
    )


def analyse_transcripts(
    reference: str,
    hypothesis: str,
    *,
    profile: NormalisationProfile = "default",
    include_segmentation: bool = False,
    max_group_size: int = 4,
) -> TranscriptAnalysis:
    """
    Perform hierarchical word and character error analysis.

    Standard WER and CER counts are calculated using JiWER.

    Detailed linguistic alignments are calculated using
    the deterministic sequence alignment engine.

    Raw and normalised transcripts are retained.

    Error rates with zero reference units are represented
    as None, while insertion counts remain available.

    Character analysis operates on Unicode code points.
    """


    if type(include_segmentation) is not bool:
        raise TypeError(
            "include_segmentation must be a boolean."
        )

    from .segmentation_types import _validate_max_group_size

    _validate_max_group_size(max_group_size)


    reference_raw = reference
    hypothesis_raw = hypothesis

    reference = normalise_text(
        reference,
        profile=profile,
    )

    hypothesis = normalise_text(
        hypothesis,
        profile=profile,
    )

    # Standard metrics calculated independently using JiWER.

    standard_word_counts = _counts_from_jiwer(
        jiwer.process_words(
            reference,
            hypothesis,
        )
    )

    standard_character_counts = _counts_from_jiwer(
        jiwer.process_characters(
            reference,
            hypothesis,
        )
    )

    standard_character_no_spaces_counts = _counts_from_jiwer(
        jiwer.process_characters(
            reference.replace(" ", ""),
            hypothesis.replace(" ", ""),
        )
    )

    # Deterministic linguistic alignments.

    word_analysis = analyse_words(
        reference,
        hypothesis,
    )

    character_analysis = analyse_characters(
        reference,
        hypothesis,
        include_spaces=True,
    )

    character_no_spaces_analysis = analyse_characters(
        reference,
        hypothesis,
        include_spaces=False,
    )

    # Character analysis within each aligned word pair.

    word_details = analyse_word_details(
        word_analysis,
    )


    segmentation = None

    if include_segmentation:

        from .segmentation import (
            _analyse_normalised_segmentation,
        )

        segmentation = _analyse_normalised_segmentation(
            reference,
            hypothesis,
            reference_raw=reference_raw,
            hypothesis_raw=hypothesis_raw,
            profile=profile,
            max_group_size=max_group_size,
        )

    return TranscriptAnalysis(
        reference_raw=reference_raw,
        hypothesis_raw=hypothesis_raw,
        reference=reference,
        hypothesis=hypothesis,
        profile=profile,
        standard_word_counts=standard_word_counts,
        standard_character_counts=standard_character_counts,
        standard_character_no_spaces_counts=(
            standard_character_no_spaces_counts
        ),
        word_analysis=word_analysis,
        character_analysis=character_analysis,
        character_no_spaces_analysis=(
            character_no_spaces_analysis
        ),
        word_details=word_details,
        segmentation=segmentation,
    )
