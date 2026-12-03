"""Structured data models for segmentation-aware linguistic analysis."""

from dataclasses import dataclass
from typing import Literal

from .analysis_types import SequenceAnalysis


SegmentationOperation = Literal[
    "equal",
    "substitute",
    "delete",
    "insert",
    "merge",
    "split",
    "redistribute",
]


SUPPORTED_SEGMENTATION_OPERATIONS = (
    "equal",
    "substitute",
    "delete",
    "insert",
    "merge",
    "split",
    "redistribute",
)


from rapidfuzz.distance import Levenshtein
from .analysis_types import ErrorCounts

def _validate_boundaries(
    boundaries: tuple[int, ...],
    name: str,
) -> None:
    """Validate an ordered sequence of internal boundary positions."""

    if not isinstance(boundaries, tuple):
        raise TypeError(f"{name} must be a tuple.")

    for position in boundaries:
        if type(position) is not int:
            raise TypeError(
                f"{name} must contain integer positions."
            )

        if position <= 0:
            raise ValueError(
                f"{name} must contain positive positions."
            )

    if tuple(sorted(set(boundaries))) != boundaries:
        raise ValueError(
            f"{name} must be strictly increasing "
            "and contain no duplicates."
        )


def _validate_words(
    words: tuple[str, ...],
    name: str,
) -> None:
    """Validate a tuple of non-empty word tokens."""

    if not isinstance(words, tuple):
        raise TypeError(f"{name} must be a tuple.")

    for word in words:
        if not isinstance(word, str):
            raise TypeError(
                f"{name} must contain strings."
            )

        if not word:
            raise ValueError(
                f"{name} cannot contain empty words."
            )

        if any(character.isspace() for character in word):
            raise ValueError(
                f"{name} cannot contain whitespace "
                "within word tokens."
            )


def _validate_indices(
    indices: tuple[int, ...],
    expected_length: int,
    name: str,
) -> None:
    """Validate contiguous, zero-based token indices."""

    if not isinstance(indices, tuple):
        raise TypeError(f"{name} must be a tuple.")

    if len(indices) != expected_length:
        raise ValueError(
            f"{name} must contain one index per word."
        )

    for index in indices:
        if type(index) is not int:
            raise TypeError(
                f"{name} must contain integer indices."
            )

        if index < 0:
            raise ValueError(
                f"{name} cannot contain negative indices."
            )

    if indices:
        expected = tuple(
            range(
                indices[0],
                indices[0] + len(indices),
            )
        )

        if indices != expected:
            raise ValueError(
                f"{name} must contain contiguous "
                "increasing indices."
            )


def _validate_max_group_size(value: int) -> None:
    """Validate the maximum number of words per group side."""

    if type(value) is not int:
        raise TypeError(
            "max_group_size must be an integer."
        )

    if value < 1:
        raise ValueError(
            "max_group_size must be at least 1."
        )


def _boundary_positions(
    words: tuple[str, ...],
) -> tuple[int, ...]:
    """Calculate internal boundaries in concatenated words."""

    positions = []
    offset = 0

    for word in words[:-1]:
        offset += len(word)
        positions.append(offset)

    return tuple(positions)


@dataclass(frozen=True, slots=True)
class BoundaryAnalysis:
    """Boundary differences within identical character sequences.

    Positions are measured in Unicode code points relative
    to the beginning of the concatenated word group.

    External group boundaries are excluded.
    """

    reference_boundaries: tuple[int, ...]
    hypothesis_boundaries: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_boundaries(
            self.reference_boundaries,
            "reference_boundaries",
        )

        _validate_boundaries(
            self.hypothesis_boundaries,
            "hypothesis_boundaries",
        )

    @property
    def preserved_boundaries(self) -> tuple[int, ...]:
        """Internal boundaries present in both sequences."""

        return tuple(
            sorted(
                set(self.reference_boundaries)
                & set(self.hypothesis_boundaries)
            )
        )

    @property
    def removed_boundaries(self) -> tuple[int, ...]:
        """Reference boundaries absent from the hypothesis."""

        return tuple(
            sorted(
                set(self.reference_boundaries)
                - set(self.hypothesis_boundaries)
            )
        )

    @property
    def introduced_boundaries(self) -> tuple[int, ...]:
        """Hypothesis boundaries absent from the reference."""

        return tuple(
            sorted(
                set(self.hypothesis_boundaries)
                - set(self.reference_boundaries)
            )
        )

    @property
    def reference_boundary_count(self) -> int:
        return len(self.reference_boundaries)

    @property
    def hypothesis_boundary_count(self) -> int:
        return len(self.hypothesis_boundaries)

    @property
    def preserved_boundary_count(self) -> int:
        return len(self.preserved_boundaries)

    @property
    def removed_boundary_count(self) -> int:
        return len(self.removed_boundaries)

    @property
    def introduced_boundary_count(self) -> int:
        return len(self.introduced_boundaries)

    @property
    def total_boundary_errors(self) -> int:
        """Number of removed and introduced boundaries."""

        return (
            self.removed_boundary_count
            + self.introduced_boundary_count
        )

    @property
    def has_boundary_errors(self) -> bool:
        return self.total_boundary_errors > 0


@dataclass(frozen=True, slots=True)
class SegmentationAlignmentStep:
    """An aligned group of reference and hypothesis words.

    Character analysis operates on concatenated word groups,
    excluding inter-word spaces.

    Boundary analysis is available only when concatenated
    reference and hypothesis character sequences are equal.
    """

    reference: tuple[str, ...]
    hypothesis: tuple[str, ...]
    operation: SegmentationOperation
    reference_indices: tuple[int, ...]
    hypothesis_indices: tuple[int, ...]
    boundary_analysis: BoundaryAnalysis | None
    character_analysis: SequenceAnalysis[str]

    def __post_init__(self) -> None:
        _validate_words(
            self.reference,
            "reference",
        )

        _validate_words(
            self.hypothesis,
            "hypothesis",
        )

        _validate_indices(
            self.reference_indices,
            len(self.reference),
            "reference_indices",
        )

        _validate_indices(
            self.hypothesis_indices,
            len(self.hypothesis),
            "hypothesis_indices",
        )

        if self.operation not in SUPPORTED_SEGMENTATION_OPERATIONS:
            raise ValueError(
                f"Unsupported segmentation operation: "
                f"{self.operation!r}"
            )

        if not isinstance(
            self.character_analysis,
            SequenceAnalysis,
        ):
            raise TypeError(
                "character_analysis must be "
                "a SequenceAnalysis instance."
            )

        self._validate_operation()
        self._validate_character_analysis()
        self._validate_boundary_analysis()

    def _validate_operation(self) -> None:
        """Validate operation-specific group constraints."""

        reference_size = len(self.reference)
        hypothesis_size = len(self.hypothesis)

        identical = (
            self.reference_text == self.hypothesis_text
        )

        valid = False

        if self.operation == "equal":
            valid = (
                reference_size == 1
                and hypothesis_size == 1
                and identical
            )

        elif self.operation == "substitute":
            valid = (
                reference_size == 1
                and hypothesis_size == 1
                and not identical
            )

        elif self.operation == "delete":
            valid = (
                reference_size == 1
                and hypothesis_size == 0
            )

        elif self.operation == "insert":
            valid = (
                reference_size == 0
                and hypothesis_size == 1
            )

        elif self.operation == "merge":
            valid = (
                reference_size >= 2
                and hypothesis_size == 1
                and identical
            )

        elif self.operation == "split":
            valid = (
                reference_size == 1
                and hypothesis_size >= 2
                and identical
            )

        elif self.operation == "redistribute":
            valid = (
                reference_size >= 2
                and hypothesis_size >= 2
                and identical
                and self.reference != self.hypothesis
            )

        if not valid:
            raise ValueError(
                f"Invalid word groups for operation "
                f"{self.operation!r}."
            )

    def _validate_character_analysis(self) -> None:
        """Ensure character analysis matches the word groups."""

        if self.character_analysis.reference != tuple(
            self.reference_text
        ):
            raise ValueError(
                "Character analysis reference does not "
                "match the concatenated reference words."
            )

        if self.character_analysis.hypothesis != tuple(
            self.hypothesis_text
        ):
            raise ValueError(
                "Character analysis hypothesis does not "
                "match the concatenated hypothesis words."
            )

        if (
            self.character_analysis.counts.reference_units
            != len(self.reference_text)
        ):
            raise ValueError(
                "Character analysis reference count "
                "does not match the reference length."
            )

        if (
            self.character_analysis.counts.hypothesis_units
            != len(self.hypothesis_text)
        ):
            raise ValueError(
                "Character analysis hypothesis count "
                "does not match the hypothesis length."
            )

        if (
            self.reference_text == self.hypothesis_text
            and self.character_analysis.counts.total_errors != 0
        ):
            raise ValueError(
                "Identical character sequences must "
                "have zero character errors."
            )

    def _validate_boundary_analysis(self) -> None:
        """Ensure boundary analysis is applicable and consistent."""

        if self.reference_text != self.hypothesis_text:
            if self.boundary_analysis is not None:
                raise ValueError(
                    "Boundary analysis requires identical "
                    "concatenated character sequences."
                )

            return

        if not isinstance(
            self.boundary_analysis,
            BoundaryAnalysis,
        ):
            raise TypeError(
                "Identical concatenated sequences require "
                "a BoundaryAnalysis instance."
            )

        expected_reference = _boundary_positions(
            self.reference
        )

        expected_hypothesis = _boundary_positions(
            self.hypothesis
        )

        if (
            self.boundary_analysis.reference_boundaries
            != expected_reference
        ):
            raise ValueError(
                "Reference boundary positions do not "
                "match the reference word group."
            )

        if (
            self.boundary_analysis.hypothesis_boundaries
            != expected_hypothesis
        ):
            raise ValueError(
                "Hypothesis boundary positions do not "
                "match the hypothesis word group."
            )

    @property
    def reference_text(self) -> str:
        """Reference words concatenated without spaces."""

        return "".join(self.reference)

    @property
    def hypothesis_text(self) -> str:
        """Hypothesis words concatenated without spaces."""

        return "".join(self.hypothesis)

    @property
    def reference_word_count(self) -> int:
        return len(self.reference)

    @property
    def hypothesis_word_count(self) -> int:
        return len(self.hypothesis)

    @property
    def is_segmentation_error(self) -> bool:
        """Whether the step is an exact segmentation event."""

        return self.operation in (
            "merge",
            "split",
            "redistribute",
        )

    @property
    def cer(self) -> float | None:
        """Group-level character error rate without spaces."""

        return self.character_analysis.error_rate


@dataclass(frozen=True, slots=True)
class SegmentationAnalysis:
    """Complete segmentation-aware alignment of an utterance."""

    reference: tuple[str, ...]
    hypothesis: tuple[str, ...]
    alignment: tuple[SegmentationAlignmentStep, ...]
    max_group_size: int
    has_multiple_optimal_alignments: bool | None = None
    reference_raw: str | None = None
    hypothesis_raw: str | None = None
    reference_normalised: str | None = None
    hypothesis_normalised: str | None = None
    profile: str | None = None

    def __post_init__(self) -> None:
        _validate_words(
            self.reference,
            "reference",
        )

        _validate_words(
            self.hypothesis,
            "hypothesis",
        )

        _validate_max_group_size(
            self.max_group_size
        )

        if not isinstance(self.alignment, tuple):
            raise TypeError(
                "alignment must be a tuple."
            )

        reconstructed_reference = []
        reconstructed_hypothesis = []

        reference_indices = []
        hypothesis_indices = []

        for step in self.alignment:
            if not isinstance(
                step,
                SegmentationAlignmentStep,
            ):
                raise TypeError(
                    "alignment must contain "
                    "SegmentationAlignmentStep instances."
                )

            if (
                step.reference_word_count
                > self.max_group_size
                or step.hypothesis_word_count
                > self.max_group_size
            ):
                raise ValueError(
                    "Alignment group exceeds max_group_size."
                )

            reconstructed_reference.extend(
                step.reference
            )

            reconstructed_hypothesis.extend(
                step.hypothesis
            )

            reference_indices.extend(
                step.reference_indices
            )

            hypothesis_indices.extend(
                step.hypothesis_indices
            )

        if tuple(reconstructed_reference) != self.reference:
            raise ValueError(
                "Alignment does not reconstruct "
                "the reference sequence."
            )

        if tuple(reconstructed_hypothesis) != self.hypothesis:
            raise ValueError(
                "Alignment does not reconstruct "
                "the hypothesis sequence."
            )

        if reference_indices != list(
            range(len(self.reference))
        ):
            raise ValueError(
                "Alignment reference indices are inconsistent."
            )

        if hypothesis_indices != list(
            range(len(self.hypothesis))
        ):
            raise ValueError(
                "Alignment hypothesis indices are inconsistent."
            )


        if (
            self.has_multiple_optimal_alignments is not None
            and type(
                self.has_multiple_optimal_alignments
            ) is not bool
        ):
            raise TypeError(
                "has_multiple_optimal_alignments must "
                "be a boolean or None."
            )


        provenance = (
            self.reference_raw,
            self.hypothesis_raw,
            self.reference_normalised,
            self.hypothesis_normalised,
            self.profile,
        )

        for value in provenance:
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    "Provenance fields must be strings or None."
                )

        if any(value is not None for value in provenance):

            if any(value is None for value in provenance):
                raise ValueError(
                    "Normalisation provenance must be complete."
                )

            if tuple(self.reference_normalised.split()) != self.reference:
                raise ValueError(
                    "Reference provenance tokenisation mismatch."
                )

            if tuple(self.hypothesis_normalised.split()) != self.hypothesis:
                raise ValueError(
                    "Hypothesis provenance tokenisation mismatch."
                )

    @property
    def equal_count(self) -> int:
        return sum(
            step.operation == "equal"
            for step in self.alignment
        )

    @property
    def substitution_count(self) -> int:
        return sum(
            step.operation == "substitute"
            for step in self.alignment
        )

    @property
    def deletion_count(self) -> int:
        return sum(
            step.operation == "delete"
            for step in self.alignment
        )

    @property
    def insertion_count(self) -> int:
        return sum(
            step.operation == "insert"
            for step in self.alignment
        )

    @property
    def merger_count(self) -> int:
        return sum(
            step.operation == "merge"
            for step in self.alignment
        )

    @property
    def split_count(self) -> int:
        return sum(
            step.operation == "split"
            for step in self.alignment
        )

    @property
    def redistribution_count(self) -> int:
        return sum(
            step.operation == "redistribute"
            for step in self.alignment
        )

    @property
    def segmentation_event_count(self) -> int:
        return (
            self.merger_count
            + self.split_count
            + self.redistribution_count
        )

    @property
    def ordinary_word_edit_count(self) -> int:
        """Word edits outside exact segmentation groups.

        This is not the standard WER numerator.
        """

        return (
            self.substitution_count
            + self.deletion_count
            + self.insertion_count
        )

    @property
    def removed_boundary_count(self) -> int:
        return sum(
            step.boundary_analysis.removed_boundary_count
            for step in self.alignment
            if step.boundary_analysis is not None
        )

    @property
    def introduced_boundary_count(self) -> int:
        return sum(
            step.boundary_analysis.introduced_boundary_count
            for step in self.alignment
            if step.boundary_analysis is not None
        )

    @property
    def total_boundary_errors(self) -> int:
        return (
            self.removed_boundary_count
            + self.introduced_boundary_count
        )

    @property
    def reference_words_affected(self) -> int:
        return sum(
            step.reference_word_count
            for step in self.alignment
            if step.is_segmentation_error
        )

    @property
    def hypothesis_words_affected(self) -> int:
        return sum(
            step.hypothesis_word_count
            for step in self.alignment
            if step.is_segmentation_error
        )

    @property
    def has_segmentation_errors(self) -> bool:
        return self.segmentation_event_count > 0


    @property
    def character_counts(self) -> ErrorCounts:
        """Aggregate character counts within selected groups."""

        return ErrorCounts(
            substitutions=sum(
                step.character_analysis.counts.substitutions
                for step in self.alignment
            ),
            deletions=sum(
                step.character_analysis.counts.deletions
                for step in self.alignment
            ),
            insertions=sum(
                step.character_analysis.counts.insertions
                for step in self.alignment
            ),
            hits=sum(
                step.character_analysis.counts.hits
                for step in self.alignment
            ),
        )

    @property
    def group_character_distance(self) -> int:
        """Total character edits within selected groups."""

        return self.character_counts.total_errors

    @property
    def group_cer(self) -> float | None:
        """Group-constrained character error rate."""

        return self.character_counts.error_rate

    @property
    def global_character_distance(self) -> int:
        """Unrestricted character distance without boundaries."""

        return Levenshtein.distance(
            "".join(self.reference),
            "".join(self.hypothesis),
        )

    @property
    def global_cer(self) -> float | None:
        """Unrestricted non-space character error rate."""

        reference_length = sum(
            len(word)
            for word in self.reference
        )

        if reference_length == 0:
            return None

        return (
            self.global_character_distance
            / reference_length
        )

    @property
    def character_alignment_excess(self) -> int:
        """Additional edits imposed by group correspondence."""

        excess = (
            self.group_character_distance
            - self.global_character_distance
        )

        if excess < 0:
            raise RuntimeError(
                "Group character distance is smaller "
                "than unrestricted character distance."
            )

        return excess

    @property
    def has_character_alignment_excess(self) -> bool:
        """Whether group alignment introduces extra edits."""

        return self.character_alignment_excess > 0
