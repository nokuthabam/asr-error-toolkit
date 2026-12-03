"""Lexicographic costs for segmentation-aware alignment.

The hybrid optimisation objective minimises, in order:

1. Ordinary word edits.
2. Group-level non-space character edits.
3. Segmentation boundary errors.
4. Words affected by segmentation events.

These costs are independent of conventional WER and CER.
"""

from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from .segmentation_boundaries import compare_boundaries
from .segmentation_types import (
    SegmentationOperation,
    SUPPORTED_SEGMENTATION_OPERATIONS,
    _validate_words,
)


@dataclass(frozen=True, slots=True, order=True)
class AlignmentCost:
    """Immutable lexicographically ordered alignment cost.

    Field order defines optimisation priority.
    """

    ordinary_edits: int = 0
    character_edits: int = 0
    boundary_errors: int = 0
    affected_words: int = 0

    def __post_init__(self) -> None:
        for name in (
            "ordinary_edits",
            "character_edits",
            "boundary_errors",
            "affected_words",
        ):
            value = getattr(self, name)

            if type(value) is not int:
                raise TypeError(
                    f"{name} must be an integer."
                )

            if value < 0:
                raise ValueError(
                    f"{name} must be non-negative."
                )

    def __add__(self, other: object) -> "AlignmentCost":
        if not isinstance(other, AlignmentCost):
            return NotImplemented

        return AlignmentCost(
            ordinary_edits=(
                self.ordinary_edits
                + other.ordinary_edits
            ),
            character_edits=(
                self.character_edits
                + other.character_edits
            ),
            boundary_errors=(
                self.boundary_errors
                + other.boundary_errors
            ),
            affected_words=(
                self.affected_words
                + other.affected_words
            ),
        )

    @property
    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return the cost in optimisation priority order."""
        return (
            self.ordinary_edits,
            self.character_edits,
            self.boundary_errors,
            self.affected_words,
        )


ZERO_COST = AlignmentCost()


_TRANSITION_PRIORITIES = {
    "equal": 0,
    "merge": 1,
    "split": 2,
    "redistribute": 3,
    "substitute": 4,
    "delete": 5,
    "insert": 6,
}


def transition_priority(
    operation: SegmentationOperation,
) -> int:
    """Return the deterministic preference of an operation.

    Lower values indicate higher preference.

    This preference must only be applied when complete
    alignment costs are identical.
    """
    if operation not in SUPPORTED_SEGMENTATION_OPERATIONS:
        raise ValueError(
            f"Unsupported segmentation operation: "
            f"{operation!r}."
        )

    return _TRANSITION_PRIORITIES[operation]


def calculate_transition_cost(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    operation: SegmentationOperation,
) -> AlignmentCost:
    """Calculate the hybrid cost of a valid transition.

    Multiword segmentation transitions require identical
    concatenated character sequences and different internal
    word boundaries.

    Character distances are calculated over concatenated
    Unicode code-point sequences without spaces.

    Raises:
        TypeError: Invalid input types.
        ValueError: Invalid operation or word grouping.
    """
    _validate_words(reference, "reference")
    _validate_words(hypothesis, "hypothesis")

    if operation not in SUPPORTED_SEGMENTATION_OPERATIONS:
        raise ValueError(
            f"Unsupported segmentation operation: "
            f"{operation!r}."
        )

    reference_count = len(reference)
    hypothesis_count = len(hypothesis)

    reference_text = "".join(reference)
    hypothesis_text = "".join(hypothesis)

    identical_text = (
        reference_text == hypothesis_text
    )

    if operation == "equal":
        if not (
            reference_count == 1
            and hypothesis_count == 1
            and identical_text
        ):
            raise ValueError(
                "Equal requires identical single words."
            )

        return ZERO_COST

    if operation == "substitute":
        if not (
            reference_count == 1
            and hypothesis_count == 1
            and not identical_text
        ):
            raise ValueError(
                "Substitution requires different single words."
            )

        return AlignmentCost(
            ordinary_edits=1,
            character_edits=Levenshtein.distance(
                reference_text,
                hypothesis_text,
            ),
        )

    if operation == "delete":
        if not (
            reference_count == 1
            and hypothesis_count == 0
        ):
            raise ValueError(
                "Deletion requires one reference word "
                "and an empty hypothesis."
            )

        return AlignmentCost(
            ordinary_edits=1,
            character_edits=len(reference_text),
        )

    if operation == "insert":
        if not (
            reference_count == 0
            and hypothesis_count == 1
        ):
            raise ValueError(
                "Insertion requires an empty reference "
                "and one hypothesis word."
            )

        return AlignmentCost(
            ordinary_edits=1,
            character_edits=len(hypothesis_text),
        )

    if operation == "merge":
        valid_group = (
            reference_count >= 2
            and hypothesis_count == 1
        )

    elif operation == "split":
        valid_group = (
            reference_count == 1
            and hypothesis_count >= 2
        )

    else:
        valid_group = (
            reference_count >= 2
            and hypothesis_count >= 2
            and reference != hypothesis
        )

    if not valid_group:
        raise ValueError(
            f"Invalid word grouping for {operation!r}."
        )

    if not identical_text:
        raise ValueError(
            "Segmentation transitions require identical "
            "concatenated character sequences."
        )

    boundary_analysis = compare_boundaries(
        reference,
        hypothesis,
    )

    if not boundary_analysis.has_boundary_errors:
        raise ValueError(
            "Segmentation transitions require "
            "different internal word boundaries."
        )

    return AlignmentCost(
        boundary_errors=(
            boundary_analysis.total_boundary_errors
        ),
        affected_words=(
            reference_count + hypothesis_count
        ),
    )
