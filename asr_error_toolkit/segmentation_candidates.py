"""Discover exact segmentation candidates between word sequences.

Candidates represent possible alignment transitions, rather
than final alignment decisions.

Only minimal groups with identical concatenated character
sequences and differing internal boundaries are accepted.
"""

from dataclasses import dataclass
from typing import Literal

from .segmentation_boundaries import compare_boundaries

from .segmentation_types import (
    BoundaryAnalysis,
    _validate_words,
    _validate_max_group_size,
)


CandidateOperation = Literal[
    "merge",
    "split",
    "redistribute",
]


def _validate_start_index(
    index: int,
    sequence_length: int,
    name: str,
) -> None:
    """Validate a candidate search starting position."""

    if type(index) is not int:
        raise TypeError(
            f"{name} must be an integer."
        )

    if not 0 <= index <= sequence_length:
        raise ValueError(
            f"{name} is outside the sequence."
        )


def classify_segmentation_group(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
) -> CandidateOperation | None:
    """Classify a minimal exact segmentation group.

    Return None when the group is not a valid exact
    segmentation candidate.

    Invalid word token inputs raise an exception.

    Groups with shared internal boundaries are excluded
    because they can be decomposed into smaller groups.
    """

    _validate_words(reference, "reference")
    _validate_words(hypothesis, "hypothesis")

    reference_size = len(reference)
    hypothesis_size = len(hypothesis)

    if reference_size == 0 or hypothesis_size == 0:
        return None

    if reference_size == 1 and hypothesis_size == 1:
        return None

    if "".join(reference) != "".join(hypothesis):
        return None

    boundaries = compare_boundaries(
        reference,
        hypothesis,
    )

    if not boundaries.has_boundary_errors:
        return None

    if boundaries.preserved_boundaries:
        return None

    if reference_size >= 2 and hypothesis_size == 1:
        return "merge"

    if reference_size == 1 and hypothesis_size >= 2:
        return "split"

    return "redistribute"


@dataclass(frozen=True, slots=True)
class SegmentationCandidate:
    """A possible exact segmentation alignment transition.

    Start indices are inclusive.

    End indices are exclusive, following Python slicing
    conventions.

    Boundary positions are relative to the beginning
    of the candidate group.
    """

    reference: tuple[str, ...]
    hypothesis: tuple[str, ...]
    operation: CandidateOperation
    reference_start: int
    hypothesis_start: int
    boundary_analysis: BoundaryAnalysis

    def __post_init__(self) -> None:
        expected_operation = classify_segmentation_group(
            self.reference,
            self.hypothesis,
        )

        if expected_operation is None:
            raise ValueError(
                "Invalid exact segmentation candidate."
            )

        if self.operation != expected_operation:
            raise ValueError(
                "Candidate operation does not match "
                "the word groups."
            )

        for name in (
            "reference_start",
            "hypothesis_start",
        ):
            value = getattr(self, name)

            if type(value) is not int:
                raise TypeError(
                    f"{name} must be an integer."
                )

            if value < 0:
                raise ValueError(
                    f"{name} cannot be negative."
                )

        if not isinstance(
            self.boundary_analysis,
            BoundaryAnalysis,
        ):
            raise TypeError(
                "boundary_analysis must be "
                "a BoundaryAnalysis instance."
            )

        expected_boundaries = compare_boundaries(
            self.reference,
            self.hypothesis,
        )

        if self.boundary_analysis != expected_boundaries:
            raise ValueError(
                "Candidate boundary analysis does not "
                "match the word groups."
            )

    @property
    def reference_size(self) -> int:
        return len(self.reference)

    @property
    def hypothesis_size(self) -> int:
        return len(self.hypothesis)

    @property
    def reference_end(self) -> int:
        return (
            self.reference_start
            + self.reference_size
        )

    @property
    def hypothesis_end(self) -> int:
        return (
            self.hypothesis_start
            + self.hypothesis_size
        )

    @property
    def reference_indices(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.reference_start,
                self.reference_end,
            )
        )

    @property
    def hypothesis_indices(self) -> tuple[int, ...]:
        return tuple(
            range(
                self.hypothesis_start,
                self.hypothesis_end,
            )
        )

    @property
    def total_boundary_errors(self) -> int:
        return self.boundary_analysis.total_boundary_errors

    @property
    def concatenated_text(self) -> str:
        return "".join(self.reference)


def _find_segmentation_candidates_validated(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    reference_start: int,
    hypothesis_start: int,
    max_group_size: int,
) -> tuple[SegmentationCandidate, ...]:
    """Discover a minimal exact candidate from validated inputs.

    Only the first shared cumulative character endpoint can
    produce a minimal exact segmentation candidate.

    Complete sequence validation is deliberately omitted.
    """
    reference_limit = min(
        max_group_size,
        len(reference) - reference_start,
    )

    hypothesis_limit = min(
        max_group_size,
        len(hypothesis) - hypothesis_start,
    )

    if reference_limit == 0 or hypothesis_limit == 0:
        return ()

    reference_size = 1
    hypothesis_size = 1

    reference_length = len(
        reference[reference_start]
    )

    hypothesis_length = len(
        hypothesis[hypothesis_start]
    )

    while True:
        if reference_length == hypothesis_length:
            reference_group = reference[
                reference_start:
                reference_start + reference_size
            ]

            hypothesis_group = hypothesis[
                hypothesis_start:
                hypothesis_start + hypothesis_size
            ]

            operation = classify_segmentation_group(
                reference_group,
                hypothesis_group,
            )

            if operation is None:
                return ()

            return (
                SegmentationCandidate(
                    reference=reference_group,
                    hypothesis=hypothesis_group,
                    operation=operation,
                    reference_start=reference_start,
                    hypothesis_start=hypothesis_start,
                    boundary_analysis=compare_boundaries(
                        reference_group,
                        hypothesis_group,
                    ),
                ),
            )

        if reference_length < hypothesis_length:
            if reference_size == reference_limit:
                return ()

            reference_length += len(
                reference[
                    reference_start + reference_size
                ]
            )

            reference_size += 1

        else:
            if hypothesis_size == hypothesis_limit:
                return ()

            hypothesis_length += len(
                hypothesis[
                    hypothesis_start + hypothesis_size
                ]
            )

            hypothesis_size += 1


def find_segmentation_candidates(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    reference_start: int,
    hypothesis_start: int,
    max_group_size: int = 4,
) -> tuple[SegmentationCandidate, ...]:
    """Discover minimal exact segmentation candidates.

    Inputs are validated before candidate discovery.

    At most one minimal exact candidate can exist at a
    particular pair of starting positions.
    """
    _validate_words(reference, "reference")
    _validate_words(hypothesis, "hypothesis")

    _validate_max_group_size(max_group_size)

    _validate_start_index(
        reference_start,
        len(reference),
        "reference_start",
    )

    _validate_start_index(
        hypothesis_start,
        len(hypothesis),
        "hypothesis_start",
    )

    return _find_segmentation_candidates_validated(
        reference,
        hypothesis,
        reference_start=reference_start,
        hypothesis_start=hypothesis_start,
        max_group_size=max_group_size,
    )
