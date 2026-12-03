"""Internal engine for segmentation-aware alignment.

Transition generation, path optimisation and reconstruction
are separated from detailed linguistic result construction.
"""

from dataclasses import dataclass

from .segmentation_candidates import (
    _find_segmentation_candidates_validated,
)

from .segmentation_costs import (
    AlignmentCost,
    calculate_transition_cost,
    transition_priority,
)

from .segmentation_types import (
    SegmentationOperation,
)


@dataclass(frozen=True, slots=True)
class _AlignmentTransition:
    """A valid outgoing transition from an alignment state.

    Instances are constructed internally from validated
    word sequences.
    """

    reference: tuple[str, ...]
    hypothesis: tuple[str, ...]
    operation: SegmentationOperation
    reference_start: int
    hypothesis_start: int
    cost: AlignmentCost

    @property
    def reference_size(self) -> int:
        """Number of reference words consumed."""
        return len(self.reference)

    @property
    def hypothesis_size(self) -> int:
        """Number of hypothesis words consumed."""
        return len(self.hypothesis)

    @property
    def reference_end(self) -> int:
        """Exclusive ending reference position."""
        return self.reference_start + self.reference_size

    @property
    def hypothesis_end(self) -> int:
        """Exclusive ending hypothesis position."""
        return self.hypothesis_start + self.hypothesis_size

    @property
    def priority(self) -> int:
        """Deterministic preference among equal-cost paths."""
        return transition_priority(self.operation)


def _make_transition(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    operation: SegmentationOperation,
    reference_start: int,
    hypothesis_start: int,
) -> _AlignmentTransition:
    """Construct a transition with its hybrid cost."""

    return _AlignmentTransition(
        reference=reference,
        hypothesis=hypothesis,
        operation=operation,
        reference_start=reference_start,
        hypothesis_start=hypothesis_start,
        cost=calculate_transition_cost(
            reference,
            hypothesis,
            operation,
        ),
    )


def _generate_transitions(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    reference_start: int,
    hypothesis_start: int,
    max_group_size: int,
) -> tuple[_AlignmentTransition, ...]:
    """Generate all valid outgoing transitions.

    Complete input sequences, starting positions and group
    limits must already have been validated.

    Returned transitions are ordered by deterministic
    operation priority, not by their individual costs.
    """

    transitions: list[_AlignmentTransition] = []

    reference_available = (
        reference_start < len(reference)
    )

    hypothesis_available = (
        hypothesis_start < len(hypothesis)
    )

    if reference_available and hypothesis_available:
        reference_word = reference[
            reference_start:
            reference_start + 1
        ]

        hypothesis_word = hypothesis[
            hypothesis_start:
            hypothesis_start + 1
        ]

        operation: SegmentationOperation = (
            "equal"
            if reference_word == hypothesis_word
            else "substitute"
        )

        transitions.append(
            _make_transition(
                reference_word,
                hypothesis_word,
                operation,
                reference_start,
                hypothesis_start,
            )
        )

        if max_group_size > 1:
            candidates = (
                _find_segmentation_candidates_validated(
                    reference,
                    hypothesis,
                    reference_start=reference_start,
                    hypothesis_start=hypothesis_start,
                    max_group_size=max_group_size,
                )
            )

            for candidate in candidates:
                transitions.append(
                    _make_transition(
                        candidate.reference,
                        candidate.hypothesis,
                        candidate.operation,
                        reference_start,
                        hypothesis_start,
                    )
                )

    if reference_available:
        transitions.append(
            _make_transition(
                reference[
                    reference_start:
                    reference_start + 1
                ],
                (),
                "delete",
                reference_start,
                hypothesis_start,
            )
        )

    if hypothesis_available:
        transitions.append(
            _make_transition(
                (),
                hypothesis[
                    hypothesis_start:
                    hypothesis_start + 1
                ],
                "insert",
                reference_start,
                hypothesis_start,
            )
        )

    return tuple(
        sorted(
            transitions,
            key=lambda transition: transition.priority,
        )
    )


# =========================================================
# Suffix-cost dynamic programming
# =========================================================


from .segmentation_costs import ZERO_COST

from .segmentation_types import (
    _validate_words,
    _validate_max_group_size,
)


_CostMatrix = tuple[tuple[AlignmentCost, ...], ...]


def _build_suffix_cost_matrix(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    max_group_size: int = 4,
) -> _CostMatrix:
    """Calculate minimum remaining alignment costs.

    Each matrix entry represents the globally minimum
    hybrid cost from its corresponding state to the
    terminal state.

    The matrix is populated in reverse topological order.
    Detailed character alignments are not constructed.
    """

    _validate_words(reference, "reference")
    _validate_words(hypothesis, "hypothesis")

    _validate_max_group_size(max_group_size)

    reference_length = len(reference)
    hypothesis_length = len(hypothesis)

    matrix: list[list[AlignmentCost | None]] = [
        [None] * (hypothesis_length + 1)
        for _ in range(reference_length + 1)
    ]

    matrix[reference_length][hypothesis_length] = (
        ZERO_COST
    )

    for i in range(reference_length, -1, -1):
        for j in range(hypothesis_length, -1, -1):

            if (
                i == reference_length
                and j == hypothesis_length
            ):
                continue

            transitions = _generate_transitions(
                reference,
                hypothesis,
                reference_start=i,
                hypothesis_start=j,
                max_group_size=max_group_size,
            )

            best_cost: AlignmentCost | None = None

            for transition in transitions:
                remaining_cost = matrix[
                    transition.reference_end
                ][
                    transition.hypothesis_end
                ]

                if remaining_cost is None:
                    raise RuntimeError(
                        "Transition destination has not "
                        "been calculated."
                    )

                total_cost = (
                    transition.cost + remaining_cost
                )

                if (
                    best_cost is None
                    or total_cost < best_cost
                ):
                    best_cost = total_cost

            if best_cost is None:
                raise RuntimeError(
                    "Nonterminal alignment state has "
                    "no valid outgoing transitions."
                )

            matrix[i][j] = best_cost

    completed_rows: list[
        tuple[AlignmentCost, ...]
    ] = []

    for row in matrix:
        completed_row: list[AlignmentCost] = []

        for cost in row:
            if cost is None:
                raise RuntimeError(
                    "Suffix-cost matrix contains an "
                    "uncomputed state."
                )

            completed_row.append(cost)

        completed_rows.append(
            tuple(completed_row)
        )

    return tuple(completed_rows)


# =========================================================
# Deterministic optimal path reconstruction
# =========================================================


@dataclass(frozen=True, slots=True)
class _OptimalAlignment:
    """Lightweight result of optimal path selection."""

    transitions: tuple[_AlignmentTransition, ...]
    cost: AlignmentCost
    has_multiple_optimal_alignments: bool

    @property
    def operations(self) -> tuple[SegmentationOperation, ...]:
        """Operations in forward alignment order."""

        return tuple(
            transition.operation
            for transition in self.transitions
        )


def _reconstruct_optimal_path(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    matrix: _CostMatrix,
    *,
    max_group_size: int,
) -> tuple[_AlignmentTransition, ...]:
    """Recover a deterministic globally optimal path.

    Inputs must already be validated. The supplied matrix
    must correspond to the same sequences and group limit.

    Operation priority applies only among transitions
    preserving the globally optimal suffix cost.
    """

    reference_length = len(reference)
    hypothesis_length = len(hypothesis)

    i = 0
    j = 0

    selected: list[_AlignmentTransition] = []
    accumulated_cost = ZERO_COST

    while (
        i < reference_length
        or j < hypothesis_length
    ):
        current_cost = matrix[i][j]

        transitions = _generate_transitions(
            reference,
            hypothesis,
            reference_start=i,
            hypothesis_start=j,
            max_group_size=max_group_size,
        )

        chosen: _AlignmentTransition | None = None

        for transition in transitions:
            remaining_cost = matrix[
                transition.reference_end
            ][
                transition.hypothesis_end
            ]

            if (
                transition.cost + remaining_cost
                == current_cost
            ):
                chosen = transition
                break

        if chosen is None:
            raise RuntimeError(
                "No optimal successor found during "
                "alignment reconstruction."
            )

        selected.append(chosen)

        accumulated_cost = (
            accumulated_cost + chosen.cost
        )

        i = chosen.reference_end
        j = chosen.hypothesis_end

    if accumulated_cost != matrix[0][0]:
        raise RuntimeError(
            "Reconstructed alignment cost does not "
            "match the optimal suffix cost."
        )

    return tuple(selected)



_PathCountMatrix = tuple[tuple[int, ...], ...]


def _build_optimal_path_count_matrix(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    matrix: _CostMatrix,
    *,
    max_group_size: int,
) -> _PathCountMatrix:
    """Count optimal continuations, saturating at two.

    A count of one represents a unique optimal path.
    A count of two represents multiple optimal paths.

    Inputs must already be validated, and the supplied
    cost matrix must correspond to the same sequences
    and maximum group size.
    """

    n = len(reference)
    m = len(hypothesis)

    counts = [
        [0] * (m + 1)
        for _ in range(n + 1)
    ]

    counts[n][m] = 1

    for i in range(n, -1, -1):
        for j in range(m, -1, -1):

            if i == n and j == m:
                continue

            current_cost = matrix[i][j]
            total_paths = 0

            transitions = _generate_transitions(
                reference,
                hypothesis,
                reference_start=i,
                hypothesis_start=j,
                max_group_size=max_group_size,
            )

            for transition in transitions:

                next_i = transition.reference_end
                next_j = transition.hypothesis_end

                if (
                    transition.cost
                    + matrix[next_i][next_j]
                    != current_cost
                ):
                    continue

                successor_count = counts[next_i][next_j]

                if successor_count == 0:
                    raise RuntimeError(
                        "Optimal successor has no "
                        "valid continuation."
                    )

                total_paths = min(
                    2,
                    total_paths + successor_count,
                )

            if total_paths == 0:
                raise RuntimeError(
                    "No optimal continuation found "
                    "during ambiguity calculation."
                )

            counts[i][j] = total_paths

    return tuple(
        tuple(row)
        for row in counts
    )



def _build_combined_matrices(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    max_group_size: int = 4,
) -> tuple[_CostMatrix, _PathCountMatrix]:
    """Calculate suffix costs and optimal-path counts together.

    Each state's outgoing transitions are generated once.

    Path counts saturate at two, distinguishing unique
    optimal continuations from multiple continuations.
    """

    _validate_words(reference, "reference")
    _validate_words(hypothesis, "hypothesis")
    _validate_max_group_size(max_group_size)

    n = len(reference)
    m = len(hypothesis)

    costs = [
        [ZERO_COST] * (m + 1)
        for _ in range(n + 1)
    ]

    counts = [
        [0] * (m + 1)
        for _ in range(n + 1)
    ]

    costs[n][m] = ZERO_COST
    counts[n][m] = 1

    for i in range(n, -1, -1):
        for j in range(m, -1, -1):

            if i == n and j == m:
                continue

            best_cost: AlignmentCost | None = None
            best_count = 0

            transitions = _generate_transitions(
                reference,
                hypothesis,
                reference_start=i,
                hypothesis_start=j,
                max_group_size=max_group_size,
            )

            for transition in transitions:

                next_i = transition.reference_end
                next_j = transition.hypothesis_end

                candidate_cost = (
                    transition.cost
                    + costs[next_i][next_j]
                )

                successor_count = counts[next_i][next_j]

                if successor_count == 0:
                    raise RuntimeError(
                        "Successor state has no "
                        "valid continuation."
                    )

                if (
                    best_cost is None
                    or candidate_cost < best_cost
                ):
                    best_cost = candidate_cost
                    best_count = successor_count

                elif candidate_cost == best_cost:
                    best_count = min(
                        2,
                        best_count + successor_count,
                    )

            if best_cost is None or best_count == 0:
                raise RuntimeError(
                    "No valid continuation found "
                    "during combined matrix calculation."
                )

            costs[i][j] = best_cost
            counts[i][j] = best_count

    return (
        tuple(tuple(row) for row in costs),
        tuple(tuple(row) for row in counts),
    )


def _find_optimal_alignment(
    reference: tuple[str, ...],
    hypothesis: tuple[str, ...],
    *,
    max_group_size: int = 4,
) -> _OptimalAlignment:
    """Find a deterministic optimal segmentation alignment.

    Complete input validation occurs during combined matrix
    construction.
    """

    matrix, path_counts = _build_combined_matrices(
        reference,
        hypothesis,
        max_group_size=max_group_size,
    )

    transitions = _reconstruct_optimal_path(
        reference,
        hypothesis,
        matrix,
        max_group_size=max_group_size,
    )

    return _OptimalAlignment(
        transitions=transitions,
        cost=matrix[0][0],
        has_multiple_optimal_alignments=(
            path_counts[0][0] == 2
        ),
    )


# =========================================================
# Detailed group-level analysis
# =========================================================


from .analysis import analyse_characters
from .segmentation_boundaries import compare_boundaries
from .segmentation_types import SegmentationAlignmentStep


def _build_detailed_step(
    transition: _AlignmentTransition,
) -> SegmentationAlignmentStep:
    """Construct detailed analysis for a selected transition.

    Character alignment excludes word boundaries.

    Boundary analysis is defined only when concatenated
    reference and hypothesis character sequences match.
    """

    reference_text = "".join(
        transition.reference
    )

    hypothesis_text = "".join(
        transition.hypothesis
    )

    character_analysis = analyse_characters(
        reference_text,
        hypothesis_text,
        include_spaces=False,
    )

    if reference_text == hypothesis_text:
        boundary_analysis = compare_boundaries(
            transition.reference,
            transition.hypothesis,
        )

    else:
        boundary_analysis = None

    if (
        character_analysis.counts.total_errors
        != transition.cost.character_edits
    ):
        raise RuntimeError(
            "Detailed character alignment does not "
            "match the selected transition cost."
        )

    boundary_errors = (
        boundary_analysis.total_boundary_errors
        if boundary_analysis is not None
        else 0
    )

    if (
        boundary_errors
        != transition.cost.boundary_errors
    ):
        raise RuntimeError(
            "Detailed boundary analysis does not "
            "match the selected transition cost."
        )

    return SegmentationAlignmentStep(
        reference=transition.reference,
        hypothesis=transition.hypothesis,
        operation=transition.operation,
        reference_indices=tuple(
            range(
                transition.reference_start,
                transition.reference_end,
            )
        ),
        hypothesis_indices=tuple(
            range(
                transition.hypothesis_start,
                transition.hypothesis_end,
            )
        ),
        boundary_analysis=boundary_analysis,
        character_analysis=character_analysis,
    )


def _build_detailed_alignment(
    alignment: _OptimalAlignment,
) -> tuple[SegmentationAlignmentStep, ...]:
    """Construct detailed analysis for the selected path."""

    steps = tuple(
        _build_detailed_step(transition)
        for transition in alignment.transitions
    )

    character_errors = sum(
        step.character_analysis.counts.total_errors
        for step in steps
    )

    if character_errors != alignment.cost.character_edits:
        raise RuntimeError(
            "Detailed alignment character errors do not "
            "match the optimal alignment cost."
        )

    boundary_errors = sum(
        step.boundary_analysis.total_boundary_errors
        for step in steps
        if step.boundary_analysis is not None
    )

    if boundary_errors != alignment.cost.boundary_errors:
        raise RuntimeError(
            "Detailed alignment boundary errors do not "
            "match the optimal alignment cost."
        )

    return steps
