"""Generic token-level Levenshtein alignment."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar


Token = TypeVar("Token")

Operation = Literal[
    "equal",
    "substitute",
    "delete",
    "insert",
]


@dataclass(frozen=True, slots=True)
class AlignmentStep(Generic[Token]):
    """A single alignment operation between two token sequences."""

    reference: Token | None
    hypothesis: Token | None
    operation: Operation
    reference_index: int | None
    hypothesis_index: int | None


def align_sequences(
    reference: Sequence[Token],
    hypothesis: Sequence[Token],
) -> list[AlignmentStep[Token]]:
    """
    Compute a minimum-cost Levenshtein alignment.

    Tokens are compared using equality without modification.
    Normalisation and tokenisation are the responsibility
    of the calling code.

    Matches have zero cost. Substitutions, deletions and
    insertions each have unit cost.

    When multiple optimal alignments exist, traceback
    prioritises diagonal operations, followed by deletions
    and then insertions.

    Empty sequences are supported.

    Time complexity: O(n * m).
    Space complexity: O(n * m).
    """

    if any(token is None for token in reference):
        raise ValueError("Reference tokens cannot be None.")

    if any(token is None for token in hypothesis):
        raise ValueError("Hypothesis tokens cannot be None.")

    n = len(reference)
    m = len(hypothesis)

    matrix = [
        [0] * (m + 1)
        for _ in range(n + 1)
    ]

    for i in range(n + 1):
        matrix[i][0] = i

    for j in range(m + 1):
        matrix[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):

            substitution_cost = (
                0
                if reference[i - 1] == hypothesis[j - 1]
                else 1
            )

            matrix[i][j] = min(
                matrix[i - 1][j] + 1,
                matrix[i][j - 1] + 1,
                matrix[i - 1][j - 1] + substitution_cost,
            )

    alignment: list[AlignmentStep[Token]] = []

    i = n
    j = m

    while i > 0 or j > 0:

        if i > 0 and j > 0:

            ref_token = reference[i - 1]
            hyp_token = hypothesis[j - 1]

            cost = 0 if ref_token == hyp_token else 1

            if matrix[i][j] == matrix[i - 1][j - 1] + cost:

                operation: Operation = (
                    "equal" if cost == 0 else "substitute"
                )

                alignment.append(
                    AlignmentStep(
                        reference=ref_token,
                        hypothesis=hyp_token,
                        operation=operation,
                        reference_index=i - 1,
                        hypothesis_index=j - 1,
                    )
                )

                i -= 1
                j -= 1
                continue

        if i > 0 and matrix[i][j] == matrix[i - 1][j] + 1:

            alignment.append(
                AlignmentStep(
                    reference=reference[i - 1],
                    hypothesis=None,
                    operation="delete",
                    reference_index=i - 1,
                    hypothesis_index=None,
                )
            )

            i -= 1
            continue

        if j > 0 and matrix[i][j] == matrix[i][j - 1] + 1:

            alignment.append(
                AlignmentStep(
                    reference=None,
                    hypothesis=hypothesis[j - 1],
                    operation="insert",
                    reference_index=None,
                    hypothesis_index=j - 1,
                )
            )

            j -= 1
            continue

        raise RuntimeError("Unable to reconstruct alignment.")

    alignment.reverse()

    return alignment
