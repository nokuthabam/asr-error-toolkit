"""Structured data models for linguistic error analysis."""

from dataclasses import dataclass
from typing import Generic, TypeVar

from .normalisation import NormalisationProfile
from .sequence_alignment import AlignmentStep


Token = TypeVar("Token")



from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .segmentation_types import SegmentationAnalysis


@dataclass(frozen=True, slots=True)
class ErrorCounts:
    """Edit-operation counts for a sequence of linguistic units."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0

    def __post_init__(self) -> None:
        """Validate that all counts are non-negative integers."""

        for name in (
            "substitutions",
            "deletions",
            "insertions",
            "hits",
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

    @property
    def total_errors(self) -> int:
        """Return the total number of edit errors."""

        return (
            self.substitutions
            + self.deletions
            + self.insertions
        )

    @property
    def reference_units(self) -> int:
        """Return the number of reference tokens."""

        return (
            self.hits
            + self.substitutions
            + self.deletions
        )

    @property
    def hypothesis_units(self) -> int:
        """Return the number of hypothesis tokens."""

        return (
            self.hits
            + self.substitutions
            + self.insertions
        )

    @property
    def error_rate(self) -> float | None:
        """Return the reference-normalised error rate."""

        if self.reference_units == 0:
            return None

        return self.total_errors / self.reference_units


@dataclass(frozen=True, slots=True)
class SequenceAnalysis(Generic[Token]):
    """Analysis of an arbitrary sequence of linguistic tokens."""

    reference: tuple[Token, ...]
    hypothesis: tuple[Token, ...]
    alignment: tuple[AlignmentStep[Token], ...]
    counts: ErrorCounts

    @property
    def error_rate(self) -> float | None:
        """Return the error rate for the analysed sequence."""

        return self.counts.error_rate


@dataclass(frozen=True, slots=True)
class WordAnalysis:
    """An aligned word pair with nested character analysis."""

    word_alignment: AlignmentStep[str]
    character_analysis: SequenceAnalysis[str]

    @property
    def reference(self) -> str | None:
        """Return the aligned reference word."""

        return self.word_alignment.reference

    @property
    def hypothesis(self) -> str | None:
        """Return the aligned hypothesis word."""

        return self.word_alignment.hypothesis

    @property
    def cer(self) -> float | None:
        """Return the character error rate within the word pair."""

        return self.character_analysis.error_rate


@dataclass(frozen=True, slots=True)
class TranscriptAnalysis:
    """Complete word and character analysis of an utterance."""

    reference_raw: str
    hypothesis_raw: str

    reference: str
    hypothesis: str

    profile: NormalisationProfile

    standard_word_counts: ErrorCounts
    standard_character_counts: ErrorCounts
    standard_character_no_spaces_counts: ErrorCounts

    word_analysis: SequenceAnalysis[str]
    character_analysis: SequenceAnalysis[str]
    character_no_spaces_analysis: SequenceAnalysis[str]

    word_details: tuple[WordAnalysis, ...]
    segmentation: "SegmentationAnalysis | None" = None

    @property
    def wer(self) -> float | None:
        """Return the standard word error rate."""

        return self.standard_word_counts.error_rate

    @property
    def cer(self) -> float | None:
        """Return the standard character error rate."""

        return self.standard_character_counts.error_rate

    @property
    def cer_no_spaces(self) -> float | None:
        """Return the standard CER excluding spaces."""

        return self.standard_character_no_spaces_counts.error_rate
