from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from voxis.audio import json_time
from voxis.diarization_types import DiarizeSpan, Turn

WORD_ASSIGNMENT_METHOD = "largest_overlap_v2"


@dataclass(frozen=True)
class AssignedWord:
    text: str
    start: float
    end: float
    speaker: str
    coverage_seconds: float
    coverage_ratio: float
    assignment_reason: str
    overlaps: dict[str, float]
    # Whether the ASR text had whitespace before this word; None for words without that information.
    space_before: bool | None = None


def assign_words_by_largest_overlap(words: list[dict[str, Any]], spans: list[DiarizeSpan]) -> list[AssignedWord]:
    if not words or not spans:
        return []
    index = _SpanIndex(spans)
    assigned: list[AssignedWord] = []
    for row in words:
        text = str(row.get("text", "")).strip()
        start = float(row["start"])
        end = float(row["end"])
        if not text or end < start:
            continue
        overlaps = _speaker_overlaps(start, end, index.overlapping(start, end))
        if overlaps:
            speaker, coverage_seconds = max(overlaps.items(), key=lambda item: (item[1], item[0]))
            assignment_reason = "largest_overlap"
        else:
            # Zero-length words are real ASR words whose aligner timestamps collapsed onto a neighbour's
            # (common for short words and numbers); they go to the span containing that instant.
            nearest = _nearest_span(start, end, index.near((start + end) / 2.0))
            speaker = nearest.speaker
            coverage_seconds = 0.0
            assignment_reason = "nearest_span_zero_length" if end == start else "nearest_span_no_overlap"
        assigned.append(
            AssignedWord(
                text=text,
                start=start,
                end=end,
                speaker=speaker,
                coverage_seconds=coverage_seconds,
                coverage_ratio=coverage_seconds / max(0.001, end - start),
                assignment_reason=assignment_reason,
                overlaps=overlaps,
                space_before=row.get("space_before"),
            )
        )
    return assigned


def turns_from_assigned_words(words: list[AssignedWord]) -> list[Turn]:
    turns: list[Turn] = []
    current: Turn | None = None
    for word in words:
        if current is None or word.speaker != current.speaker:
            if current is not None:
                turns.append(current)
            current = Turn(speaker=word.speaker, start=word.start, end=word.end, text=word.text)
        else:
            separator = _word_separator(current.text, word)
            current = Turn(
                speaker=current.speaker,
                start=current.start,
                end=word.end,
                text=current.text + separator + word.text,
            )
    if current is not None:
        turns.append(current)
    return turns


def assigned_words_payload(words: list[AssignedWord]) -> list[dict[str, Any]]:
    return [
        {
            "text": word.text,
            "start": json_time(word.start),
            "end": json_time(word.end),
            "speaker": word.speaker,
            "coverage_seconds": json_time(word.coverage_seconds),
            "coverage_ratio": round(word.coverage_ratio, 4),
            "assignment_reason": word.assignment_reason,
            "overlaps": {speaker: json_time(value) for speaker, value in sorted(word.overlaps.items())},
            "space_before": word.space_before,
        }
        for word in words
    ]


class _SpanIndex:
    """Spans sorted by (start, end, speaker), cut down to the run of them a word can touch.

    Each lookup returns a contiguous slice of the sorted spans, so the per-word helpers see candidates in the same
    order as a scan over every span and return the same result: every span left out provably starts too late or
    ends too early to change it. A long podcast has ~100k words and ~10k spans, where scanning all spans per word
    took two minutes.
    """

    # Widens the nearest-span window so rounding in the distance arithmetic cannot drop a tied span.
    NEAR_MARGIN_SECONDS = 1e-6

    def __init__(self, spans: list[DiarizeSpan]) -> None:
        self.spans = sorted(spans, key=lambda span: (span.start, span.end, span.speaker))
        self.starts = [span.start for span in self.spans]
        # Running maximum of span ends: nondecreasing, so it can be bisected even though the ends are not.
        self.max_ends = list(accumulate((span.end for span in self.spans), max))

    def overlapping(self, start: float, end: float) -> list[DiarizeSpan]:
        # Spans before `first` end at or before `start`; spans from `stop` on start at or after `end`.
        first = bisect_right(self.max_ends, start)
        stop = bisect_left(self.starts, end)
        return self.spans[first:stop]

    def near(self, point: float) -> list[DiarizeSpan]:
        # The spans either side of `point` bound the nearest distance; nothing farther than that bound can win.
        after = bisect_right(self.starts, point)
        bound = min(_distance(point, self.spans[i]) for i in (after - 1, after) if 0 <= i < len(self.spans))
        bound += self.NEAR_MARGIN_SECONDS
        first = bisect_left(self.max_ends, point - bound)
        stop = bisect_right(self.starts, point + bound)
        return self.spans[first:stop]


def _distance(point: float, span: DiarizeSpan) -> float:
    return 0.0 if span.start <= point <= span.end else min(abs(point - span.start), abs(point - span.end))


def _speaker_overlaps(start: float, end: float, spans: list[DiarizeSpan]) -> dict[str, float]:
    overlaps: dict[str, float] = {}
    for span in spans:
        overlap = _overlap(start, end, span.start, span.end)
        if overlap > 0.0:
            overlaps[span.speaker] = overlaps.get(span.speaker, 0.0) + overlap
    return overlaps


def _nearest_span(start: float, end: float, spans: list[DiarizeSpan]) -> DiarizeSpan:
    midpoint = (start + end) / 2.0
    return min(spans, key=lambda span: (_distance(midpoint, span), span.start))


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _word_separator(previous_text: str, word: AssignedWord) -> str:
    if word.space_before is not None:
        return " " if word.space_before else ""
    return " " if _needs_space(previous_text, word.text) else ""


def _needs_space(left: str, right: str) -> bool:
    return bool(
        left and right and left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum()
    )
