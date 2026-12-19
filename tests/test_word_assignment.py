from __future__ import annotations

import random
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest

from voxis import word_assignment
from voxis.word_assignment import (
    AssignedWord,
    assign_words_by_largest_overlap,
    turns_from_assigned_words,
)
from voxis.diarization_types import DiarizeSpan


def test_assign_words_by_largest_overlap_uses_full_word_interval() -> None:
    words = [{"text": "boundary", "start": 0.0, "end": 1.0}]
    spans = [
        DiarizeSpan(start=0.0, end=0.49, speaker="SPEAKER_00"),
        DiarizeSpan(start=0.49, end=0.52, speaker="SPEAKER_01"),
    ]

    assigned = assign_words_by_largest_overlap(words, spans)

    assert assigned[0].speaker == "SPEAKER_00"
    assert assigned[0].coverage_seconds == 0.49
    assert {speaker: round(value, 2) for speaker, value in assigned[0].overlaps.items()} == {
        "SPEAKER_00": 0.49,
        "SPEAKER_01": 0.03,
    }


def test_assign_words_by_largest_overlap_keeps_zero_length_words() -> None:
    # Aligner output from a real run: "40" collapsed to a zero-length timestamp.
    words = [
        {"text": "lost", "start": 4002.0, "end": 4002.48},
        {"text": "about", "start": 4002.48, "end": 4002.72},
        {"text": "40", "start": 4002.72, "end": 4002.72},
        {"text": "of", "start": 4003.12, "end": 4003.28},
    ]
    spans = [
        DiarizeSpan(start=3990.0, end=4002.6, speaker="SPEAKER_00"),
        DiarizeSpan(start=4002.6, end=4010.0, speaker="SPEAKER_01"),
    ]

    assigned = assign_words_by_largest_overlap(words, spans)

    assert [word.text for word in assigned] == ["lost", "about", "40", "of"]
    assert assigned[2].speaker == "SPEAKER_01"
    assert assigned[2].assignment_reason == "nearest_span_zero_length"
    assert assigned[2].coverage_ratio == 0.0


def test_assign_words_by_largest_overlap_skips_inverted_words() -> None:
    words = [{"text": "bad", "start": 2.0, "end": 1.0}]

    assert assign_words_by_largest_overlap(words, [DiarizeSpan(start=0.0, end=3.0, speaker="SPEAKER_00")]) == []


def test_turns_from_assigned_words_uses_asr_spacing() -> None:
    words = [
        replace(_word("value.", 0.0, 0.2, "SPEAKER_00", {"SPEAKER_00": 0.2}), space_before=None),
        replace(_word("And", 0.2, 0.4, "SPEAKER_00", {"SPEAKER_00": 0.2}), space_before=True),
        replace(_word("60-", 0.4, 0.6, "SPEAKER_00", {"SPEAKER_00": 0.2}), space_before=True),
        replace(_word("70%", 0.6, 0.8, "SPEAKER_00", {"SPEAKER_00": 0.2}), space_before=False),
    ]

    assert turns_from_assigned_words(words)[0].text == "value. And 60-70%"


def test_turns_from_assigned_words_joins_chinese_without_spaces() -> None:
    words = [
        _word("我", 0.0, 0.1, "SPEAKER_00", {"SPEAKER_00": 0.1}),
        _word("们", 0.1, 0.2, "SPEAKER_00", {"SPEAKER_00": 0.1}),
        _word("go", 0.2, 0.4, "SPEAKER_01", {"SPEAKER_01": 0.2}),
        _word("now", 0.4, 0.7, "SPEAKER_01", {"SPEAKER_01": 0.3}),
    ]

    turns = turns_from_assigned_words(words)

    assert turns[0].text == "我们"
    assert turns[1].text == "go now"


def _word(text: str, start: float, end: float, speaker: str, overlaps: dict[str, float]) -> AssignedWord:
    coverage = overlaps.get(speaker, 0.0)
    return AssignedWord(
        text=text,
        start=start,
        end=end,
        speaker=speaker,
        coverage_seconds=coverage,
        coverage_ratio=coverage / max(0.001, end - start),
        assignment_reason="test",
        overlaps=overlaps,
    )


def _assign_by_scanning_every_span(words: list[dict[str, Any]], spans: list[DiarizeSpan]) -> list[AssignedWord]:
    """The assignment as it was before the span index: every word checked against every span."""
    with patch.object(word_assignment, "_SpanIndex", _ScanEverySpan):
        return assign_words_by_largest_overlap(words, spans)


class _ScanEverySpan:
    def __init__(self, spans: list[DiarizeSpan]) -> None:
        self.spans = sorted(spans, key=lambda span: (span.start, span.end, span.speaker))

    def overlapping(self, start: float, end: float) -> list[DiarizeSpan]:
        return self.spans

    def near(self, point: float) -> list[DiarizeSpan]:
        return self.spans


@pytest.mark.parametrize("seed", range(40))
def test_span_index_assigns_exactly_like_scanning_every_span(seed: int) -> None:
    rng = random.Random(seed)
    grid = rng.choice([0.01, 0.08, 0.5])  # coarse grids make tied distances and touching edges common
    spans = []
    for _ in range(rng.randint(1, 40)):
        start = round(rng.uniform(0, 60) / grid) * grid
        # Mostly short turns, some long ones that reach over many others.
        length = round(rng.choice([rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(5, 40)]) / grid) * grid
        spans.append(DiarizeSpan(start=start, end=start + length, speaker=f"SPEAKER_0{rng.randint(0, 3)}"))
    words = []
    for _ in range(300):
        start = round(rng.uniform(-5, 110) / grid) * grid
        end = start + rng.choice([0.0, 0.0, grid, round(rng.uniform(0, 2) / grid) * grid])
        words.append({"text": "w", "start": start, "end": end})

    indexed = assign_words_by_largest_overlap(words, spans)

    expected = _assign_by_scanning_every_span(words, spans)
    assert indexed == expected
    assert [list(word.overlaps.items()) for word in indexed] == [list(word.overlaps.items()) for word in expected]
