from __future__ import annotations

import threading

import numpy as np
import pytest

from voxis import diarize_refine
from voxis.diarize_refine import RefinementCancelled, _make_pieces, _refine_labels, _relabel, refine_speakers
from voxis.diarization_types import DiarizeSpan

DIM = 16


def _voice(index: int, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    base = np.zeros(DIM, np.float32)
    base[index] = 1.0
    if noise:
        base = base + np.random.default_rng(seed).normal(0, noise, DIM).astype(np.float32)
    return base / np.linalg.norm(base)


def _turns(speaker: str, starts: list[float], length: float = 8.0) -> list[DiarizeSpan]:
    return [DiarizeSpan(start=s, end=s + length, speaker=speaker) for s in starts]


def _labels_for(spans: list[DiarizeSpan], voice_of_time) -> list[str]:
    duration = max(span.end for span in spans) + 1
    pieces = _make_pieces(spans, duration)
    embeddings = [voice_of_time(piece) for piece in pieces]
    labels, actions = _refine_labels(pieces, embeddings, duration)
    return _relabel(spans, pieces, labels), actions


def test_one_person_split_across_two_labels_is_merged() -> None:
    # A and B never overlap and have the same voice: one person the local diarizer split in two.
    spans = _turns("A", [0, 20, 40, 60]) + _turns("B", [10, 30, 50, 70])
    relabelled, actions = _labels_for(spans, lambda piece: _voice(0, 0.05, seed=int(piece.start)))

    assert len({span.speaker for span in relabelled}) == 1
    assert actions and actions[0].startswith("merge")


def test_two_people_sharing_one_label_are_split() -> None:
    # Label A holds two clearly different voices, each with far more than 30 s of speech.
    starts = [i * 10.0 for i in range(16)]
    spans = _turns("A", starts)
    relabelled, actions = _labels_for(spans, lambda piece: _voice(0 if piece.start < 80 else 1, 0.05, int(piece.start)))

    first = {span.speaker for span in relabelled if span.start < 80}
    second = {span.speaker for span in relabelled if span.start >= 80}
    assert len(first) == 1 and len(second) == 1 and first != second
    assert actions[0].startswith("split A")


def test_distinct_speakers_are_left_alone() -> None:
    spans = _turns("A", [0, 20, 40, 60]) + _turns("B", [10, 30, 50, 70])
    relabelled, actions = _labels_for(
        spans, lambda piece: _voice(0 if piece.local == "A" else 1, 0.05, int(piece.start))
    )

    assert actions == []
    assert [span.speaker for span in relabelled] == [span.speaker for span in spans]


def test_similar_voices_that_talk_over_each_other_are_not_merged() -> None:
    # Same voice embedding but heavily co-active: not one person, so no merge.
    spans = _turns("A", [0, 20, 40, 60]) + _turns("B", [2, 22, 42, 62])
    _, actions = _labels_for(spans, lambda piece: _voice(0, 0.05, int(piece.start * 10)))

    assert not any(action.startswith("merge") for action in actions)


def test_small_second_voice_is_not_split_off() -> None:
    # Only 16 s of the other voice: below the minimum part size, so the label stays whole.
    starts = [i * 10.0 for i in range(10)]
    spans = _turns("A", starts)
    _, actions = _labels_for(spans, lambda piece: _voice(1 if piece.start >= 80 else 0, 0.05, int(piece.start)))

    assert actions == []


def test_pieces_exclude_overlapped_frames_from_embedding_audio() -> None:
    spans = [DiarizeSpan(0.0, 4.0, "A"), DiarizeSpan(3.0, 6.0, "B")]
    pieces = _make_pieces(spans, 6.0)
    a_piece = next(piece for piece in pieces if piece.local == "A")

    assert a_piece.clean_seconds == pytest.approx(3.0, abs=0.02)
    assert a_piece.clean_frames.max() < 300


def test_refine_speakers_with_no_spans_skips_model() -> None:
    result = refine_speakers([], np.zeros(16_000, np.float32))
    assert result.spans == [] and result.actions == []


def test_refine_speakers_honours_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diarize_refine, "_get_extractor", lambda: object())
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RefinementCancelled):
        refine_speakers([DiarizeSpan(0.0, 4.0, "A")], np.zeros(16_000 * 5, np.float32), cancel=cancel)


def test_split_inside_one_long_local_span_is_kept() -> None:
    # The local diarizer holds one label for 128 s while the voice changes halfway: both halves must keep their own
    # label instead of the whole span taking the first piece's label.
    spans = [DiarizeSpan(0.0, 128.0, "SPEAKER_00")]
    relabelled, actions = _labels_for(spans, lambda piece: _voice(0 if piece.start < 64 else 1, 0.05, int(piece.start)))

    assert actions and actions[0].startswith("split")
    assert [(span.start, span.end) for span in relabelled] == [(0.0, 64.0), (64.0, 128.0)]
    assert relabelled[0].speaker != relabelled[1].speaker


def test_relabel_does_not_bridge_gaps_between_original_spans() -> None:
    spans = [DiarizeSpan(0.0, 3.0, "A"), DiarizeSpan(3.2, 6.0, "A")]
    relabelled, _ = _labels_for(spans, lambda piece: _voice(0, 0.05, int(piece.start)))

    assert [(span.start, span.end) for span in relabelled] == [(0.0, 3.0), (3.2, 6.0)]


def test_worker_model_load_never_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []

    def fake_download(repo_id, filename, *, revision, local_files_only):  # type: ignore[no-untyped-def]
        calls.append(local_files_only)
        raise FileNotFoundError("not cached")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr(diarize_refine, "_extractor", None)

    with pytest.raises(FileNotFoundError):
        diarize_refine._get_extractor()
    assert calls == [True]


def test_cancel_during_model_load_stops_before_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    cancel = threading.Event()

    def slow_loader() -> object:
        cancel.set()  # cancellation arrives while the (local) model is loading
        return object()

    monkeypatch.setattr(diarize_refine, "_get_extractor", slow_loader)
    monkeypatch.setattr(diarize_refine, "_embed", lambda *args: pytest.fail("embedded after cancel"))

    with pytest.raises(RefinementCancelled):
        refine_speakers([DiarizeSpan(0.0, 4.0, "A")], np.zeros(16_000 * 5, np.float32), cancel=cancel)
