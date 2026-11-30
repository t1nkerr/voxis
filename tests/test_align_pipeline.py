"""Check voxis.align_pipeline against mlx-audio's own ForcedAlignerModel.generate on a tiny random decoder.

The fake aligner runs mlx-audio's real ``__call__`` and ``generate`` (unbound) around a small Qwen3 text model, a
deterministic feature extractor, tokenizer and timestamp processor, so the pipeline is compared with the exact code
it replaces: prompt construction, audio-frame splice, forward, argmax and timestamp parsing.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_audio.stt.models.qwen3_asr.config import TextConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import TextModel, _get_feat_extract_output_lengths
from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import ForcedAlignerModel

from voxis import align_pipeline

AUDIO_TOKEN = 3
TIMESTAMP_TOKEN = 4
HIDDEN = 32


class FakeFeatureExtractor:
    def __call__(self, audio: np.ndarray, **kwargs: Any) -> dict[str, np.ndarray]:
        frames = max(1, len(audio) // 160)
        features = np.resize(audio, 128 * frames).reshape(1, 128, frames).astype(np.float32)
        return {"input_features": features, "attention_mask": np.ones((1, frames), np.int32)}


class FakeTokenizer:
    """Pads and timestamps are single tokens; every other character becomes one id from 5 upward."""

    def encode(self, text: str, return_tensors: str, add_special_tokens: bool) -> np.ndarray:
        ids = []
        rest = text
        while rest:
            if rest.startswith(align_pipeline.AUDIO_PAD):
                ids.append(AUDIO_TOKEN)
                rest = rest[len(align_pipeline.AUDIO_PAD) :]
            elif rest.startswith("<ts>"):
                ids.append(TIMESTAMP_TOKEN)
                rest = rest[4:]
            else:
                ids.append(5 + ord(rest[0]) % 40)
                rest = rest[1:]
        return np.array([ids])


class FakeProcessor:
    def encode_timestamp(self, text: str, language: str) -> tuple[list[str], str]:
        if "boom" in text:
            raise ValueError("cannot align")
        words = text.split()
        return words, "ab" + align_pipeline.AUDIO_PAD + "".join(f"{word}<ts><ts>" for word in words)

    def parse_timestamp(self, words: list[str], timestamps: np.ndarray) -> list[dict[str, Any]]:
        pairs = timestamps.reshape(-1, 2)
        return [
            {"text": word, "start_time": float(start), "end_time": float(end)}
            for word, (start, end) in zip(words, pairs, strict=True)
        ]


class FakeAligner:
    __call__ = ForcedAlignerModel.__call__
    generate = ForcedAlignerModel.generate

    def __init__(self, *, audio_frames: int | None = None) -> None:
        mx.random.seed(0)
        self.model = TextModel(
            TextConfig(
                vocab_size=48,
                hidden_size=HIDDEN,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        )
        self.lm_head = nn.Linear(HIDDEN, 50, bias=False)
        mx.eval(self.model.parameters(), self.lm_head.parameters())
        self.config = SimpleNamespace(
            audio_token_id=AUDIO_TOKEN, timestamp_token_id=TIMESTAMP_TOKEN, timestamp_segment_time=80.0
        )
        self._feature_extractor = FakeFeatureExtractor()
        self._tokenizer = FakeTokenizer()
        self.aligner_processor = FakeProcessor()
        self.audio_frames = audio_frames

    def _preprocess_audio(self, audio: np.ndarray) -> tuple[Any, Any, int]:
        inputs = self._feature_extractor(audio)
        mask = mx.array(inputs["attention_mask"])
        return mx.array(inputs["input_features"]), mask, int(_get_feat_extract_output_lengths(mask.sum(-1))[0].item())

    def get_audio_features(self, features: Any, mask: Any) -> Any:
        frames = self.audio_frames if self.audio_frames is not None else int(mask.sum().item()) // 8 + 1
        return mx.tanh(features[0, :HIDDEN, :frames].T * 3.0)


FakeAligner.__module__ = "tests.fake_qwen3_forced_aligner"


def _requests(texts: list[str]) -> list[align_pipeline.AlignRequest]:
    rng = np.random.default_rng(0)
    return [
        align_pipeline.AlignRequest(
            audio=rng.standard_normal(160 * (40 + 37 * index)).astype(np.float32), text=text, language="Chinese"
        )
        for index, text in enumerate(texts)
    ]


def _items(result: Any) -> list[tuple[str, float, float]]:
    return [(item.text, item.start_time, item.end_time) for item in result.items]


# None: as many audio frames as pad tokens; 2: fewer frames than pads; 400: more frames than pads.
@pytest.mark.parametrize("audio_frames", [None, 2, 400])
def test_results_match_mlx_audio_generate(audio_frames: int | None) -> None:
    aligner = FakeAligner(audio_frames=audio_frames)
    requests = _requests(["hello world", "a b c d", "x", "long words here too"])
    assert align_pipeline.supports(aligner)

    actual = list(align_pipeline.align_segments(aligner, requests))
    expected = [aligner.generate(audio=r.audio, text=r.text, language=r.language) for r in requests]

    assert [_items(result) for result in actual] == [_items(result) for result in expected]
    assert any(item[1] != item[2] for result in actual for item in _items(result))


def test_a_failing_segment_is_reported_in_place_and_the_rest_still_align() -> None:
    aligner = FakeAligner()
    requests = _requests(["one two", "boom", "three"])

    results = list(align_pipeline.align_segments(aligner, requests))

    assert isinstance(results[1], ValueError)
    expected = [aligner.generate(audio=r.audio, text=r.text, language=r.language) for r in (requests[0], requests[2])]
    assert [_items(results[0]), _items(results[2])] == [_items(result) for result in expected]


@pytest.mark.parametrize("stage", ["_launch", "_finish"])
def test_a_failure_while_running_or_reading_a_segment_is_reported_in_place(
    stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    aligner = FakeAligner()
    requests = _requests(["one two", "three four", "five"])
    original = getattr(align_pipeline, stage)
    calls = 0

    def fail_second(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError(f"{stage} failed")
        return original(*args)

    monkeypatch.setattr(align_pipeline, stage, fail_second)
    results = list(align_pipeline.align_segments(aligner, requests))

    assert isinstance(results[1], RuntimeError) and str(results[1]) == f"{stage} failed"
    expected = [aligner.generate(audio=r.audio, text=r.text, language=r.language) for r in (requests[0], requests[2])]
    assert [_items(results[0]), _items(results[2])] == [_items(result) for result in expected]


def test_other_aligners_go_through_generate() -> None:
    calls: list[str] = []

    class Other:
        def generate(self, *, audio: np.ndarray, text: str, language: str) -> str:
            calls.append(text)
            if text == "bad":
                raise RuntimeError("nope")
            return text.upper()

    results = list(align_pipeline.align_segments(Other(), _requests(["ok", "bad", "fine"])))

    assert not align_pipeline.supports(Other())
    assert results[0] == "OK" and results[2] == "FINE"
    assert isinstance(results[1], RuntimeError)
    assert calls == ["ok", "bad", "fine"]


def test_audio_token_count_matches_mlx_audio() -> None:
    frames = list(range(0, 1001)) + [6000, 12345]
    expected = np.array(_get_feat_extract_output_lengths(mx.array(frames))).tolist()

    assert [align_pipeline._audio_tokens(count) for count in frames] == expected
