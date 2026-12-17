"""Exercise the batched ASR engine on a tiny random Qwen3 text decoder.

The engine's tokens are compared against an uncached reference decode of each chunk on its own, so slot reuse,
compaction, pool growth, eviction and the language gate are checked on real MLX arrays, not mocks. The decoder is
float32 and unquantized, so these tests check scheduling and cache bookkeeping, not 8-bit numerics.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_audio.stt.models.qwen3_asr.config import TextConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import TextModel
from pytest import MonkeyPatch

from voxis import asr_batch

VOCAB = 48
AUDIO_TOKEN = 1
MARKER = "<asr_text>"


class FakeTokenizer:
    def __init__(self, marker_id: int) -> None:
        self.marker_id = marker_id

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(MARKER if token == self.marker_id else f"w{token} " for token in tokens)


class FakeAsrModel:
    """Duck-types the parts of mlx-audio's Qwen3-ASR model the engine drives, around a real tiny decoder."""

    def __init__(self, *, seed: int = 0, marker_id: int = VOCAB - 1) -> None:
        mx.random.seed(seed)
        self.model = TextModel(
            TextConfig(
                vocab_size=VOCAB,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        )
        # Scale the random init up so greedy decoding wanders instead of repeating one token; a misplaced or
        # stale KV entry then changes the output.
        self.model.update(tree_map(lambda a: a * 4.0 if a.ndim == 2 else a, self.model.parameters()))
        mx.eval(self.model.parameters())
        self.lm_head = None
        self.config = SimpleNamespace(audio_token_id=AUDIO_TOKEN)
        self._tokenizer = FakeTokenizer(marker_id)

    # The first two samples carry the chunk's id and its number of audio frames.
    def _preprocess_audio(self, audio: np.ndarray) -> tuple[Any, Any, int]:
        return mx.array(audio[:1]), None, int(audio[1])

    def get_audio_features(self, features: Any, mask: Any) -> Any:
        chunk = int(features[0].item())
        frames = mx.random.normal((64, 32), key=mx.random.key(1000 + chunk))
        return frames

    def _build_prompt(self, audio_tokens: int, language: str | None, system_prompt: str | None) -> Any:
        language_ids = [] if language is None else [5 + len(language) % 7, 3]
        return mx.array([[2, 4, *([AUDIO_TOKEN] * audio_tokens), 3, *language_ids]])

    def extract_language(self, text: str) -> tuple[str, str]:
        if MARKER in text:
            return text[: text.find(MARKER)].strip(), text[text.find(MARKER) + len(MARKER) :]
        return "English", text


def chunk_audio(chunk: int, audio_tokens: int) -> np.ndarray:
    audio = np.zeros(16_000, dtype=np.float32)
    audio[0], audio[1] = chunk, audio_tokens
    return audio


def prompt_embeddings(model: FakeAsrModel, audio: np.ndarray, language: str | None) -> Any:
    ids = model._build_prompt(int(audio[1]), language, None)[0]
    frames = model.get_audio_features(mx.array(audio[:1]), None)
    rows = []
    frame = 0
    for token in ids.tolist():
        if token == AUDIO_TOKEN:
            rows.append(frames[frame])
            frame += 1
        else:
            rows.append(model.model.embed_tokens(mx.array(token)))
    return mx.stack(rows)


def reference_decode(model: FakeAsrModel, audio: np.ndarray, language: str | None, max_tokens: int) -> list[int]:
    """Greedy decode of one chunk, recomputing the whole sequence each step with no KV cache."""
    prompt = prompt_embeddings(model, audio, language)
    tokens: list[int] = []
    while len(tokens) < max_tokens:
        sequence = prompt if not tokens else mx.concatenate([prompt, model.model.embed_tokens(mx.array(tokens))])
        hidden = model.model(inputs_embeds=sequence[None])[:, -1]
        token = int(mx.argmax(model.model.embed_tokens.as_linear(hidden), axis=-1).item())
        if token in asr_batch.EOS_TOKEN_IDS:
            break
        tokens.append(token)
    return tokens


def expected_text(model: FakeAsrModel, tokens: list[int], language: str | None) -> tuple[str, str]:
    text = model._tokenizer.decode(tokens)
    if language is None:
        return model.extract_language(text)[::-1]
    return text, language


@pytest.fixture
def small_engine(monkeypatch: MonkeyPatch) -> None:
    # Small growth steps and eviction threshold so short runs cross every pool boundary.
    monkeypatch.setattr(asr_batch, "KV_GROW_STEP", 8)
    monkeypatch.setattr(asr_batch, "LONG_ROW_TOKENS", 6)
    monkeypatch.setattr(asr_batch, "EOS_TOKEN_IDS", frozenset({2}))


JOBS = [(0, 5, 14), (1, 9, 3), (2, 3, 20), (3, 12, 9), (4, 6, 1), (5, 4, 16), (6, 8, 11), (7, 10, 7)]


@pytest.mark.usefixtures("small_engine")
@pytest.mark.parametrize("max_batch", [1, 2, 3, 5, 8])
def test_batched_tokens_match_independent_reference(max_batch: int, monkeypatch: MonkeyPatch) -> None:
    model = FakeAsrModel()
    audios = [chunk_audio(chunk, frames) for chunk, frames, _ in JOBS]
    caps = [cap for _, _, cap in JOBS]
    expected = [reference_decode(model, audio, "en", cap) for audio, cap in zip(audios, caps, strict=True)]
    # The reference must cover both ways a row ends, and rows long enough to be evicted.
    assert any(len(tokens) < cap for tokens, cap in zip(expected, caps, strict=True))
    assert any(len(tokens) == cap for tokens, cap in zip(expected, caps, strict=True))
    assert any(len(tokens) > asr_batch.LONG_ROW_TOKENS for tokens in expected)

    compactions: list[list[int]] = []
    original_compact = asr_batch._Pool.compact

    def spy_compact(pool: asr_batch._Pool, keep: list[int]) -> None:
        compactions.append([pool.lengths[slot] for slot in keep])
        original_compact(pool, keep)
        assert all(buffer.shape[2] >= pool.capacity for buffer in pool.keys + pool.values)

    monkeypatch.setattr(asr_batch._Pool, "compact", spy_compact)
    done: list[int] = []
    results = asr_batch.decode_chunks(
        model,
        [asr_batch.ChunkRequest(audio=audio, max_tokens=cap) for audio, cap in zip(audios, caps, strict=True)],
        language="en",
        system_prompt=None,
        max_batch=max_batch,
        on_done=lambda result: done.append(result.index),
    )

    assert [result.index for result in results] == list(range(len(JOBS)))
    assert sorted(done) == list(range(len(JOBS)))
    for result, tokens in zip(results, expected, strict=True):
        assert result.generation_tokens == len(tokens)
        assert result.text == model._tokenizer.decode(tokens)
        assert result.language == "en"
    if max_batch >= 4:
        assert compactions


def test_compaction_keeps_rows_and_capacity_at_growth_boundary() -> None:
    pool = asr_batch._Pool(layers=1, slots=4, kv_heads=1, head_dim=2, dtype=mx.float32)
    pool.ensure(256)
    for slot in range(4):
        pool.keys[0][slot] = mx.full((1, 256, 2), float(slot))
        pool.values[0][slot] = mx.full((1, 256, 2), float(-slot))
    pool.lengths = [256, 0, 3, 0]

    pool.compact([2, 0])

    assert pool.capacity == 256
    assert pool.lengths == [3, 256]
    assert pool.keys[0][:, 0, 0, 0].tolist() == [2.0, 0.0]
    assert pool.values[0][:, 0, 0, 0].tolist() == [-2.0, 0.0]
    pool.ensure(257)
    assert pool.capacity == 512
    assert pool.keys[0].shape == (2, 1, 512, 2)
    assert pool.keys[0][1, 0, 255, 0].item() == 0.0
    assert pool.keys[0][0, 0, 255, 0].item() == 2.0


def test_step_after_compaction_at_full_capacity_writes_past_old_buffer(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(asr_batch, "KV_GROW_STEP", 8)
    model = FakeAsrModel()
    engine = asr_batch._Engine(model, system_prompt=None, on_done=None)
    pool = asr_batch._Pool(layers=2, slots=4, kv_heads=2, head_dim=8, dtype=mx.float32)
    pool.ensure(8)
    pool.lengths = [8, 0, 0, 0]
    pool.compact([0])
    token = engine._step(pool, model.model.embed_tokens(mx.array([[5]])), [0])
    mx.eval(token)
    assert pool.lengths == [9]
    assert pool.keys[0].shape[2] == 16


@pytest.mark.usefixtures("small_engine")
@pytest.mark.parametrize("marker_in_output", [True, False])
def test_auto_language_gate_holds_other_chunks_until_first_chunk_detects(
    marker_in_output: bool, monkeypatch: MonkeyPatch
) -> None:
    model = FakeAsrModel()
    audios = [chunk_audio(chunk, frames) for chunk, frames, _ in JOBS[:5]]
    caps = [cap for _, _, cap in JOBS[:5]]
    first = reference_decode(model, audios[0], None, caps[0])
    assert len(first) >= 4
    # Either a token chunk 0 emits early becomes the marker, or one it never emits does.
    marker_id = first[2] if marker_in_output else next(t for t in range(8, VOCAB) if t not in first)
    model._tokenizer = FakeTokenizer(marker_id)
    marker_at = first.index(marker_id) + 1 if marker_in_output else None
    detected, _ = model.extract_language(model._tokenizer.decode(first[:marker_at] if marker_at else first))
    expected = [first] + [reference_decode(model, audio, detected, cap) for audio, cap in zip(audios[1:], caps[1:])]

    admissions: list[tuple[list[tuple[int, str | None]], int]] = []
    original_prefill = asr_batch._Engine._prefill
    chunk0 = None

    def spy_prefill(engine: asr_batch._Engine, pool: asr_batch._Pool, slots: list[int], jobs: list[Any]) -> Any:
        nonlocal chunk0
        chunk0 = chunk0 or next((job for job in jobs if job.index == 0), None)
        admitted = [(job.index, job.prompt_language) for job in jobs]
        admissions.append((admitted, len(chunk0.tokens) if chunk0 else -1))
        return original_prefill(engine, pool, slots, jobs)

    monkeypatch.setattr(asr_batch._Engine, "_prefill", spy_prefill)
    results = asr_batch.decode_chunks(
        model,
        [asr_batch.ChunkRequest(audio=audio, max_tokens=cap) for audio, cap in zip(audios, caps, strict=True)],
        language=None,
        system_prompt=None,
        max_batch=4,
    )

    assert admissions[0][0] == [(0, None)]
    # Chunk 0 is not evicted while it detects, and nothing else is admitted before the marker or its finish.
    gate_tokens = marker_at if marker_at is not None else len(first)
    assert all(tokens_so_far >= gate_tokens for _, tokens_so_far in admissions[1:])
    for admitted, _ in admissions:
        assert all(language == (None if index == 0 else detected) for index, language in admitted)
    text, language = expected_text(model, first, None)
    assert (results[0].text, results[0].language) == (text, language)
    for result, tokens in zip(results[1:], expected[1:], strict=True):
        assert (result.text, result.language) == (model._tokenizer.decode(tokens), detected)


@pytest.mark.usefixtures("small_engine")
def test_unpinned_decoding_lets_every_chunk_detect_its_own_language() -> None:
    model = FakeAsrModel()
    audios = [chunk_audio(chunk, frames) for chunk, frames, _ in JOBS[:5]]
    caps = [cap for _, _, cap in JOBS[:5]]
    expected = [reference_decode(model, audio, None, cap) for audio, cap in zip(audios, caps, strict=True)]

    results = asr_batch.decode_chunks(
        model,
        [asr_batch.ChunkRequest(audio=audio, max_tokens=cap) for audio, cap in zip(audios, caps, strict=True)],
        language=None,
        system_prompt=None,
        max_batch=3,
        pin_detected_language=False,
    )

    for result, tokens in zip(results, expected, strict=True):
        assert (result.text, result.language) == expected_text(model, tokens, None)
