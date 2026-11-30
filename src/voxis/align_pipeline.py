"""Forced alignment of many segments with each segment's CPU work overlapping the previous segment's GPU work.

mlx-audio's ``ForcedAlignerModel.generate`` handles one segment at a time: log-mel features and tokenization on the
CPU, the model forward on the GPU, then timestamp parsing on the CPU. The GPU idles through both CPU parts, and the
forward itself waits on the GPU several times while it builds its input (``.any()``, ``np.array`` of the audio
mask, a per-token Python splice). Here the forward is queued with ``mx.async_eval`` without any GPU wait, and the
next segment is prepared while it runs.

Each result equals ``generate(audio=..., text=..., language=...)``: the same feature extractor, prompt, token ids,
audio-frame splice, forward pass, argmax and timestamp parsing.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

SAMPLE_RATE_HZ = 16_000
AUDIO_PAD = "<|audio_pad|>"


@dataclass(frozen=True)
class AlignRequest:
    audio: np.ndarray
    text: str
    language: str


@dataclass(frozen=True)
class _Prepared:
    input_ids: np.ndarray
    features: np.ndarray
    feature_mask: np.ndarray
    words: list[str]


def align_segments(aligner: Any, requests: Sequence[AlignRequest]) -> Iterator[Any]:
    """Yield one ``ForcedAlignResult``, or the exception that segment raised, per request in order."""
    import mlx.core as mx

    if not requests:
        return
    if not supports(aligner):
        for request in requests:
            yield _attempt(
                lambda request: aligner.generate(audio=request.audio, text=request.text, language=request.language),
                request,
            )
        return
    upcoming = _attempt(_prepare, aligner, requests[0])
    for index in range(len(requests)):
        current = upcoming
        queued = current if isinstance(current, BaseException) else _attempt(_launch, aligner, current)
        upcoming = _attempt(_prepare, aligner, requests[index + 1]) if index + 1 < len(requests) else None
        if isinstance(queued, BaseException):
            yield queued
            continue
        assert isinstance(current, _Prepared)
        yield _attempt(_finish, aligner, current, queued)
        # generate() clears MLX's buffer cache after every segment; segment lengths vary, so reuse is rare.
        mx.clear_cache()


def supports(aligner: Any) -> bool:
    """True when ``aligner`` is the mlx-audio Qwen3 forced aligner whose generate() this module reproduces."""
    try:
        required = (
            aligner._feature_extractor,
            aligner._tokenizer,
            aligner.aligner_processor.encode_timestamp,
            aligner.aligner_processor.parse_timestamp,
            aligner.model.embed_tokens,
            aligner.get_audio_features,
            aligner.lm_head,
            aligner.config.audio_token_id,
            aligner.config.timestamp_token_id,
            aligner.config.timestamp_segment_time,
        )
    except AttributeError:
        return False
    # mlx-audio's load_model returns a wrapper that forwards attributes to the ForcedAlignerModel in ``_model``.
    model = getattr(aligner, "_model", aligner)
    return all(item is not None for item in required) and type(model).__module__.endswith("qwen3_forced_aligner")


def _attempt(function: Any, *args: Any) -> Any:
    try:
        return function(*args)
    except Exception as exc:
        return exc


def _prepare(aligner: Any, request: AlignRequest) -> _Prepared:
    """The CPU half of generate(): features, timestamp prompt and token ids. Touches no MLX array."""
    inputs = aligner._feature_extractor(
        request.audio,
        sampling_rate=SAMPLE_RATE_HZ,
        return_attention_mask=True,
        truncation=False,
        padding=True,
        return_tensors="np",
    )
    feature_mask = np.asarray(inputs["attention_mask"])
    audio_tokens = _audio_tokens(int(feature_mask.sum(axis=-1)[0]))
    words, prompt = aligner.aligner_processor.encode_timestamp(request.text, request.language)
    prompt = prompt.replace(AUDIO_PAD, AUDIO_PAD * audio_tokens)
    input_ids = np.asarray(aligner._tokenizer.encode(prompt, return_tensors="np", add_special_tokens=False))
    return _Prepared(
        input_ids=input_ids,
        features=np.asarray(inputs["input_features"]),
        feature_mask=feature_mask,
        words=words,
    )


def _launch(aligner: Any, prepared: _Prepared) -> Any:
    """Queue the forward pass and argmax on the GPU; returns the lazy (1, tokens) argmax."""
    import mlx.core as mx

    input_ids = mx.array(prepared.input_ids)
    embeds = aligner.model.embed_tokens(input_ids)
    audio = aligner.get_audio_features(mx.array(prepared.features), mx.array(prepared.feature_mask))
    audio = audio.astype(embeds.dtype)
    # generate() puts the i-th audio frame at the i-th audio pad token, for as many pairs as exist.
    hidden_dim = embeds.shape[-1]
    flat = embeds.reshape(-1, hidden_dim)
    pads = np.flatnonzero(prepared.input_ids.reshape(-1) == aligner.config.audio_token_id)
    replaced = min(len(pads), audio.shape[0])
    if replaced:
        source = np.arange(flat.shape[0])
        source[pads[:replaced]] = flat.shape[0] + np.arange(replaced)
        flat = mx.concatenate([flat, audio[:replaced]])[mx.array(source)]
    hidden = aligner.model(inputs_embeds=flat.reshape(embeds.shape), cache=None)
    output_ids = mx.argmax(aligner.lm_head(hidden), axis=-1)
    mx.async_eval(output_ids)
    return output_ids


def _finish(aligner: Any, prepared: _Prepared, output_ids: Any) -> Any:
    from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import (  # type: ignore[import-untyped]
        ForcedAlignItem,
        ForcedAlignResult,
    )

    predicted = np.array(output_ids).reshape(-1)
    timestamps = predicted[prepared.input_ids.reshape(-1) == aligner.config.timestamp_token_id]
    parsed = aligner.aligner_processor.parse_timestamp(
        prepared.words, timestamps * aligner.config.timestamp_segment_time
    )
    return ForcedAlignResult(
        items=[
            ForcedAlignItem(
                text=str(item["text"]),
                start_time=round(item["start_time"] / 1000.0, 3),
                end_time=round(item["end_time"] / 1000.0, 3),
            )
            for item in parsed
        ]
    )


def _audio_tokens(feature_frames: int) -> int:
    """mlx-audio's _get_feat_extract_output_lengths for one input, in integers."""
    leave = feature_frames % 100
    frames = (leave - 1) // 2 + 1
    return ((frames - 1) // 2 + 1 - 1) // 2 + 1 + (feature_frames // 100) * 13
