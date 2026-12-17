"""Continuous-batched greedy decoding of Qwen3-ASR chunks on MLX.

mlx-audio decodes one chunk at a time, and each decode step is a small matrix-vector pass that leaves most of the
GPU idle. This module decodes many chunks together through the same model weights:

- Every active chunk owns a slot in a shared KV pool, stored from position 0 with its own length, and attention
  masks each row to that length. Finished slots are refilled in place, so no step copies the pool; it grows in
  256-position steps and is only compacted while the batch drains at the end.
- New chunks are prefilled in small groups and written straight into free slots.
- A chunk that runs past ``LONG_ROW_TOKENS`` is evicted and finished afterwards in a smaller batch, which keeps pool
  memory bounded by typical chunk lengths rather than by the per-chunk token cap.

Each chunk reproduces ``model.generate(chunk, language=..., chunk_duration=inf, max_tokens=..., system_prompt=...)``:
same prompt, same greedy argmax over bf16 log-probs, same EOS handling and token cap, same text decoding. With MLX
0.31 and the 8-bit model, up to 9 active rows matched the serial path token for token in testing; this depends on
MLX's kernels and is not guaranteed. From 10 rows MLX switches its 8-bit matmul to a tiled kernel that sums in a
different order, so some chunks differ by a punctuation mark or a word.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

EOS_TOKEN_IDS = frozenset({151645, 151643})
ASR_TEXT_MARKER = "<asr_text>"
SAMPLE_RATE_HZ = 16_000
MIN_CHUNK_SECONDS = 1.0
PREFILL_GROUP_SIZE = 8
KV_GROW_STEP = 256
LONG_ROW_TOKENS = 640
# Chunk lengths vary, so MLX's buffer cache rarely reuses freed buffers and otherwise grows to many GB;
# mlx-audio's serial loop avoids this by clearing the cache after every chunk.
BUFFER_CACHE_LIMIT_BYTES = 2 * 1024**3
ENGINE_ID = "qwen3_asr_slot_pool_batch_v1"


@dataclass(frozen=True)
class ChunkRequest:
    audio: np.ndarray
    max_tokens: int


@dataclass(frozen=True)
class ChunkDecode:
    index: int
    text: str
    language: str
    generation_tokens: int
    duration_seconds: float
    elapsed_seconds: float


def supports(model: Any) -> bool:
    """True when ``model`` is the mlx-audio Qwen3-ASR implementation this engine drives directly."""
    try:
        layer = model.model.layers[0]
        attn = layer.self_attn
        required = (
            model._preprocess_audio,
            model._build_prompt,
            model.get_audio_features,
            model.extract_language,
            model._tokenizer,
            model.model.embed_tokens,
            model.model.norm,
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            attn.q_norm,
            attn.k_norm,
            attn.rope,
            layer.mlp,
            layer.input_layernorm,
            layer.post_attention_layernorm,
        )
    except (AttributeError, IndexError, TypeError):
        return False
    return all(item is not None for item in required) and type(model).__module__.endswith("qwen3_asr")


def decode_chunks(
    model: Any,
    requests: Sequence[ChunkRequest],
    *,
    language: str | None,
    system_prompt: str | None,
    max_batch: int,
    on_done: Callable[[ChunkDecode], None] | None = None,
    pin_detected_language: bool = True,
) -> list[ChunkDecode]:
    """Decode every request; results are returned in request order, ``on_done`` fires in completion order.

    With ``language=None`` and ``pin_detected_language`` the first chunk detects the language, as in mlx-audio's
    chunk loop: it decodes alone until it emits the ``<asr_text>`` marker (or finishes), and the detected language is
    then pinned in the prompt of every other chunk. With ``pin_detected_language=False`` every chunk detects its own
    language and nothing is pinned.
    """
    import mlx.core as mx

    if max_batch < 1:
        raise ValueError("max_batch must be at least 1")
    audios = [_pad_short_audio(request.audio) for request in requests]
    engine = _Engine(model, system_prompt=system_prompt, on_done=on_done)
    jobs = [
        _Job(index=index, audio=audio, max_tokens=request.max_tokens, prompt_language=language)
        for index, (audio, request) in enumerate(zip(audios, requests, strict=True))
    ]
    previous_cache_limit = mx.set_cache_limit(BUFFER_CACHE_LIMIT_BYTES)
    try:
        evicted = engine.run(
            jobs,
            max_batch=max_batch,
            long_row_tokens=LONG_ROW_TOKENS,
            detect_language=language is None and pin_detected_language,
        )
        if evicted:
            # Finish long chunks in a batch sized so the pool stays within the first pass's memory.
            first_pass_positions = max_batch * (engine.max_prompt_tokens + LONG_ROW_TOKENS + 1)
            longest = max(engine.prompt_tokens(job) + job.max_tokens for job in evicted)
            engine.run(evicted, max_batch=max(1, first_pass_positions // longest), long_row_tokens=None)
    finally:
        mx.set_cache_limit(previous_cache_limit)
        mx.clear_cache()
    return [engine.results[index] for index in range(len(jobs))]


def _pad_short_audio(audio: np.ndarray) -> np.ndarray:
    # mlx-audio pads chunks shorter than its min_chunk_duration before decoding; the segment covers the padding.
    min_samples = int(MIN_CHUNK_SECONDS * SAMPLE_RATE_HZ)
    if len(audio) < min_samples:
        return np.pad(audio, (0, min_samples - len(audio)))
    return audio


@dataclass
class _Job:
    index: int
    audio: np.ndarray
    max_tokens: int
    prompt_language: str | None
    tokens: list[int] = field(default_factory=list)
    started: float | None = None


class _Pool:
    """Per-layer KV buffers of shape (slots, kv_heads, capacity, head_dim), one row per active chunk."""

    def __init__(self, *, layers: int, slots: int, kv_heads: int, head_dim: int, dtype: Any) -> None:
        self.layers = layers
        self.slots = slots
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.capacity = 0
        self.keys: list[Any] = [None] * layers
        self.values: list[Any] = [None] * layers
        self.lengths = [0] * slots

    def ensure(self, positions: int) -> None:
        import mlx.core as mx

        if positions <= self.capacity:
            return
        capacity = math.ceil(positions / KV_GROW_STEP) * KV_GROW_STEP
        shape = (self.slots, self.kv_heads, capacity - self.capacity, self.head_dim)
        for buffers in (self.keys, self.values):
            for layer in range(self.layers):
                # A fresh array per buffer: slice assignment mutates in place, so a shared zeros array would alias.
                grown = mx.zeros(shape, self.dtype)
                buffers[layer] = grown if buffers[layer] is None else mx.concatenate([buffers[layer], grown], axis=2)
        self.capacity = capacity

    def compact(self, keep: list[int]) -> None:
        import mlx.core as mx

        index = mx.array(keep)
        self.lengths = [self.lengths[slot] for slot in keep]
        # Shrink only: slicing cannot grow a buffer, and the next step's ensure() grows it if a row needs more.
        self.capacity = min(self.capacity, math.ceil((max(self.lengths) + 1) / KV_GROW_STEP) * KV_GROW_STEP)
        for buffers in (self.keys, self.values):
            for layer in range(self.layers):
                buffers[layer] = buffers[layer][index, :, : self.capacity]
        self.slots = len(keep)


class _Engine:
    def __init__(
        self,
        model: Any,
        *,
        system_prompt: str | None,
        on_done: Callable[[ChunkDecode], None] | None,
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.on_done = on_done
        self.results: dict[int, ChunkDecode] = {}
        self.max_prompt_tokens = 0
        self._prompt_tokens: dict[int, int] = {}
        self._detected_language: str | None = None

    def prompt_tokens(self, job: _Job) -> int:
        return self._prompt_tokens.get(job.index, 0)

    def run(
        self,
        jobs: list[_Job],
        *,
        max_batch: int,
        long_row_tokens: int | None,
        detect_language: bool = False,
    ) -> list[_Job]:
        """Decode ``jobs`` to completion; returns jobs evicted for running past ``long_row_tokens``."""
        import mlx.core as mx

        attn = self.model.model.layers[0].self_attn
        pool = _Pool(
            layers=len(self.model.model.layers),
            slots=min(max_batch, len(jobs)),
            kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
            # Activation dtype; the embedding table itself may be quantized.
            dtype=self.model.model.embed_tokens(mx.array([0])).dtype,
        )
        pending = deque(jobs)
        gate_open = not detect_language
        rows: list[_Job | None] = [None] * pool.slots
        evicted: list[_Job] = []
        token = mx.zeros((pool.slots,), mx.int32)
        while True:
            free = [slot for slot, job in enumerate(rows) if job is None]
            if pending and free:
                admit = len(free) if gate_open else (1 if all(job is None for job in rows) else 0)
                slots = free[: min(admit, len(pending))]
                for start in range(0, len(slots), PREFILL_GROUP_SIZE):
                    group = slots[start : start + PREFILL_GROUP_SIZE]
                    group_jobs = [pending.popleft() for _ in group]
                    first = self._prefill(pool, group, group_jobs)
                    token = _scatter(token, group, first)
                    for slot, job in zip(group, group_jobs, strict=True):
                        rows[slot] = job
            active = [slot for slot, job in enumerate(rows) if job is not None]
            if not active:
                break
            if not pending and pool.slots > 1 and len(active) <= pool.slots // 2:
                pool.compact(active)
                token = token[mx.array(active)]
                rows = [rows[slot] for slot in active]
                continue
            next_token = self._decode_step(pool, token, [row is not None for row in rows])
            mx.async_eval(next_token)
            values: list[int] = token.tolist()  # type: ignore[assignment]
            for slot, value in enumerate(values):
                row = rows[slot]
                if row is None:
                    continue
                job = row
                finished = value in EOS_TOKEN_IDS
                if not finished:
                    job.tokens.append(value)
                    finished = len(job.tokens) >= job.max_tokens
                # The language-detecting chunk is never evicted, so the gate always opens on its own output.
                evict = (
                    not finished and gate_open and long_row_tokens is not None and len(job.tokens) >= long_row_tokens
                )
                if not gate_open and self._try_detect_language(job, finished=finished):
                    gate_open = True
                    for waiting in pending:
                        waiting.prompt_language = self._detected_language
                if finished:
                    self._finish(job)
                if finished or evict:
                    if evict:
                        evicted.append(job)
                    rows[slot] = None
                    pool.lengths[slot] = 0
            token = next_token
        return evicted

    def _try_detect_language(self, job: _Job, *, finished: bool) -> bool:
        text = self._decode_text(job.tokens)
        if ASR_TEXT_MARKER not in text and not finished:
            return False
        self._detected_language = str(self.model.extract_language(text)[0])
        return True

    def _decode_text(self, tokens: list[int]) -> str:
        return str(self.model._tokenizer.decode(tokens, skip_special_tokens=True))

    def _finish(self, job: _Job) -> None:
        text = self._decode_text(job.tokens)
        language = job.prompt_language
        if language is None:
            language, text = self.model.extract_language(text)
        result = ChunkDecode(
            index=job.index,
            text=text,
            language=str(language),
            generation_tokens=len(job.tokens),
            duration_seconds=len(job.audio) / SAMPLE_RATE_HZ,
            elapsed_seconds=time.monotonic() - (job.started or time.monotonic()),
        )
        self.results[job.index] = result
        if self.on_done is not None:
            self.on_done(result)

    def _prompt_embeddings(self, job: _Job) -> Any:
        import mlx.core as mx

        model = self.model
        features, feature_mask, audio_tokens = model._preprocess_audio(job.audio)
        ids = model._build_prompt(audio_tokens, job.prompt_language, self.system_prompt)[0]
        audio = model.get_audio_features(features, feature_mask)
        embeddings = model.model.embed_tokens(ids)
        # Same merge as mlx-audio's _build_inputs_embeds: the i-th audio pad token takes the i-th audio frame.
        is_audio = ids == model.config.audio_token_id
        frame = mx.clip(mx.cumsum(is_audio.astype(mx.int32)) - 1, 0, audio.shape[0] - 1)
        merged = mx.where(is_audio[:, None], audio.astype(embeddings.dtype)[frame], embeddings)
        self._prompt_tokens[job.index] = int(ids.shape[0])
        self.max_prompt_tokens = max(self.max_prompt_tokens, int(ids.shape[0]))
        if job.tokens:
            # Resuming an evicted chunk: its generated tokens become part of the prefill.
            merged = mx.concatenate([merged, model.model.embed_tokens(mx.array(job.tokens))])
        # Evaluate per chunk: a lazy graph spanning many encoders keeps their float32 activations alive together.
        mx.eval(merged)
        return merged

    def _prefill(self, pool: _Pool, slots: list[int], jobs: list[_Job]) -> Any:
        import mlx.core as mx

        now = time.monotonic()
        for job in jobs:
            if job.started is None:
                job.started = now
        embeddings = [self._prompt_embeddings(job) for job in jobs]
        # Mirror mlx-lm's generate_step: prefill every prompt position but the last, then run the last one as a
        # single-token step. Computing that position inside the full prefill rounds differently in bf16.
        lengths = [int(item.shape[0]) - 1 for item in embeddings]
        width = max(lengths)
        # Right padding: causal attention keeps each row's real positions independent of the padding after them.
        hidden = mx.stack(
            [mx.pad(item[:n], [(0, width - n), (0, 0)]) for item, n in zip(embeddings, lengths, strict=True)]
        )
        pool.ensure(width + 1)
        slot_index = mx.array(slots)
        positions = mx.zeros((len(slots),), mx.int32)
        for layer_index, layer in enumerate(self.model.model.layers):

            def write(keys: Any, values: Any, layer_index: int = layer_index) -> tuple[Any, Any]:
                pool.keys[layer_index][slot_index, :, :width] = keys
                pool.values[layer_index][slot_index, :, :width] = values
                return keys, values

            hidden = _layer(layer, hidden, positions, write, "causal")
        for slot, n in zip(slots, lengths, strict=True):
            pool.lengths[slot] = n
        last = mx.stack([item[-1:] for item in embeddings])
        first = self._step(pool, last, slots)
        mx.eval(first)
        return first

    def _decode_step(self, pool: _Pool, token: Any, active: list[bool]) -> Any:
        hidden = self.model.model.embed_tokens(token[:, None])
        return self._step(pool, hidden, list(range(pool.slots)), active)

    def _step(self, pool: _Pool, hidden: Any, slots: list[int], active: list[bool] | None = None) -> Any:
        """One token per row in ``slots``: write its KV at the row's length and attend to the row's prefix."""
        import mlx.core as mx

        active = active if active is not None else [True] * len(slots)
        # Inactive slots write into position 0 and attend only to it; their output is discarded.
        positions_list = [pool.lengths[slot] if is_active else 0 for slot, is_active in zip(slots, active, strict=True)]
        span = max(positions_list) + 1
        pool.ensure(span)
        positions = mx.array(positions_list, mx.int32)
        whole_pool = len(slots) == pool.slots
        rows = mx.arange(pool.slots) if whole_pool else mx.array(slots)
        mask = (mx.arange(span)[None, :] <= positions[:, None])[:, None, None, :]
        for layer_index, layer in enumerate(self.model.model.layers):

            def write(keys: Any, values: Any, layer_index: int = layer_index) -> tuple[Any, Any]:
                pool.keys[layer_index][rows, :, positions] = keys[:, :, 0]
                pool.values[layer_index][rows, :, positions] = values[:, :, 0]
                if whole_pool:
                    return pool.keys[layer_index][:, :, :span], pool.values[layer_index][:, :, :span]
                return pool.keys[layer_index][rows, :, :span], pool.values[layer_index][rows, :, :span]

            hidden = _layer(layer, hidden, positions, write, mask)
        for slot, is_active in zip(slots, active, strict=True):
            if is_active:
                pool.lengths[slot] += 1
        return self._argmax(hidden)

    def _argmax(self, hidden: Any) -> Any:
        import mlx.core as mx

        model = self.model
        hidden = model.model.norm(hidden)
        lm_head = getattr(model, "lm_head", None)
        logits = lm_head(hidden) if lm_head is not None else model.model.embed_tokens.as_linear(hidden)
        logits = logits[:, 0, :]
        # generate_step takes the argmax of bf16 log-probs; rounding there can break near-ties differently.
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.argmax(logprobs, axis=-1).astype(mx.int32)


def _layer(layer: Any, hidden: Any, positions: Any, write: Callable[[Any, Any], tuple[Any, Any]], mask: Any) -> Any:
    import mlx.core as mx

    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    batch, length, _ = x.shape
    queries = attn.q_norm(attn.q_proj(x).reshape(batch, length, attn.num_heads, attn.head_dim)).transpose(0, 2, 1, 3)
    keys = attn.k_norm(attn.k_proj(x).reshape(batch, length, attn.num_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
    values = attn.v_proj(x).reshape(batch, length, attn.num_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
    # Per-row array offsets: MLX 0.31's scalar-offset RoPE is wrong for batch rows >= 1 when length == 1.
    queries = attn.rope(queries, offset=positions)
    keys = attn.rope(keys, offset=positions)
    keys, values = write(keys, values)
    out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask=mask)
    hidden = hidden + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def _scatter(token: Any, slots: list[int], values: Any) -> Any:
    import mlx.core as mx

    token = mx.array(token)
    token[mx.array(slots)] = values
    return token
