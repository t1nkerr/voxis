"""A faster forward pass for the Qwen3 audio encoder shared by the ASR model and the forced aligner.

mlx-audio's ``AudioEncoder`` computes the same function, but on Apple GPUs it leaves most of the hardware idle:

- Its activations are float32 because the log-mel features are, so every call also casts the bfloat16 weights
  to float32 and runs every matmul at float32 rate. Here activations are bfloat16, the dtype the weights are
  stored in.
- Its 480-channel stride-2 convolutions use MLX's ``Conv2d``, which runs well below matmul speed on these shapes.
  Here each one is a single matmul over the gathered 3x3 patches.
- It runs block-diagonal attention as one dense sequence with a ``-1e9`` mask. Here the attention windows are a
  batch, so masked-out blocks are never computed.

The chunking, window sizes, positional embeddings and per-chunk lengths match mlx-audio exactly. Switching
activations to bfloat16 changes rounding, so outputs are close to, not identical with, mlx-audio's; the activation
dtype is part of the ASR profile.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

POLICY_ID = "qwen3_audio_encoder_windowed_matmul_conv_v1"
ACTIVATION_DTYPE = "bfloat16"
CHUNK_FRAMES = 100


def audio_encoder_payload() -> dict[str, str]:
    return {"policy_id": POLICY_ID, "activation_dtype": ACTIVATION_DTYPE}


def install_fast_audio_encoder(model: Any) -> None:
    """Route ``model.audio_tower`` through :func:`encode`; batches larger than one keep mlx-audio's forward."""
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import AudioEncoder  # type: ignore[import-untyped]

    tower = model.audio_tower
    if not isinstance(tower, AudioEncoder):
        # The profile records this encoder for every run, so an unexpected model must not silently skip it.
        raise TypeError(f"expected mlx-audio's Qwen3 AudioEncoder, got {type(tower).__name__}")
    _check_supported(tower)
    if type(tower) in _FAST_CLASSES.values():
        return
    tower.__class__ = _fast_encoder_class(type(tower))


_FAST_CLASSES: dict[type, type] = {}


def _fast_encoder_class(base: type) -> type:
    import mlx.core as mx

    if base in _FAST_CLASSES:
        return _FAST_CLASSES[base]

    class FastAudioEncoder(base):  # type: ignore[valid-type, misc]
        def __call__(self, input_features: Any, feature_attention_mask: Any = None) -> Any:
            if input_features.shape[0] != 1:
                return super().__call__(input_features, feature_attention_mask)
            return encode(self, input_features, feature_attention_mask, dtype=getattr(mx, ACTIVATION_DTYPE))

    FastAudioEncoder.__name__ = f"Fast{base.__name__}"
    _FAST_CLASSES[base] = FastAudioEncoder
    return FastAudioEncoder


def encode(tower: Any, input_features: Any, feature_attention_mask: Any, *, dtype: Any) -> Any:
    """mlx-audio ``AudioEncoder.__call__`` for one item, with activations in ``dtype``."""
    import mlx.core as mx
    import mlx.nn as nn

    # Count the mask on the host. Callers build the mask from NumPy, so converting it back needs no GPU work, while
    # an MLX sum().item() would queue behind, and wait for, everything already on the GPU stream. A mask produced
    # by lazy GPU work would still be evaluated here.
    total = (
        int(np.asarray(feature_attention_mask).sum())
        if feature_attention_mask is not None
        else input_features.shape[-1]
    )
    chunks = math.ceil(total / CHUNK_FRAMES)
    # mlx-audio pads every chunk to the longest one, so a lone short chunk keeps its own width.
    width = CHUNK_FRAMES if chunks > 1 else total
    features = input_features[0, :, :total].astype(dtype)
    features = mx.pad(features, [(0, 0), (0, chunks * width - total)])
    x = features.reshape(features.shape[0], chunks, width).transpose(1, 0, 2)[..., None]
    for conv in (tower.conv2d1, tower.conv2d2, tower.conv2d3):
        x = nn.gelu(_conv3x3_stride2(conv, x))
    batch, freq, frames, channels = x.shape
    x = tower.conv_out(x.transpose(0, 2, 3, 1).reshape(batch, frames, channels * freq))
    # Positions restart in every chunk, as in mlx-audio.
    x = x + tower.positional_embedding(frames)[None].astype(dtype)
    last = _conv_output_frames(total - (chunks - 1) * CHUNK_FRAMES)
    hidden = x[chunks - 1, :last]
    if chunks > 1:
        hidden = mx.concatenate([x[: chunks - 1].reshape(-1, x.shape[-1]), hidden])
    length = hidden.shape[0]
    # Attention windows span n_window_infer feature frames, counted in post-convolution frames of a full chunk.
    window = frames * (tower.n_window_infer // (tower.n_window * 2))
    windows = math.ceil(length / window)
    hidden = mx.pad(hidden, [(0, windows * window - length), (0, 0)]).reshape(windows, window, -1)
    valid = (mx.arange(windows * window) < length).reshape(windows, 1, 1, window)
    mask = mx.where(valid, mx.array(0.0, dtype), mx.array(-1e9, dtype))
    for layer in tower.layers:
        hidden = layer(hidden, mask=mask)
    hidden = tower.ln_post(hidden.reshape(windows * window, -1)[:length])
    return tower.proj2(nn.gelu(tower.proj1(hidden)))


def _check_supported(tower: Any) -> None:
    """encode() hard-codes 100-frame chunks and three 3x3 stride-2 convolutions with padding 1."""
    if tower.n_window * 2 != CHUNK_FRAMES:
        raise ValueError(f"unsupported audio encoder n_window={tower.n_window}; expected {CHUNK_FRAMES // 2}")
    for conv in (tower.conv2d1, tower.conv2d2, tower.conv2d3):
        shape = conv.weight.shape
        if (shape[1], shape[2], conv.stride, conv.padding) != (3, 3, (2, 2), (1, 1)):
            raise ValueError(f"unsupported audio encoder convolution: {shape} stride {conv.stride}")


def _conv3x3_stride2(conv: Any, x: Any) -> Any:
    """``Conv2d(kernel_size=3, stride=2, padding=1)`` on NHWC input as one matmul over the 3x3 patches."""
    import mlx.core as mx

    batch, height, width, channels = x.shape
    out_h, out_w = (height - 1) // 2 + 1, (width - 1) // 2 + 1
    padded = mx.pad(x, [(0, 0), (1, 2 * out_h - height), (1, 2 * out_w - width), (0, 0)])
    patches = mx.concatenate(
        [padded[:, i : i + 2 * out_h : 2, j : j + 2 * out_w : 2, :] for i in range(3) for j in range(3)], axis=-1
    )
    # Conv2d weights are (out, kh, kw, in), the same (i, j, channel) order as the patches.
    weight = conv.weight.reshape(conv.weight.shape[0], -1).astype(x.dtype)
    y = patches.reshape(-1, 9 * channels) @ weight.T
    if "bias" in conv:
        y = y + conv.bias.astype(x.dtype)
    return y.reshape(batch, out_h, out_w, -1)


def _conv_output_frames(frames: int) -> int:
    for _ in range(3):
        frames = (frames - 1) // 2 + 1
    return frames
