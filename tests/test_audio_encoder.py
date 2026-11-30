"""Check voxis.audio_encoder against mlx-audio's AudioEncoder on a tiny random encoder.

In float32 the rewrite must compute the same function as mlx-audio for every chunk/window shape: lone short chunks,
exact chunk multiples, a partial last chunk, and inputs spanning several attention windows. The tests run on the
CPU: MLX's float32 GPU matmul rounds at about bfloat16 precision on recent Apple GPUs, which would hide small
indexing errors behind loose tolerances.
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_map
from mlx_audio.stt.models.qwen3_asr.config import AudioEncoderConfig
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import AudioEncoder

from voxis import audio_encoder


@pytest.fixture(autouse=True)
def _cpu() -> object:
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    # Fused CPU kernels are compiled with the system C++ toolchain, which is not always installed.
    mx.disable_compile()
    yield
    mx.enable_compile()
    mx.set_default_device(previous)


def _tower(seed: int = 0) -> AudioEncoder:
    mx.random.seed(seed)
    tower = AudioEncoder(
        AudioEncoderConfig(
            num_mel_bins=128,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            d_model=32,
            output_dim=24,
            downsample_hidden_size=8,
        )
    )
    mx.eval(tower.parameters())
    return tower


def _features(frames: int, padded_frames: int | None = None, seed: int = 1) -> tuple[mx.array, mx.array]:
    rng = np.random.default_rng(seed)
    padded_frames = padded_frames or frames
    features = np.zeros((1, 128, padded_frames), np.float32)
    features[:, :, :frames] = rng.standard_normal((1, 128, frames))
    mask = np.zeros((1, padded_frames), np.int32)
    mask[:, :frames] = 1
    return mx.array(features), mx.array(mask)


# 40/99: one short chunk; 100/300: exact chunks; 101/250: partial last chunk; 1000: 130 frames over two
# 104-frame attention windows; 1650: 214 frames, three windows with a short last one.
@pytest.mark.parametrize("frames", [1, 40, 99, 100, 101, 250, 300, 1000, 1650])
def test_float32_matches_mlx_audio(frames: int) -> None:
    tower = _tower()
    features, mask = _features(frames)

    expected = tower(features, mask)
    actual = audio_encoder.encode(tower, features, mask, dtype=mx.float32)

    assert actual.shape == expected.shape
    np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5, atol=1e-5)


def test_ignores_masked_padding_frames() -> None:
    tower = _tower()
    features, mask = _features(250, padded_frames=400)
    unpadded, unpadded_mask = _features(250)

    expected = tower(unpadded, unpadded_mask)
    actual = audio_encoder.encode(tower, features, mask, dtype=mx.float32)

    np.testing.assert_allclose(np.array(actual), np.array(expected), rtol=1e-5, atol=1e-5)


def test_installed_encoder_runs_bfloat16_and_stays_close() -> None:
    tower = _tower()
    # The released checkpoints store the encoder in bfloat16; mlx-audio then runs it with float32 activations.
    tower.update(tree_map(lambda weight: weight.astype(mx.bfloat16), tower.parameters()))
    features, mask = _features(1000)
    expected = tower(features, mask)
    model = SimpleNamespace(audio_tower=tower)

    audio_encoder.install_fast_audio_encoder(model)
    audio_encoder.install_fast_audio_encoder(model)
    actual = tower(features, mask)

    assert isinstance(tower, AudioEncoder)
    assert type(tower).__mro__[1] is AudioEncoder
    assert actual.dtype == mx.bfloat16
    np.testing.assert_allclose(np.array(actual.astype(mx.float32)), np.array(expected), rtol=0.05, atol=0.05)


def test_batched_input_keeps_mlx_audio_forward() -> None:
    tower = _tower()
    first, first_mask = _features(250, seed=1)
    second, second_mask = _features(250, seed=2)
    features = mx.concatenate([first, second])
    mask = mx.concatenate([first_mask, second_mask])
    expected = tower(features, mask)

    audio_encoder.install_fast_audio_encoder(SimpleNamespace(audio_tower=tower))

    np.testing.assert_array_equal(np.array(tower(features, mask)), np.array(expected))


def test_install_rejects_other_encoders() -> None:
    with pytest.raises(TypeError, match="AudioEncoder"):
        audio_encoder.install_fast_audio_encoder(SimpleNamespace(audio_tower=object()))


def test_install_rejects_unsupported_chunking() -> None:
    tower = _tower()
    tower.n_window = 25

    with pytest.raises(ValueError, match="n_window"):
        audio_encoder.install_fast_audio_encoder(SimpleNamespace(audio_tower=tower))
    assert type(tower) is AudioEncoder


def test_profile_records_encoder_policy() -> None:
    from voxis.asr import profile_payload

    payload = profile_payload(language="zh")

    assert payload["audio_encoder"] == {
        "policy_id": audio_encoder.POLICY_ID,
        "activation_dtype": "bfloat16",
    }
