"""Decode real files with ffmpeg: resampling, exact channel averaging, read-chunk boundaries and errors."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from pytest import MonkeyPatch

from voxis import audio
from voxis.asr import profile_payload
from voxis.audio import load_audio_file

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)


def write_wav(path: Path, samples: np.ndarray, sample_rate_hz: int) -> Path:
    """Write float32 PCM (frames x channels) through ffmpeg so the test files are ordinary WAVs."""
    channels = samples.shape[1]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(sample_rate_hz), "-ac", str(channels), "-i", "-"]
        + ["-c:a", "pcm_f32le", str(path)],
        input=samples.astype("<f4").tobytes(),
        check=True,
    )
    return path


def tones(seconds: float, sample_rate_hz: int, *frequencies: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate_hz)) / sample_rate_hz
    return np.stack([amplitude * np.sin(2 * np.pi * f * t) for f in frequencies], axis=1)


@pytest.mark.parametrize("read_bytes", [audio.DECODE_READ_BYTES, 1001])
def test_stereo_is_resampled_and_averaged_not_summed(tmp_path: Path, monkeypatch: MonkeyPatch, read_bytes: int) -> None:
    # An odd read size splits frames across reads, which must not shift or drop samples.
    monkeypatch.setattr(audio, "DECODE_READ_BYTES", read_bytes)
    source = tones(2.0, 44_100, 440.0, 440.0)
    source[:, 1] *= 0.5
    path = write_wav(tmp_path / "stereo.wav", source, 44_100)

    loaded = load_audio_file(path, sample_rate_hz=16_000)

    assert loaded.waveform.dtype == np.float32
    assert len(loaded.waveform) == 32_000
    assert loaded.duration_s == pytest.approx(2.0)
    expected = 0.75 * 0.5 * np.sin(2 * np.pi * 440.0 * np.arange(32_000) / 16_000)
    middle = slice(1_000, 31_000)
    assert np.max(np.abs(loaded.waveform[middle] - expected[middle])) < 1e-3


def test_mono_keeps_its_level(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "mono.wav", tones(1.0, 16_000, 300.0, amplitude=0.9), 16_000)

    waveform = load_audio_file(path, sample_rate_hz=16_000).waveform

    assert len(waveform) == 16_000
    assert np.max(np.abs(waveform)) == pytest.approx(0.9, abs=1e-3)


def test_full_scale_stereo_does_not_exceed_full_scale(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "loud.wav", tones(1.0, 48_000, 200.0, 200.0, amplitude=0.99), 48_000)

    waveform = load_audio_file(path, sample_rate_hz=16_000).waveform

    assert np.max(np.abs(waveform)) <= 1.0


def test_non_audio_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "notes.wav"
    path.write_bytes(b"not audio")

    with pytest.raises(RuntimeError, match="ffprobe could not read"):
        load_audio_file(path, sample_rate_hz=16_000)


def test_missing_ffmpeg_raises_clear_error(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    path = write_wav(tmp_path / "mono.wav", tones(0.1, 16_000, 300.0), 16_000)
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)

    with pytest.raises(RuntimeError, match="ffprobe not found on PATH"):
        load_audio_file(path, sample_rate_hz=16_000)


def test_loads_first_audio_stream_even_when_another_is_default(tmp_path: Path) -> None:
    first = tones(1.0, 44_100, 440.0, 440.0)
    first[:, 1] *= 0.5
    stereo = write_wav(tmp_path / "first.wav", first, 44_100)
    mono = write_wav(tmp_path / "second.wav", tones(1.0, 16_000, 300.0, amplitude=0.9), 16_000)
    path = tmp_path / "two_streams.mka"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(stereo), "-i", str(mono), "-map", "0:a", "-map", "1:a"]
        + ["-c:a", "flac", "-disposition:a:0", "0", "-disposition:a:1", "default", str(path)],
        check=True,
    )

    waveform = load_audio_file(path, sample_rate_hz=16_000).waveform

    assert len(waveform) == 16_000
    assert np.max(np.abs(waveform[1_000:15_000])) == pytest.approx(0.75 * 0.5, abs=1e-2)


def test_loaded_audio_records_its_preprocessing(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "mono.wav", tones(0.1, 16_000, 300.0), 16_000)

    preprocessing = load_audio_file(path, sample_rate_hz=16_000).preprocessing

    assert preprocessing is not None
    assert preprocessing["policy_id"] == audio.AUDIO_PREPROCESSING_POLICY_ID
    assert preprocessing["downmix"] == "arithmetic_channel_mean"
    assert preprocessing["ffmpeg_version"]
    with_recipe = profile_payload(language="en", audio_preprocessing=preprocessing)
    assert with_recipe["audio_preprocessing"] == preprocessing
    assert with_recipe["profile_hash"] != profile_payload(language="en")["profile_hash"]


def fake_ffmpeg(tmp_path: Path, monkeypatch: MonkeyPatch, body: str) -> Path:
    """Use a scripted decoder in place of ffmpeg; ffprobe stays real so the channel count comes from a real file."""
    script = tmp_path / "fake_ffmpeg"
    script.write_text("#!/bin/sh\n" + body + "\n")
    script.chmod(0o755)
    real = audio._executable
    monkeypatch.setattr(audio, "_executable", lambda name: str(script) if name == "ffmpeg" else real(name))
    return write_wav(tmp_path / "stereo.wav", tones(0.1, 16_000, 300.0, 300.0), 16_000)


def test_failed_read_kills_and_reaps_the_decoder(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    pid_file = tmp_path / "pid"
    path = fake_ffmpeg(tmp_path, monkeypatch, f"echo $$ > {pid_file}; head -c 8000000 /dev/zero; exec sleep 60")

    def fail(*args: object, **kwargs: object) -> np.ndarray:
        raise ValueError("conversion failed")

    monkeypatch.setattr(audio.np, "frombuffer", fail)
    started = time.monotonic()
    with pytest.raises(ValueError, match="conversion failed"):
        load_audio_file(path, sample_rate_hz=16_000)

    assert time.monotonic() - started < 10
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_decoder_failure_after_partial_output_reports_bounded_error_tail(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    path = fake_ffmpeg(
        tmp_path,
        monkeypatch,
        "head -c 8000 /dev/zero; head -c 1000000 /dev/zero | tr '\\0' x >&2; echo ' corrupt frame' >&2; exit 1",
    )

    with pytest.raises(RuntimeError, match="ffmpeg could not decode") as error:
        load_audio_file(path, sample_rate_hz=16_000)

    assert str(error.value).endswith("corrupt frame")
    assert len(str(error.value)) < audio.DECODER_ERROR_TAIL_BYTES + 500


def test_incomplete_final_frame_raises(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    # Stereo frames are 8 bytes; 8 + 6 leaves part of a frame over.
    path = fake_ffmpeg(tmp_path, monkeypatch, "head -c 14 /dev/zero")

    with pytest.raises(RuntimeError, match="partial audio frame"):
        load_audio_file(path, sample_rate_hz=16_000)


def test_no_decoded_frames_raises(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    path = fake_ffmpeg(tmp_path, monkeypatch, "exit 0")

    with pytest.raises(RuntimeError, match="No audio decoded"):
        load_audio_file(path, sample_rate_hz=16_000)
