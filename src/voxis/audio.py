from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

AUDIO_SAMPLE_BYTES = 4
DECODE_READ_BYTES = 4 * 1024 * 1024
DECODER_ERROR_TAIL_BYTES = 4096
# The waveform depends on how the file is decoded, so the recipe is part of the ASR profile.
AUDIO_PREPROCESSING_POLICY_ID = "ffmpeg_first_stream_swr_channel_mean_v1"


@dataclass(frozen=True)
class LoadedAudio:
    path: Path
    sample_rate_hz: int
    waveform: np.ndarray
    duration_s: float
    preprocessing: dict[str, Any] | None = None


def load_audio_file(path: Path, *, sample_rate_hz: int) -> LoadedAudio:
    waveform = _decode_mono_float32(path, sample_rate_hz=sample_rate_hz)
    return LoadedAudio(
        path=path,
        sample_rate_hz=sample_rate_hz,
        waveform=waveform,
        duration_s=len(waveform) / sample_rate_hz,
        preprocessing=audio_preprocessing_payload(),
    )


def audio_preprocessing_payload() -> dict[str, Any]:
    return {
        "policy_id": AUDIO_PREPROCESSING_POLICY_ID,
        "stream": "first_audio_stream",
        "resampler": "ffmpeg_swr_default",
        "downmix": "arithmetic_channel_mean",
        "sample_format": "f32le",
        "ffmpeg_version": _ffmpeg_version(),
    }


def _ffmpeg_version() -> str | None:
    result = subprocess.run([_executable("ffmpeg"), "-version"], capture_output=True, check=False)
    words = result.stdout.decode(errors="replace").split()
    # The first line reads "ffmpeg version <version> Copyright ...".
    return words[2] if result.returncode == 0 and len(words) > 2 and words[1] == "version" else None


def _decode_mono_float32(path: Path, *, sample_rate_hz: int) -> np.ndarray:
    """Decode the first audio stream at ``sample_rate_hz``, averaging its channels into mono float32.

    ffmpeg resamples while it decodes and streams the result, so memory stays near the size of the output; decoding
    the whole file at its native rate first needed over 30 GB for a 6.5 h stereo episode. Channels are averaged here
    rather than with ``-ac 1``, whose stereo downmix sums both channels at -3 dB and can exceed full scale.
    """
    channels = _audio_channels(path)
    frame_bytes = AUDIO_SAMPLE_BYTES * channels
    command = [
        _executable("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ar",
        str(sample_rate_hz),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    parts: list[np.ndarray] = []
    pending = b""
    with tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr) as process:
            assert process.stdout is not None
            try:
                while chunk := process.stdout.read(DECODE_READ_BYTES):
                    chunk = pending + chunk
                    usable = len(chunk) - len(chunk) % frame_bytes
                    pending = chunk[usable:]
                    frames = np.frombuffer(chunk[:usable], dtype="<f4").reshape(-1, channels)
                    parts.append(frames.mean(axis=1, dtype=np.float32))
            except BaseException:
                # Popen's exit only waits, so a failed read would block on a decoder that is still running.
                process.kill()
                process.wait()
                raise
        if process.returncode != 0:
            detail = _tail(stderr)
            raise RuntimeError(f"ffmpeg could not decode {path}: {detail or f'exit code {process.returncode}'}")
    if pending:
        raise RuntimeError(f"ffmpeg returned a partial audio frame for {path}")
    waveform = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if waveform.size == 0:
        raise RuntimeError(f"No audio decoded from {path}")
    return waveform


def _tail(handle: IO[bytes]) -> str:
    """The end of a decoder's error log, without reading all of a long one."""
    size = handle.seek(0, 2)
    handle.seek(max(0, size - DECODER_ERROR_TAIL_BYTES))
    return handle.read().decode(errors="replace").strip()


def _audio_channels(path: Path) -> int:
    command = [
        _executable("ffprobe"),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=channels",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"ffprobe could not read {path}: {detail or f'exit code {result.returncode}'}")
    streams = json.loads(result.stdout or b"{}").get("streams") or []
    if not streams or int(streams[0].get("channels") or 0) < 1:
        raise RuntimeError(f"No audio stream found in {path}")
    return int(streams[0]["channels"])


def _executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} not found on PATH; install it with: brew install ffmpeg")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def json_time(value: float) -> float:
    return round(float(value), 3)


def provider_segment_payload(segment: Any) -> dict[str, Any]:
    return {
        "text": str(segment["text"]),
        "start": json_time(float(segment["start"])),
        "end": json_time(float(segment["end"])),
        "language": str(segment["language"]),
    }
