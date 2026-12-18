from __future__ import annotations

import os
import re
import signal
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxis.audio import LoadedAudio
from voxis.diarization_types import DiarizeSpan
from voxis.diarize_refine import EMBEDDING_MODEL_ID, RefinementCancelled, refine_speakers

DIARIZATION_BACKEND_ID = "nemotron3"
DIARIZER_VARIANT = "offline"
DIARIZATION_MODEL_ID = f"FluidAudio Nemotron 3 Diarization ({DIARIZER_VARIANT}) + {EMBEDDING_MODEL_ID} refinement"
SORTFORMER_EXECUTABLE = "fluidaudio"
SORTFORMER_INSTALL_HINT = (
    "Diarizer executable not found. Install the FluidAudio CLI as `fluidaudio` on PATH "
    "(see https://github.com/t1nkerr/voxis#diarization-setup), then verify with `which fluidaudio`."
)
SORTFORMER_TIMEOUT_SECONDS = 3600
SORTFORMER_POLL_SECONDS = 0.5
# After the process group is killed, output still held open by an escaped descendant is abandoned after this long.
SORTFORMER_DRAIN_SECONDS = 2.0
SORTFORMER_SAMPLE_RATE_HZ = 16_000
SORTFORMER_SPEAKER_RE = re.compile(r"(?:speaker\s*)?(\d+)$", re.IGNORECASE)


class DiarizationCancelled(RuntimeError):
    """Diarization was stopped because the caller no longer needs its result."""


@dataclass(frozen=True)
class DiarizationResult:
    backend: str
    model: str
    spans: list[DiarizeSpan]
    command: list[str]
    runtime_seconds: float
    runner: dict[str, Any]
    raw_payload: dict[str, Any]


def diarize_audio(audio: LoadedAudio, *, cancel: threading.Event | None = None) -> DiarizationResult:
    """Run the production diarizer: FluidAudio Nemotron 3 (offline) then speaker-embedding refinement.

    Setting ``cancel`` kills the diarizer process (or stops refinement) and raises DiarizationCancelled.
    """

    executable = SORTFORMER_EXECUTABLE
    if shutil.which(executable) is None:
        raise RuntimeError(SORTFORMER_INSTALL_HINT)

    with tempfile.TemporaryDirectory(prefix="voxis-diarize-") as tmp:
        wav_path = Path(tmp) / "diarizer_input.wav"
        raw_path = Path(tmp) / "diarizer_raw.rttm"
        command = _sortformer_command(wav_path, raw_path)
        _raise_if_cancelled(cancel, command)
        _write_sortformer_wav(audio, wav_path)
        _raise_if_cancelled(cancel, command)
        started = time.perf_counter()
        completed = _run_sortformer(command, cancel=cancel)
        if completed.returncode != 0:
            stderr = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"Diarizer failed with exit code {completed.returncode}: {stderr[:1000]}")
        if not raw_path.exists():
            raise RuntimeError(f"Diarizer did not write expected output: {raw_path}")
        local_spans = _parse_rttm_spans(raw_path.read_text(encoding="utf-8"))

    try:
        refinement = refine_speakers(local_spans, audio.waveform, cancel=cancel)
    except RefinementCancelled as exc:
        raise DiarizationCancelled(str(exc)) from exc
    runtime_seconds = time.perf_counter() - started
    spans = _renumber_speakers(refinement.spans)
    raw_payload = {
        "local_segment_count": len(local_spans),
        "local_speaker_count": len({span.speaker for span in local_spans}),
        "refined_speaker_count": len({span.speaker for span in spans}),
        "refinement_actions": refinement.actions,
        "refinement_piece_count": refinement.piece_count,
        "refinement_embedded_piece_count": refinement.embedded_piece_count,
    }
    return DiarizationResult(
        backend=DIARIZATION_BACKEND_ID,
        model=DIARIZATION_MODEL_ID,
        spans=spans,
        command=command,
        runtime_seconds=runtime_seconds,
        runner={
            "executable": executable,
            "returncode": completed.returncode,
            "stderr": completed.stderr.strip(),
            "stdout": completed.stdout.strip(),
        },
        raw_payload=raw_payload,
    )


def _run_sortformer(command: list[str], *, cancel: threading.Event | None) -> subprocess.CompletedProcess[str]:
    """Run Sortformer to completion, killing it on timeout, on cancel, or if the caller is interrupted.

    Sortformer runs in its own process group, so cleanup kills anything it started too, and cleanup never waits
    long for output pipes a descendant might still hold.
    """
    deadline = time.monotonic() + SORTFORMER_TIMEOUT_SECONDS
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    finished = False
    try:
        while True:
            try:
                wait = min(SORTFORMER_POLL_SECONDS, max(0.0, deadline - time.monotonic()))
                stdout, stderr = process.communicate(timeout=wait)
                finished = True
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                _raise_if_cancelled(cancel, command)
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Diarizer timed out after {SORTFORMER_TIMEOUT_SECONDS} seconds: {command[0]}"
                    ) from None
    finally:
        # Not returncode: an interrupted communicate() can reap a leader that exited while its children run on.
        if not finished:
            _kill_process_group(process)


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    # The group id is the leader's pid. It cannot name another group while the leader is unreaped or any of its
    # descendants are still in the group, which are the cases this kill is for; once the group is empty, the only
    # risk is the pid having been recycled into a new group leader in the moments since, which is accepted.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    try:
        process.communicate(timeout=SORTFORMER_DRAIN_SECONDS)
    except subprocess.TimeoutExpired:
        # A descendant left the group and still holds the pipes; stop reading rather than wait on it.
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def _raise_if_cancelled(cancel: threading.Event | None, command: list[str]) -> None:
    if cancel is not None and cancel.is_set():
        raise DiarizationCancelled(f"Diarizer was cancelled: {command[0]}")


def _sortformer_command(audio_path: Path, output_path: Path) -> list[str]:
    return [
        SORTFORMER_EXECUTABLE,
        "nemotron3-diarize",
        str(audio_path),
        "--variant",
        DIARIZER_VARIANT,
        "--output",
        str(output_path),
    ]


def _parse_rttm_spans(text: str) -> list[DiarizeSpan]:
    remap: dict[str, str] = {}
    spans: list[DiarizeSpan] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields or fields[0] != "SPEAKER":
            continue
        if len(fields) < 8:
            raise ValueError(f"RTTM line {line_number} has {len(fields)} fields; expected at least 8")
        start, duration = float(fields[3]), float(fields[4])
        if duration <= 0:
            continue
        speaker = _normalize_sortformer_speaker(fields[7], remap)
        spans.append(DiarizeSpan(start=start, end=start + duration, speaker=speaker))
    return sorted(spans, key=lambda span: (span.start, span.end, span.speaker))


def _renumber_speakers(spans: list[DiarizeSpan]) -> list[DiarizeSpan]:
    """Name speakers SPEAKER_00, SPEAKER_01, ... in order of first appearance."""
    ordered = sorted(spans, key=lambda span: (span.start, span.end, span.speaker))
    names: dict[str, str] = {}
    for span in ordered:
        names.setdefault(span.speaker, f"SPEAKER_{len(names):02d}")
    return [DiarizeSpan(start=span.start, end=span.end, speaker=names[span.speaker]) for span in ordered]


def _write_sortformer_wav(audio: LoadedAudio, path: Path) -> None:
    if audio.sample_rate_hz != SORTFORMER_SAMPLE_RATE_HZ:
        raise ValueError(f"Sortformer input must be {SORTFORMER_SAMPLE_RATE_HZ} Hz; got {audio.sample_rate_hz} Hz")
    pcm = (np.clip(audio.waveform, -1.0, 1.0) * np.iinfo(np.int16).max).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SORTFORMER_SAMPLE_RATE_HZ)
        wav.writeframes(pcm.tobytes())


def _normalize_sortformer_speaker(raw_speaker: str, remap: dict[str, str]) -> str:
    match = SORTFORMER_SPEAKER_RE.search(raw_speaker.strip())
    if match:
        return f"SPEAKER_{int(match.group(1)):02d}"
    if raw_speaker not in remap:
        remap[raw_speaker] = f"SPEAKER_{len(remap):02d}"
    return remap[raw_speaker]
