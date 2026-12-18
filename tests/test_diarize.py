from __future__ import annotations

import os
import signal
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from voxis.audio import LoadedAudio
from voxis.diarize import (
    DiarizationCancelled,
    _parse_rttm_spans,
    _renumber_speakers,
    _run_sortformer,
    _sortformer_command,
    diarize_audio,
)
from voxis.diarize_refine import RefinementResult
from voxis.diarization_types import DiarizeSpan, Turn, format_timestamp, spans_payload, turns_payload


def test_format_timestamp_uses_hh_mm_ss() -> None:
    assert format_timestamp(12.9) == "00:00:12"
    assert format_timestamp(3671.2) == "01:01:11"


def test_diarization_payload_helpers_preserve_debug_json_contract() -> None:
    assert spans_payload([DiarizeSpan(start=1.2345, end=2.3456, speaker="SPEAKER_00")]) == [
        {"speaker": "SPEAKER_00", "start": 1.234, "end": 2.346}
    ]
    assert turns_payload([Turn(speaker="Alice", start=1.2345, end=2.3456, text="hello")]) == [
        {"speaker": "Alice", "start": 1.234, "end": 2.346, "text": "hello"}
    ]


def test_parse_rttm_spans_normalizes_speakers_and_skips_empty_segments() -> None:
    spans = _parse_rttm_spans(
        "SPEAKER f 1 1.000 1.000 <NA> <NA> speaker_3 <NA> <NA>\n"
        "SPEAKER f 1 0.000 0.500 <NA> <NA> speaker_1 <NA> <NA>\n"
        "SPEAKER f 1 2.000 0.000 <NA> <NA> speaker_1 <NA> <NA>\n"
        "\n"
    )

    assert [(span.start, span.end, span.speaker) for span in spans] == [
        (0.0, 0.5, "SPEAKER_01"),
        (1.0, 2.0, "SPEAKER_03"),
    ]


def test_parse_rttm_spans_rejects_truncated_lines() -> None:
    with pytest.raises(ValueError, match="RTTM line 1"):
        _parse_rttm_spans("SPEAKER f 1 0.0 1.0\n")


def test_renumber_speakers_orders_by_first_appearance() -> None:
    spans = _renumber_speakers(
        [
            DiarizeSpan(start=5.0, end=6.0, speaker="SPEAKER_00s0"),
            DiarizeSpan(start=0.0, end=1.0, speaker="SPEAKER_03"),
            DiarizeSpan(start=2.0, end=3.0, speaker="SPEAKER_00"),
        ]
    )

    assert [(span.start, span.speaker) for span in spans] == [
        (0.0, "SPEAKER_00"),
        (2.0, "SPEAKER_01"),
        (5.0, "SPEAKER_02"),
    ]


def test_diarizer_command_uses_hardcoded_production_config() -> None:
    command = _sortformer_command(Path("audio.wav"), Path("out.rttm"))

    assert command == [
        "fluidaudio",
        "nemotron3-diarize",
        "audio.wav",
        "--variant",
        "offline",
        "--output",
        "out.rttm",
    ]


def test_diarize_audio_runs_diarizer_executable_and_refines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "fluidaudio"
    executable.write_text(
        """#!/bin/sh
printf '%s\n' 'SPEAKER x 1 0.000 1.250 <NA> <NA> speaker_1 <NA> <NA>' > "$6"
echo runner-ok
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    audio_path = tmp_path / "audio.mp3"
    audio_path.write_bytes(b"fake audio")
    audio = LoadedAudio(
        path=audio_path,
        sample_rate_hz=16_000,
        waveform=np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32),
        duration_s=1.25,
    )

    seen: list[list[DiarizeSpan]] = []

    def fake_refine(spans, waveform, *, cancel=None):
        seen.append(spans)
        return RefinementResult(
            spans=[DiarizeSpan(start=s.start, end=s.end, speaker="merged") for s in spans],
            actions=["merge x->y"],
            piece_count=1,
            embedded_piece_count=0,
        )

    monkeypatch.setattr("voxis.diarize.refine_speakers", fake_refine)

    result = diarize_audio(audio)

    assert [(s.start, s.end, s.speaker) for s in seen[0]] == [(0.0, 1.25, "SPEAKER_01")]
    assert [(span.start, span.end, span.speaker) for span in result.spans] == [(0.0, 1.25, "SPEAKER_00")]
    assert result.command[:2] == ["fluidaudio", "nemotron3-diarize"]
    assert result.command[2].endswith("/diarizer_input.wav")
    assert result.command[2] != str(audio_path)
    assert result.runner["returncode"] == 0
    assert result.runner["stdout"] == "runner-ok"
    assert result.raw_payload["local_segment_count"] == 1
    assert result.raw_payload["refinement_actions"] == ["merge x->y"]


def test_diarize_audio_writes_mono_16khz_pcm_for_sortformer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    capture = tmp_path / "captured.wav"
    executable = tmp_path / "fluidaudio"
    executable.write_text(
        f"""#!/bin/sh
cp "$2" "{capture}"
: > "$6"
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin")
    source = tmp_path / "meeting.m4a"
    source.write_bytes(b"compressed input")
    audio = LoadedAudio(
        path=source,
        sample_rate_hz=16_000,
        waveform=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
        duration_s=3 / 16_000,
    )

    diarize_audio(audio)

    with wave.open(str(capture), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 16_000
        assert wav.getsampwidth() == 2
        assert wav.getnframes() == 3


def test_diarize_audio_reports_nonzero_sortformer_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "fluidaudio"
    executable.write_text(
        """#!/bin/sh
echo diarizer-boom >&2
exit 7
""",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    audio = LoadedAudio(
        path=tmp_path / "audio.wav",
        sample_rate_hz=16_000,
        waveform=np.zeros(0, dtype=np.float32),
        duration_s=0.0,
    )

    with pytest.raises(RuntimeError) as exc_info:
        diarize_audio(audio)

    assert "Diarizer failed with exit code 7: diarizer-boom" in str(exc_info.value)


def test_diarize_audio_requires_sortformer_output_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "fluidaudio"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    audio = LoadedAudio(
        path=tmp_path / "audio.wav",
        sample_rate_hz=16_000,
        waveform=np.zeros(0, dtype=np.float32),
        duration_s=0.0,
    )

    with pytest.raises(RuntimeError) as exc_info:
        diarize_audio(audio)

    assert "Diarizer did not write expected output" in str(exc_info.value)


def test_diarize_audio_missing_cli_error_points_to_readme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    audio = LoadedAudio(
        path=tmp_path / "audio.wav",
        sample_rate_hz=16_000,
        waveform=np.zeros(0, dtype=np.float32),
        duration_s=0.0,
    )

    with pytest.raises(RuntimeError) as exc_info:
        diarize_audio(audio)

    message = str(exc_info.value)
    assert "https://github.com/t1nkerr/voxis#diarization-setup" in message
    assert "`which fluidaudio`" in message
    assert "scripts/install_fluidaudio_cli.sh" not in message
    assert "uv run" not in message


def test_diarize_audio_times_out_hung_sortformer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "fluidaudio"
    executable.write_text("#!/bin/sh\n/bin/sleep 30\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("voxis.diarize.SORTFORMER_TIMEOUT_SECONDS", 0.2)
    audio = LoadedAudio(
        path=tmp_path / "audio.wav",
        sample_rate_hz=16_000,
        waveform=np.zeros(0, dtype=np.float32),
        duration_s=0.0,
    )

    with pytest.raises(RuntimeError) as exc_info:
        diarize_audio(audio)

    assert "Diarizer timed out after 0.2 seconds" in str(exc_info.value)


def _wait_for_pid(pid_file: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while not pid_file.exists() or not pid_file.read_text().strip():
        assert time.monotonic() < deadline, "fake Sortformer never started"
        time.sleep(0.01)
    return int(pid_file.read_text())


def _assert_gone(pid: int, timeout: float = 2.0) -> None:
    # A killed orphan is reaped by launchd/init, so allow a moment before it disappears.
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        assert time.monotonic() < deadline, f"process {pid} is still running"
        time.sleep(0.02)


def _fake_sortformer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> LoadedAudio:
    executable = tmp_path / "fluidaudio"
    executable.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")
    return LoadedAudio(
        path=tmp_path / "audio.wav",
        sample_rate_hz=16_000,
        waveform=np.zeros(16_000, dtype=np.float32),
        duration_s=1.0,
    )


def _diarize_in_thread(audio: LoadedAudio, cancel: threading.Event) -> tuple[threading.Thread, list[BaseException]]:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            diarize_audio(audio, cancel=cancel)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, errors


def test_diarize_audio_cancel_kills_running_sortformer_promptly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pid"
    audio = _fake_sortformer(tmp_path, monkeypatch, f"echo $$ > {pid_file}\nexec sleep 30")
    cancel = threading.Event()
    thread, errors = _diarize_in_thread(audio, cancel)
    pid = _wait_for_pid(pid_file)

    cancelled_at = time.monotonic()
    cancel.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert time.monotonic() - cancelled_at < 3
    assert len(errors) == 1 and isinstance(errors[0], DiarizationCancelled)
    _assert_gone(pid)


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
def test_diarize_audio_stop_kills_descendants_holding_its_pipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    # A wrapper that starts the real work as a child: killing only the wrapper would leave the child holding
    # stdout/stderr open, and cleanup would wait for it.
    pid_file = tmp_path / "pid"
    audio = _fake_sortformer(tmp_path, monkeypatch, f"sleep 30 &\necho $! > {pid_file}\nwait")
    if stop == "timeout":
        # Long enough for the wrapper to start its child and report it before the deadline.
        monkeypatch.setattr("voxis.diarize.SORTFORMER_TIMEOUT_SECONDS", 1.5)
    cancel = threading.Event()
    thread, errors = _diarize_in_thread(audio, cancel)
    child = _wait_for_pid(pid_file)

    stopped_at = time.monotonic()
    if stop == "cancel":
        cancel.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert time.monotonic() - stopped_at < 3
    expected = DiarizationCancelled if stop == "cancel" else RuntimeError
    assert len(errors) == 1 and isinstance(errors[0], expected)
    _assert_gone(child)


def test_diarize_audio_already_cancelled_does_not_write_audio_or_start_sortformer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = tmp_path / "started"
    audio = _fake_sortformer(tmp_path, monkeypatch, f"touch {started}")
    written: list[Path] = []
    monkeypatch.setattr("voxis.diarize._write_sortformer_wav", lambda audio, path: written.append(path))
    cancel = threading.Event()
    cancel.set()

    with pytest.raises(DiarizationCancelled):
        diarize_audio(audio, cancel=cancel)

    assert written == []
    assert not started.exists()


def test_interrupted_sortformer_kills_children_of_a_leader_that_already_exited(tmp_path: Path) -> None:
    # The leader exits at once, leaving a child that holds the pipes; Ctrl-C then arrives while output is being
    # read, after communicate() may already have reaped the leader.
    pid_file = tmp_path / "pid"
    command = ["/bin/sh", "-c", f"/bin/sleep 30 & echo $! > {pid_file}; exit 0"]

    def interrupt_once_child_runs() -> None:
        _wait_for_pid(pid_file)
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_once_child_runs).start()

    with pytest.raises(KeyboardInterrupt):
        _run_sortformer(command, cancel=None)

    _assert_gone(_wait_for_pid(pid_file))
