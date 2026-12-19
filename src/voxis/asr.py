from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from voxis.asr_terms import (
    PromptEchoResult,
    TermExtractionResult,
    asr_prompt_payload,
    detect_prompt_echo,
    extract_terms,
    global_terms,
    prompt_echo_payload,
    prompt_echo_tail_start,
    prompt_terms,
    system_prompt_from_terms,
    term_extraction_payload,
)
from voxis.audio import LoadedAudio, json_time, provider_segment_payload, sha256_text
from voxis.align_pipeline import AlignRequest, align_segments
from voxis.audio_encoder import audio_encoder_payload, install_fast_audio_encoder
from voxis.config import VoxisConfig

ASR_MODEL_ID = "mlx-community/Qwen3-ASR-1.7B-8bit"
ALIGNER_MODEL_ID = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
SAMPLE_RATE_HZ = 16_000
CHUNK_DURATION_SECONDS = 60.0
# Per-chunk generation cap. Observed speech peaks near 6 tokens/s (Chinese ~350 chars/min), so 32 tokens/s leaves
# ~5x headroom while bounding the tokens a looping chunk can generate, instead of sharing one whole-file budget.
MAX_TOKENS_PER_SECOND = 32.0
MIN_CHUNK_MAX_TOKENS = 256
DEGENERATION_RETRY_CHUNK_DURATION_SECONDS = 30.0
# A part still flagged after the 30 s retry is re-decoded with these shorter chunks, in order.
DEGENERATION_RETRY_CHUNK_DURATIONS_SECONDS = (DEGENERATION_RETRY_CHUNK_DURATION_SECONDS, 15.0, 8.0)
DEGENERATION_RETRY_MAX_COVERAGE_GAP_SECONDS = 0.1
DEGENERATION_RETRY_MAX_TOTAL_UNCOVERED_SECONDS = 0.1
DEGENERATION_MIN_DURATION_SECONDS = 10.0
DEGENERATION_MIN_TEXT_CHARS = 1_000
DEGENERATION_MIN_CHARS_PER_SECOND = 50.0
DEGENERATION_MAX_LOOP_UNIT_CHARS = 32
DEGENERATION_MIN_REPEATED_SEQUENCE_COVERAGE = 0.8
DEGENERATION_POLICY_ID = "asr_segment_degeneration_guard_v1"
TRUNCATION_MIN_GAP_SECONDS = 120.0
TRUNCATION_GAP_RATIO = 0.2
PROFILE_ID = "qwen3_asr_forced_aligner_v2"
# --language auto: Qwen3-ASR would otherwise detect the language on the first chunk and pin it for the whole file.
# Pinning English on Chinese or Chinese-English speech makes it translate the Chinese into English (and loop), while
# pinning Chinese on English speech costs little. Its detected language label is unreliable on code-switched speech
# (mostly-Chinese chunks often come out labelled English), but the text it writes is not, so a short unpinned probe of
# evenly spaced chunks decides: Chinese when Chinese characters make up enough of the probe text.
AUTO_LANGUAGE_POLICY_ID = "asr_file_language_probe_v1"
AUTO_LANGUAGE_PROBE_CHUNKS = 8
AUTO_LANGUAGE_PROBE_MAX_TOKENS = 64
AUTO_LANGUAGE_CHINESE_MIN_SHARE = 0.1
# The probe reads Qwen3-ASR's language names, but the file is pinned with the CLI code. On code-switched speech a
# "language Chinese" prompt still let Qwen3-ASR translate some Chinese into English, while "language zh" (what
# --language zh has always sent) kept it, so Chinese and English pin as their codes; other languages keep the name.
PROMPT_CODES = {"Chinese": "zh", "English": "en"}
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
ProgressCallback = Callable[[str, str, dict[str, Any]], None]


def resolve_probe_language(
    probes: list[tuple[str, str]], *, supported: frozenset[str] | None = None
) -> tuple[str | None, float | None]:
    """Choose the file language from probe ``(detected language, text)`` pairs; returns (language, Chinese share).

    Only probes that wrote text vote, with a label in ``supported`` when given: mlx-audio labels output without a
    language marker English, so a silent chunk must not count as an English vote. A detected language other than
    Chinese or English that wins the label vote is kept (kanji alone must not turn Japanese into Chinese). Otherwise
    Chinese wins once Chinese characters reach the minimum share of the probe's Chinese characters plus Latin words,
    and the label vote decides the rest.
    """
    probes = [(lang, text) for lang, text in probes if text.strip()]
    labels = Counter(
        lang for lang, _ in probes if lang and lang.lower() != "none" and (supported is None or lang in supported)
    )
    text = " ".join(text for _, text in probes)
    cjk = len(_CJK_CHAR.findall(text))
    latin = len(_LATIN_WORD.findall(text))
    share = cjk / (cjk + latin) if cjk + latin else None
    if not labels:
        return None, share
    top = labels.most_common(1)[0][0]
    if top not in {"Chinese", "English"}:
        return top, share
    if share is not None and share >= AUTO_LANGUAGE_CHINESE_MIN_SHARE:
        return "Chinese", share
    return top, share


@dataclass(frozen=True)
class AsrResult:
    text: str
    language: str
    audio_duration_s: float
    terms: tuple[str, ...]
    profile: dict[str, Any]
    segments: list[dict[str, Any]]
    words: list[dict[str, Any]]
    alignment_errors: list[dict[str, str]]
    term_extraction: TermExtractionResult
    prompt_echo: PromptEchoResult
    prompt_echo_trimmed_segment_count: int
    degeneration_retries: list[dict[str, Any]]
    # How --language auto chose the file language; None when the language was given.
    language_selection: dict[str, Any] | None = None


def transcribe_audio(
    audio: LoadedAudio,
    *,
    context: str | None,
    language: str,
    config: VoxisConfig,
    progress: ProgressCallback | None = None,
    require_complete_alignment: bool = False,
) -> AsrResult:
    term_extraction = extract_terms(context, config=config)
    terms = prompt_terms(term_extraction.terms, config=config)
    waveform = audio.waveform

    system_prompt = system_prompt_from_terms(terms, config=config)

    _emit_progress(
        progress,
        "asr",
        "started",
        language=language,
        chunk_duration_seconds=CHUNK_DURATION_SECONDS,
        max_tokens_per_second=MAX_TOKENS_PER_SECOND,
        asr_prompt_term_count=len(terms),
        max_batch=config.asr_max_batch,
    )
    language_selection: dict[str, Any] | None = None
    asr_language = language
    try:
        if language == "auto":
            resolved, language_selection = _probe_language(waveform, max_batch=config.asr_max_batch, progress=progress)
            asr_language = PROMPT_CODES.get(resolved, resolved) if resolved else language
        asr_output = _generate_chunked_asr(
            waveform,
            language=asr_language,
            chunk_duration=CHUNK_DURATION_SECONDS,
            system_prompt=system_prompt,
            progress=progress,
            max_batch=config.asr_max_batch,
        )
    except Exception as exc:
        _emit_progress(progress, "asr", "failed", error_type=type(exc).__name__, error_message=str(exc))
        raise

    segments = asr_output.segments
    prompt_echo = detect_prompt_echo(segments, terms)
    prompt_echo_trimmed_segment_count = 0
    if system_prompt is not None and prompt_echo.status == "detected":
        tail_start = prompt_echo_tail_start(prompt_echo)
        if tail_start is None:
            _emit_progress(
                progress,
                "asr",
                "failed",
                reason="prompt_echo_outside_tail",
                suspect_segment_count=len(prompt_echo.suspect_segments),
                suspect_segment_indexes=[segment.index for segment in prompt_echo.suspect_segments],
                term_only_segment_indexes=list(prompt_echo.term_only_segment_indexes),
                segment_count=prompt_echo.segment_count,
            )
            raise RuntimeError("ASR prompt echo detected outside contiguous tail")
        if tail_start == 0:
            _emit_progress(
                progress,
                "asr",
                "failed",
                reason="prompt_echo_all_segments",
                suspect_segment_count=len(prompt_echo.suspect_segments),
            )
            raise RuntimeError("ASR output contains only prompt echo")
        prompt_echo_trimmed_segment_count = len(segments) - tail_start
        segments = segments[:tail_start]
        _emit_progress(
            progress,
            "asr",
            "prompt_echo_trimmed",
            suspect_segment_count=len(prompt_echo.suspect_segments),
            trimmed_segment_count=prompt_echo_trimmed_segment_count,
        )
    segments, degeneration_retries = _recover_degenerate_segments(
        segments,
        capped_segment_indices=asr_output.capped_segment_indices,
        waveform=waveform,
        language=asr_language,
        progress=progress,
        max_batch=config.asr_max_batch,
    )
    truncation_gap = _truncation_gap_seconds(segments, audio_duration_s=audio.duration_s)
    if truncation_gap is not None:
        _emit_progress(
            progress,
            "asr",
            "failed",
            reason="transcript_truncated",
            audio_duration_s=round(audio.duration_s, 3),
            last_segment_end_s=round(float(segments[-1]["end"]), 3),
            uncovered_tail_s=round(truncation_gap, 3),
        )
        raise RuntimeError(
            "ASR transcript appears truncated: segments end "
            f"{float(segments[-1]['end']):.1f}s into {audio.duration_s:.1f}s of audio, leaving "
            f"{truncation_gap:.1f}s uncovered."
        )
    primary_language = segments[0]["language"] if segments else "unknown"
    _emit_progress(
        progress,
        "asr",
        "done",
        detected_language=str(primary_language),
        segment_count=len(segments),
        transcript_chars=len(_segments_text(segments)),
        degeneration_retry_count=len(degeneration_retries),
    )

    _emit_progress(progress, "alignment", "started", segment_count=len(segments))
    try:
        aligner = _load_aligner_model()
        words: list[dict[str, Any]] = []
        alignment_errors: list[dict[str, str]] = []

        requests = []
        for segment in segments:
            start_sample = max(0, int(float(segment["start"]) * SAMPLE_RATE_HZ))
            end_sample = min(len(waveform), max(start_sample, int(float(segment["end"]) * SAMPLE_RATE_HZ)))
            requests.append(
                AlignRequest(
                    audio=np.asarray(waveform[start_sample:end_sample]),
                    text=str(segment["text"]),
                    language=str(segment["language"]),
                )
            )
        for segment, aligned in zip(segments, align_segments(aligner, requests), strict=True):
            start = float(segment["start"])
            if isinstance(aligned, Exception):
                alignment_errors.append(
                    {
                        "segment_start": str(segment["start"]),
                        "segment_end": str(segment["end"]),
                        "error_type": type(aligned).__name__,
                        "error_message": str(aligned),
                    }
                )
                continue
            items = _alignment_items(aligned)
            surfaces = _surface_words(str(segment["text"]), [str(item.text) for item in items])
            for index, item in enumerate(items):
                text, space_before = surfaces[index] if surfaces is not None else (str(item.text), None)
                if space_before is None:
                    space_before = bool(words) and _ascii_word_boundary(words[-1]["text"], text)
                words.append(
                    {
                        "text": text,
                        "start": json_time(float(item.start_time) + start),
                        "end": json_time(float(item.end_time) + start),
                        "space_before": space_before,
                    }
                )
    except Exception as exc:
        _emit_progress(progress, "alignment", "failed", error_type=type(exc).__name__, error_message=str(exc))
        raise

    if require_complete_alignment and alignment_errors:
        first_error = alignment_errors[0]
        _emit_progress(
            progress,
            "alignment",
            "failed",
            reason="unresolved_segment_errors",
            error_count=len(alignment_errors),
            first_error=first_error,
        )
        raise RuntimeError(
            f"forced alignment failed for {len(alignment_errors)} segment(s); "
            "diarization requires complete word timestamps"
        )
    _emit_progress(progress, "alignment", "done", word_count=len(words), error_count=len(alignment_errors))
    return AsrResult(
        text=_segments_text(segments),
        language=str(primary_language),
        audio_duration_s=audio.duration_s,
        terms=terms,
        profile=profile_payload(
            language=language,
            terms=terms,
            term_extraction=term_extraction,
            prompt_echo=prompt_echo,
            prompt_echo_trimmed_segment_count=prompt_echo_trimmed_segment_count,
            degeneration_retry_count=len(degeneration_retries),
            config=config,
            decode_engine=asr_output.decode_engine,
            audio_preprocessing=audio.preprocessing,
        ),
        segments=segments,
        words=words,
        alignment_errors=alignment_errors,
        term_extraction=term_extraction,
        prompt_echo=prompt_echo,
        prompt_echo_trimmed_segment_count=prompt_echo_trimmed_segment_count,
        degeneration_retries=degeneration_retries,
        language_selection=language_selection,
    )


def _recover_degenerate_segments(
    segments: list[dict[str, Any]],
    *,
    capped_segment_indices: frozenset[int],
    waveform: Any,
    language: str,
    progress: ProgressCallback | None,
    max_batch: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recovered: list[dict[str, Any]] = []
    retries: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        initial_metrics = _segment_degeneration_metrics(segment, token_cap_hit=index in capped_segment_indices)
        if not initial_metrics["suspect"]:
            recovered.append(segment)
            continue

        _emit_progress(
            progress,
            "asr",
            "degenerate_segment_detected",
            attempt="initial",
            segment_index=index,
            metrics=initial_metrics,
        )
        start = float(segment["start"])
        end = float(segment["end"])
        replacement = _retry_span(
            start,
            end,
            segment_index=index,
            initial_metrics=initial_metrics,
            chunk_durations=DEGENERATION_RETRY_CHUNK_DURATIONS_SECONDS,
            waveform=waveform,
            language=language,
            progress=progress,
            max_batch=max_batch,
            retries=retries,
            first_tier=True,
        )
        recovered.extend(replacement)
    return recovered, retries


def _retry_span(
    start: float,
    end: float,
    *,
    segment_index: int,
    initial_metrics: dict[str, Any],
    chunk_durations: tuple[float, ...],
    waveform: Any,
    language: str,
    progress: ProgressCallback | None,
    max_batch: int,
    retries: list[dict[str, Any]],
    first_tier: bool = False,
) -> list[dict[str, Any]]:
    """Re-decode a flagged span without the context prompt; re-decode any still-flagged part with shorter chunks.

    Each tier must cover its span completely, and every segment it keeps must pass the degeneration guard. A part
    that is still flagged after the shortest tier fails the run, as before. The first tier always runs (it drops
    the context prompt); a later tier whose chunk is not shorter than its span is skipped, because it would decode
    the same prompt-free single chunk again. If that leaves no tier, the part has already failed its last possible
    decode and the run fails.
    """
    chunk_duration, *finer = chunk_durations
    finer_tiers = tuple(finer)
    if not first_tier and end - start <= chunk_duration:
        if not finer_tiers:
            _emit_progress(
                progress,
                "asr",
                "failed",
                reason="degenerate_segment",
                segment_index=segment_index,
                initial_metrics=initial_metrics,
            )
            raise RuntimeError(f"ASR degenerate segment persisted after retry at {start:.3f}-{end:.3f}s")
        return _retry_span(
            start,
            end,
            segment_index=segment_index,
            initial_metrics=initial_metrics,
            chunk_durations=finer_tiers,
            waveform=waveform,
            language=language,
            progress=progress,
            max_batch=max_batch,
            retries=retries,
        )
    start_sample = max(0, int(start * SAMPLE_RATE_HZ))
    end_sample = min(len(waveform), max(start_sample, int(end * SAMPLE_RATE_HZ)))
    _emit_progress(
        progress,
        "asr",
        "segment_retry_started",
        segment_index=segment_index,
        segment_start=json_time(start),
        segment_end=json_time(end),
        chunk_duration_seconds=chunk_duration,
        max_tokens_per_second=MAX_TOKENS_PER_SECOND,
        context_prompt=False,
        metrics=initial_metrics,
    )
    try:
        retry_output = _generate_chunked_asr(
            waveform[start_sample:end_sample],
            language=language,
            chunk_duration=chunk_duration,
            system_prompt=None,
            progress=None,
            max_batch=max_batch,
        )
    except Exception as exc:
        _emit_progress(
            progress,
            "asr",
            "failed",
            reason="degenerate_segment",
            segment_index=segment_index,
            retry_error_type=type(exc).__name__,
            retry_error_message=str(exc),
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise RuntimeError(f"ASR degenerate segment retry failed at {start:.3f}-{end:.3f}s") from exc

    replacement, replacement_capped = _offset_retry_segments(
        retry_output.segments,
        capped_indices=retry_output.capped_segment_indices,
        offset_seconds=start,
        duration_seconds=end - start,
    )
    retry_metrics = [
        _segment_degeneration_metrics(item, token_cap_hit=capped)
        for item, capped in zip(replacement, replacement_capped, strict=True)
    ]
    coverage_metrics = _retry_coverage_metrics(replacement, span_start=start, span_end=end)
    retries.append(
        {
            "segment_index": segment_index,
            "segment_start": json_time(start),
            "segment_end": json_time(end),
            "chunk_duration_seconds": chunk_duration,
            "initial_metrics": initial_metrics,
            "retry_metrics": retry_metrics,
            "coverage_metrics": coverage_metrics,
            "replacement_segment_count": len(replacement),
        }
    )
    _emit_progress(
        progress,
        "asr",
        "segment_retry_done",
        segment_index=segment_index,
        chunk_duration_seconds=chunk_duration,
        replacement_segment_count=len(replacement),
        metrics=retry_metrics,
        coverage_metrics=coverage_metrics,
    )
    suspect = [metrics["suspect"] for metrics in retry_metrics]
    if not replacement or not coverage_metrics["complete"] or (any(suspect) and not finer_tiers):
        _emit_progress(
            progress,
            "asr",
            "failed",
            reason="degenerate_segment",
            segment_index=segment_index,
            initial_metrics=initial_metrics,
            retry_metrics=retry_metrics,
            coverage_metrics=coverage_metrics,
        )
        raise RuntimeError(f"ASR degenerate segment persisted after retry at {start:.3f}-{end:.3f}s")
    result: list[dict[str, Any]] = []
    for item, metrics, is_suspect in zip(replacement, retry_metrics, suspect, strict=True):
        if not is_suspect:
            result.append(item)
            continue
        result.extend(
            _retry_span(
                float(item["start"]),
                float(item["end"]),
                segment_index=segment_index,
                initial_metrics=metrics,
                chunk_durations=finer_tiers,
                waveform=waveform,
                language=language,
                progress=progress,
                max_batch=max_batch,
                retries=retries,
            )
        )
    return result


def _offset_retry_segments(
    segments: list[dict[str, Any]],
    *,
    capped_indices: frozenset[int],
    offset_seconds: float,
    duration_seconds: float,
) -> tuple[list[dict[str, Any]], list[bool]]:
    replacement: list[dict[str, Any]] = []
    capped: list[bool] = []
    for index, segment in enumerate(segments):
        relative_start = max(0.0, float(segment["start"]))
        relative_end = min(duration_seconds, float(segment["end"]))
        if relative_end <= relative_start:
            continue
        capped.append(index in capped_indices)
        replacement.append(
            {
                **segment,
                "start": json_time(offset_seconds + relative_start),
                "end": json_time(offset_seconds + relative_end),
            }
        )
    return replacement, capped


def _segment_degeneration_metrics(segment: dict[str, Any], *, token_cap_hit: bool = False) -> dict[str, Any]:
    text = str(segment.get("text", "")).strip()
    duration_seconds = max(0.0, float(segment["end"]) - float(segment["start"]))
    content_chars = [char for char in text if not char.isspace()]
    character_counts = Counter(content_chars)
    dominant_count = max(character_counts.values(), default=0)
    dominant_ratio = dominant_count / len(content_chars) if content_chars else 0.0
    repeated_sequence = _repeated_sequence_metrics("".join(content_chars))
    chars_per_second = len(text) / duration_seconds if duration_seconds > 0 else float("inf")
    suspect = token_cap_hit or (
        duration_seconds >= DEGENERATION_MIN_DURATION_SECONDS
        and len(text) >= DEGENERATION_MIN_TEXT_CHARS
        and chars_per_second >= DEGENERATION_MIN_CHARS_PER_SECOND
        and repeated_sequence["coverage"] >= DEGENERATION_MIN_REPEATED_SEQUENCE_COVERAGE
    )
    return {
        "policy_id": DEGENERATION_POLICY_ID,
        "duration_seconds": round(duration_seconds, 3),
        "text_chars": len(text),
        "chars_per_second": round(chars_per_second, 3),
        "dominant_char": character_counts.most_common(1)[0][0] if content_chars else None,
        "dominant_char_ratio": round(dominant_ratio, 4),
        "repeated_sequence_unit_chars": repeated_sequence["unit_chars"],
        "repeated_sequence": repeated_sequence["sequence"],
        "repeated_sequence_coverage": repeated_sequence["coverage"],
        "token_cap_hit": token_cap_hit,
        "suspect": suspect,
    }


def _repeated_sequence_metrics(text: str) -> dict[str, Any]:
    if not text:
        return {"unit_chars": 0, "sequence": None, "coverage": 0.0}

    best_unit_chars = 0
    best_sequence: str | None = None
    best_coverage = 0.0
    max_unit_chars = min(DEGENERATION_MAX_LOOP_UNIT_CHARS, len(text))
    for unit_chars in range(1, max_unit_chars + 1):
        sequence_counts = Counter(text[index : index + unit_chars] for index in range(len(text) - unit_chars + 1))
        sequence, count = sequence_counts.most_common(1)[0]
        coverage = min(1.0, count * unit_chars / len(text))
        if coverage > best_coverage:
            best_unit_chars = unit_chars
            best_sequence = sequence
            best_coverage = coverage
    return {
        "unit_chars": best_unit_chars,
        "sequence": best_sequence,
        "coverage": round(best_coverage, 4),
    }


def _retry_coverage_metrics(segments: list[dict[str, Any]], *, span_start: float, span_end: float) -> dict[str, Any]:
    if not segments:
        return {
            "start_gap_seconds": None,
            "end_gap_seconds": None,
            "maximum_internal_gap_seconds": None,
            "total_uncovered_seconds": None,
            "ordered_non_overlapping": True,
            "complete": False,
        }

    starts = [float(segment["start"]) for segment in segments]
    ends = [float(segment["end"]) for segment in segments]
    ordered_non_overlapping = all(starts[index] >= ends[index - 1] for index in range(1, len(segments)))
    internal_gaps = [max(0.0, starts[index] - ends[index - 1]) for index in range(1, len(segments))]
    start_gap = max(0.0, starts[0] - span_start)
    end_gap = max(0.0, span_end - ends[-1])
    maximum_internal_gap = max(internal_gaps, default=0.0)
    total_uncovered = start_gap + end_gap + sum(internal_gaps)
    complete = (
        ordered_non_overlapping
        and all(
            gap <= DEGENERATION_RETRY_MAX_COVERAGE_GAP_SECONDS for gap in (start_gap, end_gap, maximum_internal_gap)
        )
        and total_uncovered <= DEGENERATION_RETRY_MAX_TOTAL_UNCOVERED_SECONDS
    )
    return {
        "start_gap_seconds": round(start_gap, 3),
        "end_gap_seconds": round(end_gap, 3),
        "maximum_internal_gap_seconds": round(maximum_internal_gap, 3),
        "total_uncovered_seconds": round(total_uncovered, 3),
        "ordered_non_overlapping": ordered_non_overlapping,
        "complete": complete,
    }


def _alignment_items(aligned: Any) -> list[Any]:
    outputs = aligned if isinstance(aligned, list) else [aligned]
    items: list[Any] = []
    for output in outputs:
        items.extend(list(output.items))
    return items


def _surface_words(text: str, tokens: list[str]) -> list[tuple[str, bool | None]] | None:
    """Map aligner tokens back onto the ASR text so each word keeps its punctuation and symbols.

    The aligner tokenizes on whitespace (and per CJK character) and keeps only letters, digits and apostrophes,
    so "40%," aligns as "40". Returns (surface text, whitespace before it in the ASR text) per token, with None
    for the first token's spacing, or None if the tokens are not the ASR text's kept characters in order.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    for token in tokens:
        start = None
        for char in token:
            while pos < len(text) and not _is_aligner_kept_char(text[pos]):
                pos += 1
            if pos >= len(text) or text[pos] != char:
                return None
            if start is None:
                start = pos
            pos += 1
        if start is None:
            return None
        spans.append((start, pos))
    if any(_is_aligner_kept_char(char) for char in text[pos:]):
        return None
    if not spans:
        return []

    surfaces: list[tuple[str, bool | None]] = []
    opening = text[: spans[0][0]].strip()
    space_before: bool | None = None
    for index, (start, end) in enumerate(spans):
        if index + 1 == len(spans):
            surfaces.append((opening + text[start:].strip(), space_before))
            break
        gap = text[end : spans[index + 1][0]]
        last_space = max((i for i, char in enumerate(gap) if char.isspace()), default=-1)
        # Punctuation before the last whitespace in a gap closes this word; after it, it opens the next word.
        # Without whitespace (CJK text, "60-70%") the whole gap stays with this word.
        if last_space < 0:
            closing, next_opening = gap, ""
        else:
            closing, next_opening = gap[:last_space].rstrip(), gap[last_space + 1 :]
        surfaces.append((opening + text[start:end] + closing, space_before))
        opening, space_before = next_opening, last_space >= 0
    return surfaces


def _is_aligner_kept_char(char: str) -> bool:
    # Same rule as the aligner's clean_token: letters, digits and apostrophes.
    return char == "'" or unicodedata.category(char)[0] in {"L", "N"}


def _ascii_word_boundary(left: str, right: str) -> bool:
    return bool(left and right and left[-1].isascii() and not left[-1].isspace() and right[0].isascii())


def profile_payload(
    *,
    language: str,
    terms: tuple[str, ...] = (),
    term_extraction: TermExtractionResult | None = None,
    prompt_echo: PromptEchoResult | None = None,
    prompt_echo_trimmed_segment_count: int = 0,
    degeneration_retry_count: int = 0,
    config: VoxisConfig | None = None,
    decode_engine: str | None = None,
    audio_preprocessing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "profile_id": PROFILE_ID,
        "asr_model_id": ASR_MODEL_ID,
        "aligner_model_id": ALIGNER_MODEL_ID,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "chunk_duration_seconds": CHUNK_DURATION_SECONDS,
        "max_tokens_per_second": MAX_TOKENS_PER_SECOND,
        "min_chunk_max_tokens": MIN_CHUNK_MAX_TOKENS,
        "language": language,
        # Both the ASR model and the aligner run their audio encoder through voxis.audio_encoder.
        "audio_encoder": audio_encoder_payload(),
        "degeneration_guard": {
            "policy_id": DEGENERATION_POLICY_ID,
            "minimum_duration_seconds": DEGENERATION_MIN_DURATION_SECONDS,
            "minimum_text_chars": DEGENERATION_MIN_TEXT_CHARS,
            "minimum_chars_per_second": DEGENERATION_MIN_CHARS_PER_SECOND,
            "maximum_loop_unit_chars": DEGENERATION_MAX_LOOP_UNIT_CHARS,
            "minimum_repeated_sequence_coverage": DEGENERATION_MIN_REPEATED_SEQUENCE_COVERAGE,
            "retry_chunk_duration_seconds": DEGENERATION_RETRY_CHUNK_DURATION_SECONDS,
            "retry_chunk_durations_seconds": list(DEGENERATION_RETRY_CHUNK_DURATIONS_SECONDS),
            "retry_max_coverage_gap_seconds": DEGENERATION_RETRY_MAX_COVERAGE_GAP_SECONDS,
            "retry_max_total_uncovered_seconds": DEGENERATION_RETRY_MAX_TOTAL_UNCOVERED_SECONDS,
            "retry_count": degeneration_retry_count,
        },
    }
    if language == "auto":
        payload["language_policy"] = {
            "policy_id": AUTO_LANGUAGE_POLICY_ID,
            "probe_chunks": AUTO_LANGUAGE_PROBE_CHUNKS,
            "probe_max_tokens": AUTO_LANGUAGE_PROBE_MAX_TOKENS,
            "chinese_min_share": AUTO_LANGUAGE_CHINESE_MIN_SHARE,
            "prompt_codes": PROMPT_CODES,
        }
    if decode_engine is not None:
        # Batched decoding can round differently from the serial loop, so the engine is part of the profile.
        payload["decode"] = {
            "engine": decode_engine,
            "max_batch": config.asr_max_batch if config is not None else None,
        }
    if audio_preprocessing is not None:
        payload["audio_preprocessing"] = audio_preprocessing
    if term_extraction is not None:
        payload["term_extraction"] = term_extraction_payload(term_extraction)
    if terms:
        payload["asr_prompt"] = asr_prompt_payload(
            terms,
            extracted_terms=term_extraction.terms if term_extraction is not None else (),
            global_terms=global_terms(config) if config is not None else (),
            trimmed_segment_count=prompt_echo_trimmed_segment_count,
        )
    if prompt_echo is not None:
        payload["prompt_echo"] = prompt_echo_payload(prompt_echo)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["profile_hash"] = sha256_text(encoded)
    return payload


def _emit_progress(
    progress: ProgressCallback | None,
    stage: str,
    event: str,
    **fields: Any,
) -> None:
    if progress is not None:
        progress(stage, event, fields)


SERIAL_DECODE_ENGINE_ID = "mlx_audio_serial_chunks_v1"


@dataclass(frozen=True)
class _ChunkedAsrOutput:
    segments: list[dict[str, Any]]
    capped_segment_indices: frozenset[int]
    decode_engine: str


def _generate_chunked_asr(
    waveform: Any,
    *,
    language: str,
    chunk_duration: float,
    system_prompt: str | None,
    progress: ProgressCallback | None,
    max_batch: int,
) -> _ChunkedAsrOutput:
    """Run ASR per chunk so each chunk gets its own token cap.

    mlx-audio's chunked generate shares max_tokens across the whole file, so a single looping chunk can generate
    for hours before the degeneration guard sees any output. Driving the chunk loop here bounds each chunk and
    flags cap hits for the existing retry. With ``max_batch > 1`` the chunks are decoded together on the GPU by
    ``voxis.asr_batch``; ``max_batch == 1`` keeps mlx-audio's own one-chunk-at-a-time generate.
    """
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks  # type: ignore[import-untyped]

    from voxis import asr_batch

    model = _load_asr_model()
    chunks = split_audio_into_chunks(waveform, sr=SAMPLE_RATE_HZ, chunk_duration=chunk_duration)
    max_tokens = [
        max(MIN_CHUNK_MAX_TOKENS, math.ceil(len(chunk) / SAMPLE_RATE_HZ * MAX_TOKENS_PER_SECOND)) for chunk, _ in chunks
    ]
    chunk_outputs: list[tuple[list[dict[str, Any]], int] | None] = [None] * len(chunks)

    def record(index: int, segments: list[dict[str, Any]], generation_tokens: int, elapsed_seconds: float) -> None:
        chunk_outputs[index] = (segments, generation_tokens)
        chunk, offset_seconds = chunks[index]
        _emit_progress(
            progress,
            "asr",
            "chunk_done",
            chunk_index=index,
            chunk_count=len(chunks),
            chunk_start=json_time(offset_seconds),
            chunk_seconds=round(len(chunk) / SAMPLE_RATE_HZ, 3),
            max_tokens=max_tokens[index],
            generation_tokens=generation_tokens,
            token_cap_hit=generation_tokens >= max_tokens[index],
            chunk_elapsed_seconds=round(elapsed_seconds, 3),
        )

    if max_batch > 1 and asr_batch.supports(model):
        decode_engine = asr_batch.ENGINE_ID

        def on_done(result: asr_batch.ChunkDecode) -> None:
            # Same single segment mlx-audio's generate returns for an unsplit chunk.
            segment = {"text": result.text, "language": result.language, "start": 0.0, "end": result.duration_seconds}
            record(result.index, [segment], result.generation_tokens, result.elapsed_seconds)

        asr_batch.decode_chunks(
            model,
            [
                asr_batch.ChunkRequest(audio=chunk, max_tokens=cap)
                for (chunk, _), cap in zip(chunks, max_tokens, strict=True)
            ],
            # mlx-audio pins the first chunk's detected language for later chunks; the batch engine does the same.
            language=None if language == "auto" else language,
            system_prompt=system_prompt,
            max_batch=max_batch,
            on_done=on_done,
        )
    else:
        decode_engine = SERIAL_DECODE_ENGINE_ID
        # mlx-audio pins the first chunk's detected language for later chunks; keep that behavior.
        chunk_language: str | None = None if language == "auto" else language
        for chunk_index, (chunk, _) in enumerate(chunks):
            kwargs: dict[str, Any] = {
                "language": chunk_language,
                # The chunk is already split; an infinite duration keeps mlx-audio from splitting it again.
                "chunk_duration": math.inf,
                "max_tokens": max_tokens[chunk_index],
            }
            if system_prompt is not None:
                kwargs["system_prompt"] = system_prompt
            started = time.monotonic()
            output = model.generate(chunk, **kwargs)
            record(
                chunk_index,
                list(output.segments),
                int(getattr(output, "generation_tokens", 0)),
                time.monotonic() - started,
            )
            if chunk_language is None and output.segments:
                chunk_language = str(output.segments[0]["language"])

    segments: list[dict[str, Any]] = []
    capped: set[int] = set()
    for (_, offset_seconds), cap, chunk_output in zip(chunks, max_tokens, chunk_outputs, strict=True):
        if chunk_output is None:
            raise RuntimeError("ASR chunk decode finished without a result")
        chunk_segments, generation_tokens = chunk_output
        for segment in chunk_segments:
            if generation_tokens >= cap:
                capped.add(len(segments))
            # Offset before rounding: rounding chunk-relative times first can make adjacent chunks overlap by 1 ms.
            segments.append(
                provider_segment_payload(
                    {
                        **segment,
                        "start": float(segment["start"]) + offset_seconds,
                        "end": float(segment["end"]) + offset_seconds,
                    }
                )
            )
    return _ChunkedAsrOutput(segments=segments, capped_segment_indices=frozenset(capped), decode_engine=decode_engine)


def _probe_language(
    waveform: Any, *, max_batch: int, progress: ProgressCallback | None
) -> tuple[str | None, dict[str, Any]]:
    """Decode the start of up to ``AUTO_LANGUAGE_PROBE_CHUNKS`` evenly spaced chunks unpinned and pick the language."""
    from mlx_audio.stt.models.qwen3_asr.qwen3_asr import split_audio_into_chunks  # type: ignore[import-untyped]

    from voxis import asr_batch

    model = _load_asr_model()
    chunks = split_audio_into_chunks(waveform, sr=SAMPLE_RATE_HZ, chunk_duration=CHUNK_DURATION_SECONDS)
    picks = _probe_indices(len(chunks), AUTO_LANGUAGE_PROBE_CHUNKS)
    started = time.monotonic()
    probes: list[tuple[str, str]] = []
    if max_batch > 1 and asr_batch.supports(model):
        results = asr_batch.decode_chunks(
            model,
            [
                asr_batch.ChunkRequest(audio=chunks[index][0], max_tokens=AUTO_LANGUAGE_PROBE_MAX_TOKENS)
                for index in picks
            ],
            language=None,
            system_prompt=None,
            max_batch=max_batch,
            pin_detected_language=False,
        )
        probes = [(result.language, result.text) for result in results]
    else:
        for index in picks:
            output = model.generate(
                chunks[index][0],
                language=None,
                chunk_duration=math.inf,
                max_tokens=AUTO_LANGUAGE_PROBE_MAX_TOKENS,
            )
            segment = output.segments[0] if output.segments else {}
            probes.append((str(segment.get("language", "")), str(segment.get("text", ""))))
    supported = getattr(getattr(model, "config", None), "support_languages", None)
    language, share = resolve_probe_language(probes, supported=frozenset(supported) if supported else None)
    selection = {
        "policy_id": AUTO_LANGUAGE_POLICY_ID,
        "resolved_language": language,
        "probe_chunk_indices": picks,
        "probe_languages": dict(sorted(Counter(lang or "none" for lang, _ in probes).items())),
        "chinese_share": round(share, 3) if share is not None else None,
        "probe_seconds": round(time.monotonic() - started, 3),
    }
    _emit_progress(progress, "asr", "language_resolved", **selection)
    return language, selection


def _probe_indices(count: int, limit: int) -> list[int]:
    if count <= limit:
        return list(range(count))
    return sorted({round(step * (count - 1) / (limit - 1)) for step in range(limit)})


def _segments_text(segments: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(segment.get("text", "")).strip() for segment in segments if str(segment.get("text", "")).strip()
    )


def _truncation_gap_seconds(segments: list[dict[str, Any]], *, audio_duration_s: float) -> float | None:
    if not segments:
        return None
    gap = audio_duration_s - float(segments[-1]["end"])
    threshold = max(TRUNCATION_MIN_GAP_SECONDS, TRUNCATION_GAP_RATIO * audio_duration_s)
    return gap if gap > threshold else None


@lru_cache(maxsize=1)
def _load_asr_model() -> Any:
    from mlx_audio.stt.utils import load_model  # type: ignore[import-untyped]

    model = load_model(ASR_MODEL_ID)
    install_fast_audio_encoder(model)
    return model


@lru_cache(maxsize=1)
def _load_aligner_model() -> Any:
    from mlx_audio.stt.utils import load_model  # type: ignore[import-untyped]

    model = load_model(ALIGNER_MODEL_ID)
    install_fast_audio_encoder(model)
    return model
