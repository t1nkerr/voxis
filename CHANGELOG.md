# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- `--language auto` no longer pins the language Qwen3-ASR detects on the first 60 s chunk. Chinese-English
  recordings that opened in English were pinned to English for the whole file, which made the model translate the
  Chinese speech and could loop until the run failed. A short probe of evenly spaced chunks now pins `zh` when the
  probe text is at least 10% Chinese characters. On the ASCEND code-switching dev set (35 recordings) the mixed
  error rate falls from 20.2% to 9.6% and the 6 failed runs succeed; English and Mandarin results are unchanged.

## [0.1.0] - 2026-07-18

Initial public release.

- Local MLX-based transcription (`voxis transcribe`) with Qwen3-ASR and forced alignment
- Optional speaker diarization via the FluidAudio Sortformer CLI (`--diarize`)
- One-command global installer with optional pinned FluidAudio setup and `voxis doctor`
- Optional LLM term extraction, speaker-name mapping, and transcript polish (`--polish`)
- OpenAI-compatible LLM endpoint configuration via `VOXIS_LLM_*` environment variables
  (defaults to Alibaba Bailian/DashScope; `BAILIAN_API_KEY` also accepted)
- `transcript.md` and `run.json` outputs, `_debug/` diagnostics with `--debug`
