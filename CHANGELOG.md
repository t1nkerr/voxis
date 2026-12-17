# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- `--language auto` no longer pins the language Qwen3-ASR detects on the first 60 s chunk. Chinese-English
  recordings that opened in English were pinned to English for the whole file, which made the model translate the
  Chinese speech and could loop until the run failed. A short probe of evenly spaced chunks now pins `zh` when the
  probe text is at least 10% Chinese characters, otherwise the most detected language (`en` for English).
  - On the 35-recording ASCEND code-switching dev set, the 6 runs that failed now succeed. On the 29 recordings
    the old build completed, the mixed error rate falls from 20.2% to 9.6% (explicit `--language zh`: 9.5%).
  - In sampled checks of the final build, auto output matched `--language zh` on 5 Chinese and Chinese-English
    files and `--language en` on 2 English files.
  - Chinese and English are pinned as `zh` and `en`, as with explicit `--language`, so the forced aligner now gets
    `zh` where old auto passed `Chinese`. That tokenizes some text differently (for example numbers and
    percentages), so word counts and boundaries can differ from old auto even when the ASR text is the same.

## [0.1.0] - 2026-07-18

Initial public release.

- Local MLX-based transcription (`voxis transcribe`) with Qwen3-ASR and forced alignment
- Optional speaker diarization via the FluidAudio Sortformer CLI (`--diarize`)
- One-command global installer with optional pinned FluidAudio setup and `voxis doctor`
- Optional LLM term extraction, speaker-name mapping, and transcript polish (`--polish`)
- OpenAI-compatible LLM endpoint configuration via `VOXIS_LLM_*` environment variables
  (defaults to Alibaba Bailian/DashScope; `BAILIAN_API_KEY` also accepted)
- `transcript.md` and `run.json` outputs, `_debug/` diagnostics with `--debug`
