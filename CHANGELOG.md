# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Diarized words now go to the speaker whose spans overlap them most, with no further rules. The two Sortformer-era
  boundary rules are gone: on 85 development recordings with Nemotron 3, the stray-speaker repair fired once and
  the turn-edge guard changed wrong-speaker words by 0.03 to 0.13 points (English only). `run.json` drops
  `providers.diarization.policy_id`, `language_policy` and `policy_changed_word_count`; `_debug/diarization.json`
  drops `policy` and `pre_policy_turns`, and its words drop `original_speaker`.
- Every run says which copy of Voxis produced it. A source checkout run with `uv run` prints a stderr note
  naming the checkout and commit; `voxis --version` and `voxis doctor` show the copy; `run.json` records it
  under `voxis` (`version`, `install`: `pinned`/`checkout`/`installed`, `source`, `commit`,
  `uncommitted_changes`). The README says to run the installed `voxis` for real work: a checkout runs its own
  commit and can carry its own `fluidaudio`, which once left a checkout without working diarization while the
  installed command had it.
- Diarization now runs NVIDIA Nemotron 3 Diarization through FluidAudio (`fluidaudio nemotron3-diarize --variant
  offline`, FluidAudio v0.18.7) instead of Sortformer, then refines its speaker labels with a CAM++ zh/en
  speaker-embedding model: a label holding two clearly different voices is split, and labels with near-identical
  voices that are almost never active together are merged. Up to 8 local speakers instead of 4; splits can add more.
  - Measured as the share of text-aligned words given the wrong speaker, on sets never used for tuning, each scored
    once: 23 real podcasts with publisher speaker-labelled transcripts, 7.8% -> 2.3% (English 8.9% -> 1.4%,
    Mandarin 5.4% -> 4.4%); 44 held-out AMI, AISHELL-4, Earnings-21 and RAMC recordings, 18.5% -> 5.9%, better on
    every dataset and on 37 of 44 recordings. Three test podcasts with 28-39% speaker error fell to 0.1-5.2%;
    one Mandarin test episode stayed around 25% with both diarizers.
  - Known limits: on one Mandarin podcast a host is still split in two (6.3% vs Sortformer's 0.8%); calls with
    more than 8 speakers vary by several points with tiny input changes.
  - Requires FluidAudio v0.18.7 (`./scripts/install.sh --with-diarize`); `voxis doctor --require-diarize` now
    rejects an older `fluidaudio` without `nemotron3-diarize`. The first diarized run downloads the Nemotron 3
    CoreML model and the 28 MB CAM++ model (pinned revision, SHA-256 checked).
  - `run.json` reports `diarizer_variant` in place of `sortformer_config`.
- `install.sh` builds and checks FluidAudio before installing Voxis, so a failed build leaves the existing install
  untouched.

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
- A transcription no longer fails when only part of a looping chunk keeps looping after the 30 s retry. That part
  alone is decoded again with 15 s chunks, then 8 s chunks, and every segment kept must still pass the repetition
  guard; if the 8 s pass still loops, the run fails as before. Transcripts change only for runs that would otherwise
  have failed.
  - Of 5 long recordings (4 dev recordings of 183 transcribed, plus a Kipp episode) that failed this way, 4 now
    succeed. Their recovered text matches the human references or reads correctly. The fifth still fails: its
    looping span is music after an earnings call ends.
  - Two recordings whose loop the 30 s retry already fixed give identical transcripts before and after.
  - `run.json` lists the tiers as `degeneration_guard.retry_chunk_durations_seconds`; each
    `_debug/asr_segments.json` retry record gives its `chunk_duration_seconds`. `degeneration_guard.retry_count`
    now counts retry decodes across all tiers, so one looping part recovered at 15 s counts 2.
  - A still-looping part shorter than every remaining tier fails at once instead of being decoded again unchanged.

## [0.1.0] - 2026-07-18

Initial public release.

- Local MLX-based transcription (`voxis transcribe`) with Qwen3-ASR and forced alignment
- Optional speaker diarization via the FluidAudio Sortformer CLI (`--diarize`)
- One-command global installer with optional pinned FluidAudio setup and `voxis doctor`
- Optional LLM term extraction, speaker-name mapping, and transcript polish (`--polish`)
- OpenAI-compatible LLM endpoint configuration via `VOXIS_LLM_*` environment variables
  (defaults to Alibaba Bailian/DashScope; `BAILIAN_API_KEY` also accepted)
- `transcript.md` and `run.json` outputs, `_debug/` diagnostics with `--debug`
