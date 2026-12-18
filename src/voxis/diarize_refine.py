"""Speaker-embedding refinement of a local diarizer's labels.

The local diarizer (Nemotron 3) tracks speakers well over short ranges but can split one person into two labels or
reuse one label for two people. This step keeps its labels and changes them only on strong voice evidence:

1. Split: a label whose embedded pieces form two clearly different voices (2-means centroid cosine < SPLIT_COSINE,
   each part >= SPLIT_MIN_PART_SECONDS of clean speech) becomes two labels. Applied twice, so a label can end up in
   at most four parts.
2. Merge: two labels whose voices are near-identical (centroid cosine > MERGE_COSINE) and that are almost never
   active together (co-active time < MERGE_MAX_OVERLAP of the smaller label's speech) become one. Repeated, most
   similar pair first, until no pair qualifies.

Pieces are each local turn (same-label spans joined across gaps under TURN_GAP_SECONDS) cut into ~PIECE_SECONDS
lengths; a piece gets an embedding from its clean frames (only its label active) when it has at least
MIN_EMBED_SECONDS of them. Thresholds were chosen on development data and confirmed on disjoint sets.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxis.diarization_types import DiarizeSpan

EMBEDDING_REPO_ID = "csukuangfj/speaker-embedding-models"
EMBEDDING_REVISION = "7829dca2f727a909e19d85983779c16db91a8f98"
EMBEDDING_FILENAME = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
EMBEDDING_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"
EMBEDDING_MODEL_ID = f"{EMBEDDING_REPO_ID}/{EMBEDDING_FILENAME}@{EMBEDDING_REVISION[:12]}"

SAMPLE_RATE_HZ = 16_000
FRAMES_PER_SECOND = 100
TURN_GAP_SECONDS = 0.5
PIECE_SECONDS = 8.0
MIN_EMBED_SECONDS = 1.5
SPLIT_COSINE = 0.7
SPLIT_MIN_PART_SECONDS = 30.0
SPLIT_MIN_PIECES = 6
SPLIT_ROUNDS = 2
MERGE_COSINE = 0.92
MERGE_MAX_OVERLAP = 0.05
EMBED_THREADS = 4

_extractor_lock = threading.Lock()
_extractor: Any = None


class RefinementCancelled(RuntimeError):
    """Refinement stopped because the caller no longer needs its result."""


@dataclass(frozen=True)
class RefinementResult:
    spans: list[DiarizeSpan]
    actions: list[str]
    piece_count: int
    embedded_piece_count: int


@dataclass
class _Piece:
    start: float
    end: float
    local: str
    clean_frames: np.ndarray
    clean_seconds: float


def refine_speakers(
    spans: list[DiarizeSpan], waveform: np.ndarray, *, cancel: threading.Event | None = None
) -> RefinementResult:
    """Return spans relabelled by split/merge refinement (labels are opaque strings; callers renumber them)."""
    if not spans:
        return RefinementResult(spans=[], actions=[], piece_count=0, embedded_piece_count=0)
    _raise_if_cancelled(cancel)
    duration = len(waveform) / SAMPLE_RATE_HZ
    pieces = _make_pieces(spans, duration)
    _raise_if_cancelled(cancel)
    extractor = _get_extractor()
    _raise_if_cancelled(cancel)
    embeddings: list[np.ndarray | None] = []
    for piece in pieces:
        _raise_if_cancelled(cancel)
        embeddings.append(_embed(extractor, waveform, piece) if piece.clean_seconds >= MIN_EMBED_SECONDS else None)
    labels, actions = _refine_labels(pieces, embeddings, duration)
    return RefinementResult(
        spans=_relabel(spans, pieces, labels),
        actions=actions,
        piece_count=len(pieces),
        embedded_piece_count=sum(e is not None for e in embeddings),
    )


def _raise_if_cancelled(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise RefinementCancelled("Speaker refinement was cancelled")


def _make_pieces(spans: list[DiarizeSpan], duration: float) -> list[_Piece]:
    frame_count = int(duration * FRAMES_PER_SECOND) + 1
    labels = sorted({span.speaker for span in spans})
    active = {label: np.zeros(frame_count, bool) for label in labels}
    for span in spans:
        active[span.speaker][_frame(span.start) : _frame(span.end)] = True
    active_count = np.sum([active[label] for label in labels], axis=0)
    turns: list[tuple[float, float, str]] = []
    for label in labels:
        current: list[float] | None = None
        for span in sorted((s for s in spans if s.speaker == label), key=lambda s: s.start):
            if current is not None and span.start - current[1] < TURN_GAP_SECONDS:
                current[1] = max(current[1], span.end)
            else:
                if current is not None:
                    turns.append((current[0], current[1], label))
                current = [span.start, span.end]
        if current is not None:
            turns.append((current[0], current[1], label))
    pieces: list[_Piece] = []
    for start, end, label in sorted(turns):
        count = max(1, int(round((end - start) / PIECE_SECONDS)))
        edges = np.linspace(start, end, count + 1)
        for piece_start, piece_end in zip(edges[:-1], edges[1:]):
            first, last = _frame(piece_start), _frame(piece_end)
            clean = active[label][first:last] & (active_count[first:last] == 1)
            pieces.append(
                _Piece(
                    start=float(piece_start),
                    end=float(piece_end),
                    local=label,
                    clean_frames=np.flatnonzero(clean) + first,
                    clean_seconds=float(clean.sum()) / FRAMES_PER_SECOND,
                )
            )
    return pieces


def _frame(seconds: float) -> int:
    return max(0, int(seconds * FRAMES_PER_SECOND))


def _embed(extractor: Any, waveform: np.ndarray, piece: _Piece) -> np.ndarray:
    samples_per_frame = SAMPLE_RATE_HZ // FRAMES_PER_SECOND
    index = (piece.clean_frames[:, None] * samples_per_frame + np.arange(samples_per_frame)[None, :]).ravel()
    index = index[index < len(waveform)]
    stream = extractor.create_stream()
    stream.accept_waveform(SAMPLE_RATE_HZ, np.ascontiguousarray(waveform[index], dtype=np.float32))
    stream.input_finished()
    vector: np.ndarray = np.asarray(extractor.compute(stream), dtype=np.float32)
    return _unit(vector)


def _unit(vector: np.ndarray) -> np.ndarray:
    unit: np.ndarray = vector / (np.linalg.norm(vector) + 1e-9)
    return unit


def _two_means(vectors: np.ndarray, weights: np.ndarray, iterations: int = 20) -> tuple[np.ndarray, np.ndarray]:
    mean = _unit((vectors * weights[:, None]).sum(0))
    first = vectors[np.argmin(vectors @ mean)]
    second = vectors[np.argmin(vectors @ first)]
    centroids = np.stack([first, second])
    assignment = np.zeros(len(vectors), int)
    for _ in range(iterations):
        assignment = np.argmax(vectors @ centroids.T, axis=1)
        updated = np.stack(
            [
                _unit((vectors[assignment == k] * weights[assignment == k, None]).sum(0))
                if (assignment == k).any()
                else centroids[k]
                for k in range(2)
            ]
        )
        if np.allclose(updated, centroids):
            break
        centroids = updated
    return assignment, centroids


def _refine_labels(
    pieces: list[_Piece], embeddings: list[np.ndarray | None], duration: float
) -> tuple[list[str], list[str]]:
    labels = [piece.local for piece in pieces]
    actions: list[str] = []
    vectors_by_piece = {i: e for i, e in enumerate(embeddings) if e is not None}
    embedded = sorted(vectors_by_piece)
    for round_index in range(SPLIT_ROUNDS):
        for label in sorted(set(labels)):
            members = [i for i in embedded if labels[i] == label]
            if len(members) < SPLIT_MIN_PIECES:
                continue
            vectors = np.stack([vectors_by_piece[i] for i in members])
            weights = np.array([pieces[i].clean_seconds for i in members])
            assignment, centroids = _two_means(vectors, weights)
            sizes = [float(weights[assignment == k].sum()) for k in range(2)]
            cosine = float(centroids[0] @ centroids[1])
            if cosine < SPLIT_COSINE and min(sizes) >= SPLIT_MIN_PART_SECONDS:
                for position, i in enumerate(members):
                    if assignment[position] == 1:
                        labels[i] = f"{label}s{round_index}"
                actions.append(f"split {label} cosine={cosine:.3f} seconds={sizes[0]:.0f}/{sizes[1]:.0f}")
    for i, piece in enumerate(pieces):
        if embeddings[i] is None:
            candidates = [j for j in embedded if pieces[j].local == piece.local]
            if candidates:
                middle = (piece.start + piece.end) / 2
                nearest = min(candidates, key=lambda j: abs((pieces[j].start + pieces[j].end) / 2 - middle))
                labels[i] = labels[nearest]
    tenth_count = int(duration * 10) + 1
    while True:
        centroid: dict[str, np.ndarray] = {}
        seconds: dict[str, float] = {}
        active: dict[str, np.ndarray] = {}
        for label in sorted(set(labels)):
            members = [i for i in embedded if labels[i] == label]
            if members:
                centroid[label] = _unit(
                    np.sum([vectors_by_piece[i] * pieces[i].clean_seconds for i in members], axis=0)
                )
            mask = np.zeros(tenth_count, bool)
            total = 0.0
            for i, piece in enumerate(pieces):
                if labels[i] == label:
                    mask[int(piece.start * 10) : int(piece.end * 10)] = True
                    total += piece.end - piece.start
            seconds[label], active[label] = total, mask
        best: tuple[float, str, str, float] | None = None
        names = sorted(centroid)
        for a_index, first in enumerate(names):
            for second in names[a_index + 1 :]:
                cosine = float(centroid[first] @ centroid[second])
                overlap = (active[first] & active[second]).sum() / 10 / max(1e-9, min(seconds[first], seconds[second]))
                if cosine > MERGE_COSINE and overlap < MERGE_MAX_OVERLAP and (best is None or cosine > best[0]):
                    best = (cosine, first, second, overlap)
        if best is None:
            break
        cosine, keep, drop, overlap = best
        labels = [keep if label == drop else label for label in labels]
        actions.append(f"merge {drop}->{keep} cosine={cosine:.3f} overlap={overlap:.3f}")
    return labels, actions


def _relabel(spans: list[DiarizeSpan], pieces: list[_Piece], labels: list[str]) -> list[DiarizeSpan]:
    by_local: dict[str, list[int]] = {}
    for i, piece in enumerate(pieces):
        by_local.setdefault(piece.local, []).append(i)
    relabelled: list[DiarizeSpan] = []
    for span in spans:
        # A span can cross several pieces (a long local span), and a split can give them different labels: cut the
        # span at piece edges, keep each part's piece label, and rejoin consecutive parts that share a label.
        parts: list[list[Any]] = []
        for i in sorted(by_local.get(span.speaker, []), key=lambda i: pieces[i].start):
            start, end = max(span.start, pieces[i].start), min(span.end, pieces[i].end)
            if end <= start:
                continue
            if parts and parts[-1][2] == labels[i] and start - parts[-1][1] < 1e-6:
                parts[-1][1] = end
            else:
                parts.append([start, end, labels[i]])
        if not parts:
            relabelled.append(span)
            continue
        relabelled.extend(DiarizeSpan(start=start, end=end, speaker=label) for start, end, label in parts)
    return relabelled


def _get_extractor() -> Any:
    global _extractor
    with _extractor_lock:
        if _extractor is None:
            import sherpa_onnx  # type: ignore[import-untyped]

            # Local files only: the model is fetched by prefetch_embedding_model() before diarization starts, so this
            # cancellable worker never waits on the network.
            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(embedding_model_path(local_only=True)), num_threads=EMBED_THREADS
            )
            if not config.validate():
                raise RuntimeError(f"Invalid speaker embedding model config: {EMBEDDING_MODEL_ID}")
            _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        return _extractor


def prefetch_embedding_model() -> Path:
    """Download (once) and verify the pinned speaker embedding model. Call before starting diarization."""
    return embedding_model_path(local_only=False)


def embedding_model_path(*, local_only: bool) -> Path:
    """Path of the verified pinned speaker embedding model; with local_only, never touch the network."""
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(EMBEDDING_REPO_ID, EMBEDDING_FILENAME, revision=EMBEDDING_REVISION, local_files_only=local_only)
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EMBEDDING_SHA256:
        raise RuntimeError(f"Speaker embedding model checksum mismatch for {path}: {digest}")
    return path
