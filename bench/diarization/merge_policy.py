"""Exact Python port of ScribeKey's SpeakerMergePolicy.kt and centroid extraction.

Mirrors:
- scribekey/app/src/main/java/app/scribekey/transcription/SpeakerMergePolicy.kt
- scribekey/app/src/main/java/app/scribekey/transcription/SherpaOfflineSpeakerDiarizer.kt
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 10 * 60 * SAMPLE_RATE_HZ  # 9_600_000 (~38 MB as float32)
WINDOW_ID_STRIDE = 10_000
CENTROID_SEGMENTS_PER_SPEAKER = 8
CENTROID_MIN_SEGMENT_SECONDS = 1.0
CENTROID_MAX_SECONDS = 10.0


@dataclass(frozen=True)
class DetectedSpeakerSegment:
    speaker_id: int
    start_seconds: float
    end_seconds: float

    @property
    def duration(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class SpeakerMergePolicy:
    min_speech_share: float = 0.05
    merge_similarity: float = 0.6


DEFAULT_MERGE_POLICY = SpeakerMergePolicy()


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embeddings from different models cannot be compared")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if abs(denom) < 1e-300:
        return 0.0
    return dot / denom


def mean_of_unit_vectors(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        raise ValueError("vectors must not be empty")
    dim = len(vectors[0])
    mean = [0.0] * dim
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError("All vectors must have the same dimension")
        norm = math.sqrt(sum(float(v) * float(v) for v in vec))
        if norm > 0.0:
            for i, v in enumerate(vec):
                mean[i] += float(v) / norm
    return mean


def joined_up_to(
    segments: Sequence[DetectedSpeakerSegment],
    max_seconds: float,
) -> list[DetectedSpeakerSegment]:
    total = 0.0
    out: list[DetectedSpeakerSegment] = []
    for seg in segments:
        if total < max_seconds:
            out.append(seg)
            total += seg.end_seconds - seg.start_seconds
        else:
            break
    return out


def speaker_windows(
    total_samples: int,
    window_samples: int = WINDOW_SAMPLES,
) -> list[tuple[int, int]]:
    """Return half-open [start, end) sample ranges, matching SpeakerMergePolicy.kt."""
    if total_samples <= 0:
        return [(0, 0)]
    return [
        (start, min(start + window_samples, total_samples))
        for start in range(0, total_samples, window_samples)
    ]


def _gap_seconds(a: DetectedSpeakerSegment, b: DetectedSpeakerSegment) -> float:
    if a.end_seconds < b.start_seconds:
        return b.start_seconds - a.end_seconds
    if b.end_seconds < a.start_seconds:
        return a.start_seconds - b.end_seconds
    return 0.0


def _nearest_in_time(
    segment: DetectedSpeakerSegment,
    anchors: Sequence[DetectedSpeakerSegment],
) -> int:
    return min(anchors, key=lambda anchor: _gap_seconds(segment, anchor)).speaker_id


def _renumber_by_first_speech(
    segments: Sequence[DetectedSpeakerSegment],
) -> list[DetectedSpeakerSegment]:
    seen: dict[int, int] = {}
    for seg in sorted(segments, key=lambda s: s.start_seconds):
        if seg.speaker_id not in seen:
            seen[seg.speaker_id] = len(seen)
    return [replace(seg, speaker_id=seen[seg.speaker_id]) for seg in segments]


def _fold_into_kept(
    segments: Sequence[DetectedSpeakerSegment],
    speakers: set[int],
    kept: Sequence[int],
    centroids: dict[int, Sequence[float]],
    policy: SpeakerMergePolicy,
) -> list[DetectedSpeakerSegment]:
    parent: dict[int, int] = {}
    for idx, spk_id in enumerate(kept):
        target = spk_id
        for larger in kept[:idx]:
            if (
                parent[larger] == larger
                and cosine(centroids[spk_id], centroids[larger]) >= policy.merge_similarity
            ):
                target = larger
                break
        parent[spk_id] = target

    kept_roots = set(parent.values())
    voiced: dict[int, int] = {}
    for spk_id in speakers:
        if spk_id not in parent and spk_id in centroids:
            c = centroids[spk_id]
            voiced[spk_id] = max(kept_roots, key=lambda root: cosine(c, centroids[root]))

    resolved = [
        replace(
            seg,
            speaker_id=parent.get(seg.speaker_id, voiced.get(seg.speaker_id, seg.speaker_id)),
        )
        for seg in segments
    ]
    anchored = [seg for seg in resolved if seg.speaker_id in kept_roots]
    return [
        seg
        if seg.speaker_id in kept_roots
        else replace(seg, speaker_id=_nearest_in_time(seg, anchored))
        for seg in resolved
    ]


def merge_speaker_clusters(
    segments: Sequence[DetectedSpeakerSegment],
    centroids: dict[int, Sequence[float]],
    policy: SpeakerMergePolicy = DEFAULT_MERGE_POLICY,
) -> list[DetectedSpeakerSegment]:
    speech: dict[int, float] = {}
    for seg in segments:
        speech[seg.speaker_id] = speech.get(seg.speaker_id, 0.0) + (
            seg.end_seconds - seg.start_seconds
        )
    total_speech = sum(speech.values())
    voiced = sorted(
        [spk for spk in speech if spk in centroids],
        key=lambda spk: speech[spk],
        reverse=True,
    )
    kept = [
        spk
        for spk in voiced
        if total_speech > 0.0 and speech[spk] / total_speech >= policy.min_speech_share
    ] or voiced
    if total_speech <= 0.0 or not kept:
        return _renumber_by_first_speech(segments)
    return _renumber_by_first_speech(
        _fold_into_kept(segments, set(speech.keys()), kept, centroids, policy)
    )


def stitch_speaker_clusters(
    segments: Sequence[DetectedSpeakerSegment],
    centroids: dict[int, Sequence[float]],
    policy: SpeakerMergePolicy = DEFAULT_MERGE_POLICY,
) -> list[DetectedSpeakerSegment]:
    joined = merge_speaker_clusters(
        segments,
        centroids,
        replace(policy, min_speech_share=0.0),
    )
    members: dict[int, list[int]] = {}
    for orig, new in zip(segments, joined, strict=True):
        members.setdefault(new.speaker_id, []).append(orig.speaker_id)

    joined_centroids: dict[int, list[float]] = {}
    for new_id, originals in members.items():
        vecs = [centroids[o] for o in dict.fromkeys(originals) if o in centroids]
        if vecs:
            joined_centroids[new_id] = mean_of_unit_vectors(vecs)

    return merge_speaker_clusters(joined, joined_centroids, policy)


def select_speaker_clips(
    segments: Sequence[DetectedSpeakerSegment],
) -> dict[int, list[list[DetectedSpeakerSegment]]]:
    """Select clips per speaker matching SherpaOfflineSpeakerDiarizer.speakerClips."""
    by_speaker: dict[int, list[DetectedSpeakerSegment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker_id, []).append(seg)

    selected: dict[int, list[list[DetectedSpeakerSegment]]] = {}
    for spk_id, own in by_speaker.items():
        longest = sorted(own, key=lambda s: s.end_seconds - s.start_seconds, reverse=True)
        clips = [
            [seg]
            for seg in longest
            if seg.end_seconds - seg.start_seconds >= CENTROID_MIN_SEGMENT_SECONDS
        ][:CENTROID_SEGMENTS_PER_SPEAKER]
        if not clips:
            clips = [joined_up_to(longest, CENTROID_MAX_SECONDS)]
        clips = [
            clip
            for clip in clips
            if sum(s.end_seconds - s.start_seconds for s in clip) >= CENTROID_MIN_SEGMENT_SECONDS
        ]
        if clips:
            selected[spk_id] = clips
    return selected


def compute_window_centroids(
    segments: Sequence[DetectedSpeakerSegment],
    samples: Sequence[float],
    embed_fn: Callable[[list[Sequence[float]]], Sequence[float]],
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> dict[int, list[float]]:
    """Compute one centroid per speaker cluster in a window using embed_fn."""
    clips_by_speaker = select_speaker_clips(segments)
    centroids: dict[int, list[float]] = {}
    n_samples = len(samples)
    for spk_id, clips in clips_by_speaker.items():
        embs: list[Sequence[float]] = []
        for clip in clips:
            waveforms: list[Sequence[float]] = []
            for seg in clip:
                end_sec = min(seg.end_seconds, seg.start_seconds + CENTROID_MAX_SECONDS)
                start_idx = max(0, int(seg.start_seconds * sample_rate_hz))
                end_idx = min(n_samples, max(start_idx, int(end_sec * sample_rate_hz)))
                if end_idx > start_idx:
                    waveforms.append(samples[start_idx:end_idx])
            if waveforms:
                embs.append(embed_fn(waveforms))
        if embs:
            centroids[spk_id] = mean_of_unit_vectors(embs)
    return centroids
