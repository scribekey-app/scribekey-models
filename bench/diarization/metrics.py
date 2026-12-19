"""Exact speaker diarization scoring (strict DER, forgiving DER, speaker-count MAE).

Pure Python stdlib implementation (zero third-party dependencies) matching NIST/pyannote DER:
- Strict DER: 0.0 s collar, overlapping reference speech scored.
- Forgiving DER: 0.25 s collar around every reference segment boundary
  (t_start +/- collar, t_end +/- collar) excluded from scoring, and
  overlapping reference speech (where >= 2 reference speakers are active)
  excluded from scoring.
- Optimal 1-to-1 speaker mapping found via the Hungarian (Jonker-Volgenant / Kuhn-Munkres)
  algorithm maximizing total co-active overlap duration across scored intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class DerScore:
    der: float
    missed_speech: float
    false_alarm: float
    speaker_confusion: float
    scored_reference_duration: float
    ref_speakers: int
    hyp_speakers: int

    @property
    def speaker_count_error(self) -> int:
        return abs(self.hyp_speakers - self.ref_speakers)

    @property
    def exact_speaker_count(self) -> bool:
        return self.hyp_speakers == self.ref_speakers


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    valid = sorted((a, b) for a, b in intervals if b > a)
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        prev_a, prev_b = merged[-1]
        if a <= prev_b:
            merged[-1] = (prev_a, max(prev_b, b))
        else:
            merged.append((a, b))
    return merged


def _max_weight_assignment(weights: list[list[float]]) -> dict[int, int]:
    """Return optimal 1-to-1 row->col mapping maximizing sum of positive weights."""
    n_rows = len(weights)
    if n_rows == 0:
        return {}
    n_cols = len(weights[0])
    if n_cols == 0:
        return {}

    transposed = n_rows > n_cols
    if transposed:
        mat = [[weights[r][c] for r in range(n_rows)] for c in range(n_cols)]
        m, n = n_cols, n_rows
    else:
        mat = weights
        m, n = n_rows, n_cols

    # Standard O(m^2 * n) Hungarian algorithm for minimum cost on negated weights.
    u = [0.0] * (m + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = -row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    mapping: dict[int, int] = {}
    for j in range(1, n + 1):
        if p[j] != 0:
            r_idx = p[j] - 1
            c_idx = j - 1
            if transposed:
                if weights[c_idx][r_idx] > 0.0:
                    mapping[c_idx] = r_idx
            else:
                if weights[r_idx][c_idx] > 0.0:
                    mapping[r_idx] = c_idx
    return mapping


def compute_der(
    reference: Sequence[Segment],
    hypothesis: Sequence[Segment],
    *,
    collar: float = 0.0,
    skip_overlap: bool = False,
) -> DerScore:
    """Compute exact Diarization Error Rate over continuous time intervals."""
    ref_clean = [s for s in reference if s.end > s.start]
    hyp_clean = [s for s in hypothesis if s.end > s.start]

    ref_speakers = sorted({s.speaker for s in ref_clean})
    hyp_speakers = sorted({s.speaker for s in hyp_clean})
    ref_idx = {spk: i for i, spk in enumerate(ref_speakers)}
    hyp_idx = {spk: i for i, spk in enumerate(hyp_speakers)}

    if not ref_clean:
        return DerScore(
            der=0.0 if not hyp_clean else 1.0,
            missed_speech=0.0,
            false_alarm=sum(s.end - s.start for s in hyp_clean),
            speaker_confusion=0.0,
            scored_reference_duration=0.0,
            ref_speakers=0,
            hyp_speakers=len(hyp_speakers),
        )

    excluded: list[tuple[float, float]] = []
    if collar > 0.0:
        for s in ref_clean:
            excluded.append((max(0.0, s.start - collar), s.start + collar))
            excluded.append((max(0.0, s.end - collar), s.end + collar))

    pts_set: set[float] = set()
    for s in ref_clean:
        pts_set.add(s.start)
        pts_set.add(s.end)
    for s in hyp_clean:
        pts_set.add(s.start)
        pts_set.add(s.end)
    merged_excluded = _merge_intervals(excluded)
    for a, b in merged_excluded:
        pts_set.add(a)
        pts_set.add(b)

    pts = sorted(pts_set)
    if len(pts) < 2:
        return DerScore(0.0, 0.0, 0.0, 0.0, 0.0, len(ref_speakers), len(hyp_speakers))

    events_ref: dict[float, list[tuple[int, int]]] = {}
    for s in ref_clean:
        idx = ref_idx[s.speaker]
        events_ref.setdefault(s.start, []).append((idx, 1))
        events_ref.setdefault(s.end, []).append((idx, -1))

    events_hyp: dict[float, list[tuple[int, int]]] = {}
    for s in hyp_clean:
        idx = hyp_idx[s.speaker]
        events_hyp.setdefault(s.start, []).append((idx, 1))
        events_hyp.setdefault(s.end, []).append((idx, -1))

    events_ex: dict[float, int] = {}
    for a, b in merged_excluded:
        events_ex[a] = events_ex.get(a, 0) + 1
        events_ex[b] = events_ex.get(b, 0) - 1

    ref_counts = [0] * len(ref_speakers)
    hyp_counts = [0] * len(hyp_speakers)
    ex_depth = 0

    co_matrix = [[0.0] * len(hyp_speakers) for _ in range(len(ref_speakers))]
    scored_slices: list[tuple[float, list[int], list[int]]] = []

    for i in range(len(pts) - 1):
        t0, t1 = pts[i], pts[i + 1]
        for idx, delta in events_ref.get(t0, ()):
            ref_counts[idx] += delta
        for idx, delta in events_hyp.get(t0, ()):
            hyp_counts[idx] += delta
        ex_depth += events_ex.get(t0, 0)

        dt = t1 - t0
        if dt <= 0.0 or ex_depth > 0:
            continue

        active_ref = [r for r, c in enumerate(ref_counts) if c > 0]
        if skip_overlap and len(active_ref) > 1:
            continue
        active_hyp = [h for h, c in enumerate(hyp_counts) if c > 0]

        if not active_ref and not active_hyp:
            continue

        scored_slices.append((dt, active_ref, active_hyp))
        for r in active_ref:
            for h in active_hyp:
                co_matrix[r][h] += dt

    mapping = _max_weight_assignment(co_matrix)

    scored_ref_dur = 0.0
    missed = 0.0
    false_alarm = 0.0
    confusion = 0.0

    for dt, active_ref, active_hyp in scored_slices:
        n_ref = len(active_ref)
        n_hyp = len(active_hyp)
        scored_ref_dur += n_ref * dt
        if n_ref > n_hyp:
            missed += (n_ref - n_hyp) * dt
        elif n_hyp > n_ref:
            false_alarm += (n_hyp - n_ref) * dt
        hyp_set = set(active_hyp)
        correct = sum(1 for r in active_ref if mapping.get(r) in hyp_set)
        confusion += (min(n_ref, n_hyp) - correct) * dt

    der = (missed + false_alarm + confusion) / scored_ref_dur if scored_ref_dur > 0.0 else 0.0
    return DerScore(
        der=der,
        missed_speech=missed,
        false_alarm=false_alarm,
        speaker_confusion=confusion,
        scored_reference_duration=scored_ref_dur,
        ref_speakers=len(ref_speakers),
        hyp_speakers=len(hyp_speakers),
    )


def aggregate_scores(scores: Sequence[DerScore]) -> dict[str, float]:
    """Aggregate corpus-level DER (duration-weighted), speaker-count MAE, and exact rate."""
    if not scores:
        return {
            "der": 0.0,
            "missed_rate": 0.0,
            "false_alarm_rate": 0.0,
            "confusion_rate": 0.0,
            "speaker_count_mae": 0.0,
            "exact_speaker_count_rate": 0.0,
            "scored_reference_seconds": 0.0,
            "n_recordings": 0,
        }
    total_ref = sum(s.scored_reference_duration for s in scores)
    total_miss = sum(s.missed_speech for s in scores)
    total_fa = sum(s.false_alarm for s in scores)
    total_conf = sum(s.speaker_confusion for s in scores)
    mae = sum(s.speaker_count_error for s in scores) / len(scores)
    exact = sum(1 for s in scores if s.exact_speaker_count) / len(scores)
    return {
        "der": (total_miss + total_fa + total_conf) / total_ref if total_ref > 0.0 else 0.0,
        "missed_rate": total_miss / total_ref if total_ref > 0.0 else 0.0,
        "false_alarm_rate": total_fa / total_ref if total_ref > 0.0 else 0.0,
        "confusion_rate": total_conf / total_ref if total_ref > 0.0 else 0.0,
        "speaker_count_mae": mae,
        "exact_speaker_count_rate": exact,
        "scored_reference_seconds": total_ref,
        "n_recordings": len(scores),
    }
