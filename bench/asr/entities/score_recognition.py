"""Score complete, clip-matched recognition runs without an inference engine."""

import argparse
import json
import math
import random
import re
import unicodedata
import wave
from collections import Counter, defaultdict
from pathlib import Path

from recognition_fixtures import RATE, VERSION, digest

GREEDY = "greedy-off"
OFF = "beam-off"
ON = "beam-on"
ARMS = (GREEDY, OFF, ON)
SCORER_REVISION = 2
MODELS = {
    "parakeet-unified-0.6b": {},
    "parakeet-unified-0.6b-streaming-560ms": {
        OFF: "Buffered Parakeet Unified recognizer in sherpa-onnx 2.0.2 requires greedy search",
        ON: "Buffered Parakeet Unified recognizer in sherpa-onnx 2.0.2 requires greedy search",
    },
    "nemotron-en-0.6b": {},
    "nemotron-3.5-0.6b-560ms": {},
    "zipformer-en-live": {},
    "nemotron-en-0.6b-offline": dict.fromkeys(ARMS, "No pinned offline catalogue route"),
    "nemotron-3.5-0.6b-offline": dict.fromkeys(ARMS, "No pinned offline catalogue route"),
}
NUMBER_WORDS = dict(
    zip(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
        "0123456789",
        strict=True,
    )
)


def words(text):
    # Keep lexical boundaries and accents. Punctuation alone is irrelevant to these fixtures.
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize("NFC", text).lower())


def digits(tokens):
    return [
        digit
        for token in tokens
        for digit in (NUMBER_WORDS[token] if token in NUMBER_WORDS else re.findall(r"[0-9]", token))
    ]


def correction_reading_matches(text, correction):
    # Keep punctuation within the suffix so a sign or decimal cannot disappear.
    tokens, expected = (
        unicodedata.normalize("NFC", phrase).lower().rstrip().rstrip(".!?").split()
        for phrase in (text, correction)
    )
    start = len(tokens) - len(expected)
    if not expected or start < 0:
        return False
    if start and tokens[start - 1] in {"not", "don't", "don’t", "never"}:
        return False
    return all(
        NUMBER_WORDS.get(actual, actual) == NUMBER_WORDS.get(target, target)
        for actual, target in zip(tokens[start:], expected, strict=True)
    )


def phrase_starts(tokens, phrase):
    return [i for i in range(len(tokens)) if tokens[i : i + len(phrase)] == phrase]


def align(ref, hyp):
    """Return minimum edit count and (reference, hypothesis) token indices for each edit."""
    cost = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        cost[i][0] = i
    cost[0] = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(hyp, 1):
            cost[i][j] = min(cost[i - 1][j - 1] + (a != b), cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    i, j = len(ref), len(hyp)
    edits = []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            edits.append((i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            edits.append((i, None))
        else:
            j -= 1
            edits.append((None, j))
    return cost[-1][-1], list(reversed(edits))


def swap_metrics(ref, hyp, edits, annotation):
    expected, alternate = map(words, annotation)
    (start,) = phrase_starts(ref, expected)
    stop = start + len(expected)
    # Bound the hypothesis to the annotated span using the nearest unchanged context.
    anchors = [(i, j) for i, j in edits if i is not None and j is not None and ref[i] == hyp[j]]
    left = max((j + 1 for i, j in anchors if i < start), default=0)
    right = min((j for i, j in anchors if i >= stop), default=len(hyp))
    window = hyp[left:right]
    retained = bool(phrase_starts(window, expected))
    return int(not retained), int(not retained and bool(phrase_starts(window, alternate)))


def word_times(tokens, starts, durations, seconds):
    if len(tokens) != len(starts) or (durations and len(tokens) != len(durations)):
        return {"malformed_time_vectors": (1, 1)}
    if not tokens:
        return {"malformed_time_vectors": (0, 1)}

    # Sherpa exposes BPE tokens, not word rows. A leading space (or ▁) starts a word.
    boundaries = [0, *(i for i, t in enumerate(tokens[1:], 1) if t.startswith((" ", "▁")))]
    invalid = unknown = known = invalid_known = 0
    for first, last in zip(boundaries, [*boundaries[1:], len(tokens)], strict=True):
        times = [float(t) for t in starts[first:last]]
        previous = float(starts[first - 1]) if first else 0.0
        bad = any(not math.isfinite(t) or not 0 <= t <= seconds for t in times)
        bad |= any(a > b for a, b in zip([previous, *times], times, strict=False))
        if durations:
            lengths = [float(d) for d in durations[first:last]]
            known += 1
            bad |= any(
                not math.isfinite(d) or d < 0 or t + d > seconds
                for t, d in zip(times, lengths, strict=True)
            )
            invalid_known += bad
        else:
            unknown += 1
        invalid += bad
    return {
        "malformed_time_vectors": (0, 1),
        "invalid_word_times": (invalid, len(boundaries)),
        "invalid_word_times_known_duration": (invalid_known, known),
        "unknown_word_duration": (unknown, len(boundaries)),
    }


def score_clip(clip, row):
    if row["status"] == "decode_error":
        return {"decode_error": (1, 1)}
    ref, hyp = words(clip["ref"]), words(row["text"])
    distance, edits = align(ref, hyp)
    result = {"decode_error": (0, 1), "empty_result": (int(not hyp), 1)}
    if ref:
        deleted = {i for i, j in edits if i is not None and j is None}
        prefix_only = len(hyp) < len(ref) and ref[: len(hyp)] == hyp
        result.update(
            wer=(distance, len(ref)),
            lost_ending=(int(prefix_only or len(ref) - 1 in deleted), 1),
            empty_speech_result=(int(not hyp), 1),
        )
    else:
        result["non_speech_with_text"] = (int(bool(hyp)), 1)
    if "entity" in clip:
        result["entity_recall"] = (int(bool(phrase_starts(hyp, words(clip["entity"])))), 1)
    if "ordinary" in clip:
        _, swap = swap_metrics(ref, hyp, edits, clip["ordinary"])
        result["ordinary_to_hint"] = (swap, 1)
    if "boundary" in clip:
        miss, swap = swap_metrics(ref, hyp, edits, clip["boundary"])
        result.update(boundary_miss=(miss, 1), split_join_swap=(swap, 1))
    if ref_digits := digits(ref):
        hyp_digits = digits(hyp)
        result["digit_sequence_error"] = (int(ref_digits != hyp_digits), 1)
        result["digit_multiplicity_error"] = (int(Counter(ref_digits) != Counter(hyp_digits)), 1)
        if Counter(ref_digits) == Counter(hyp_digits):
            result["digit_order_error_given_same_counts"] = (int(ref_digits != hyp_digits), 1)
    if "correction" in clip:
        correction = words(clip["correction"])
        result["correction_retained"] = (int(hyp[-len(correction) :] == correction), 1)
        result["correction_reading_retained"] = (
            int(correction_reading_matches(row["text"], clip["correction"])),
            1,
        )
    tokens, starts, durations = (row.get(key, []) for key in ("tokens", "starts", "durations"))
    missing = not starts and bool(hyp)
    result["missing_word_starts"] = (int(missing), int(bool(hyp)))
    if not missing:
        result.update(word_times(tokens, starts, durations, clip["frames"] / RATE))
    return result


def load_clips(path, groups=None):
    manifest = json.loads(path.read_text())
    if manifest["version"] != VERSION or manifest["sample_rate"] != RATE:
        raise ValueError("Unsupported fixture manifest version or sample rate")
    clips = manifest["clips"]
    splits = defaultdict(set)
    for clip in clips:
        splits[clip["group"]].add(clip["split"])
    if any(len(values) != 1 for values in splits.values()):
        raise ValueError("Related clips cross a split")
    if groups is not None:
        if not groups or set(groups) - splits.keys():
            raise ValueError(f"Unknown fixture groups: {groups}")
        clips = [clip for clip in clips if clip["group"] in groups]
    if not clips or len({clip["id"] for clip in clips}) != len(clips):
        raise ValueError("Fixture clip IDs are empty or duplicated")
    for clip in clips:
        audio = path.parent / clip["audio"]
        if not audio.is_file() or digest(audio) != clip["sha256"]:
            raise ValueError(f"Missing or changed audio: {audio}")
        with wave.open(str(audio), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()) != (
                RATE,
                1,
                2,
                clip["frames"],
            ):
                raise ValueError(f"Invalid fixture WAV format or frame count: {audio}")
    return manifest, clips


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def percentile(values, p):
    return sorted(values)[round(p * (len(values) - 1))] if values else None


def interval(group_counts):
    groups = list(group_counts.values())
    if len(groups) < 2:
        return None
    rng = random.Random(163)
    deltas = []
    for _ in range(1000):
        a, b, c, d = map(sum, zip(*rng.choices(groups, k=len(groups)), strict=True))
        deltas.append(c / d - a / b)
    return [percentile(deltas, 0.025), percentile(deltas, 0.975)]


def summarize(clips, rows, supported):
    scored = {
        arm: {clip["id"]: score_clip(clip, rows[arm][clip["id"]]) for clip in clips}
        for arm in supported
    }
    metrics = sorted({key for arm in scored.values() for row in arm.values() for key in row})
    summary = {}
    for arm, values in scored.items():
        counts = {key: [0, 0] for key in metrics}
        for scores in values.values():
            for key, (numerator, denominator) in scores.items():
                counts[key][0] += numerator
                counts[key][1] += denominator
        rows_for_arm = [rows[arm][clip_id] for clip_id in values]
        latencies = [row["latency_ms"] for row in rows_for_arm if "latency_ms" in row]
        chunks = [ms for row in rows_for_arm for ms in row.get("active_chunk_ms", [])]
        summary[arm] = {
            "metrics": {
                key: {"numerator": n, "denominator": d, "rate": rate(n, d)}
                for key, (n, d) in counts.items()
            },
            "latency_ms": {
                "n": len(latencies),
                "p50": percentile(latencies, 0.5),
                "p95": percentile(latencies, 0.95),
            },
            "active_chunk_ms": {"n": len(chunks), "p95": percentile(chunks, 0.95)},
        }

    paired = {}
    if OFF in scored and ON in scored:
        for key in metrics:
            groups = defaultdict(lambda: [0, 0, 0, 0])
            outcomes = Counter()
            for clip in clips:
                clip_id = clip["id"]
                a, b = scored[OFF][clip_id].get(key, (0, 0))
                c, d = scored[ON][clip_id].get(key, (0, 0))
                if b and d:
                    delta = c * b - a * d
                    if key in {
                        "entity_recall",
                        "correction_retained",
                        "correction_reading_retained",
                    }:
                        delta *= -1
                    outcomes["wins" if delta < 0 else "losses" if delta > 0 else "ties"] += 1
                    group = groups[clip["group"]]
                    group[:] = [x + y for x, y in zip(group, (a, b, c, d), strict=True)]
            a, b, c, d = map(sum, zip(*groups.values(), strict=True)) if groups else (0, 0, 0, 0)
            paired[key] = dict(
                off=[a, b],
                on=[c, d],
                delta_on_minus_off=c / d - a / b if b and d else None,
                groups=len(groups),
                delta_ci95=interval(groups),
                **{key: outcomes[key] for key in ("wins", "losses", "ties")},
            )
    return {"clips": len(clips), "arms": summary, "paired_beam": paired}


def score_run(manifest_path, run):
    if run["version"] != VERSION or run["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Run and fixture manifest do not match")
    _, clips = load_clips(manifest_path, run["groups"])
    unsupported = MODELS[run["model"]]
    supported = [arm for arm in ARMS if arm not in unsupported]
    ids = {clip["id"]: clip for clip in clips}
    expected = {(arm, clip_id) for arm in supported for clip_id in ids}
    rows = {arm: {} for arm in supported}
    for row in run["rows"]:
        arm, clip_id = row["arm"], row["id"]
        if (arm, clip_id) not in expected:
            raise ValueError(f"Unexpected or duplicate result: {arm}/{clip_id}")
        if row["sha256"] != ids[clip_id]["sha256"]:
            raise ValueError(f"Result audio hash disagrees for {clip_id}")
        if row["status"] not in {"ok", "decode_error"}:
            raise ValueError(f"Invalid result status: {row['status']}")
        if row["status"] == "ok" and not isinstance(row["text"], str):
            raise ValueError(f"Invalid transcript: {arm}/{clip_id}")
        if row["status"] == "decode_error" and not row.get("error"):
            raise ValueError(f"Missing decode error detail: {arm}/{clip_id}")
        rows[arm][clip_id] = row
        expected.remove((arm, clip_id))
    if expected:
        raise ValueError(f"Incomplete run: {len(expected)} missing results; first {min(expected)}")

    strata = defaultdict(list)
    splits = defaultdict(list)
    for clip in clips:
        strata[(clip["speaker"], clip["condition"])].append(clip)
        splits[clip["split"]].append(clip)
    return {
        "scorer_revision": SCORER_REVISION,
        "model": run["model"],
        "manifest_sha256": run["manifest_sha256"],
        "selected_groups": run["groups"],
        "metadata": run["metadata"],
        "unsupported": unsupported,
        "overall": summarize(clips, rows, supported) if supported else None,
        "by_split": {
            split: summarize(subset, rows, supported)
            for split, subset in sorted(splits.items())
            if supported
        },
        "by_speaker_and_condition": [
            dict(speaker=s, condition=c, **summarize(subset, rows, supported))
            for (s, c), subset in sorted(strata.items())
            if supported
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        report = score_run(args.manifest, json.loads(args.run.read_text()))
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
