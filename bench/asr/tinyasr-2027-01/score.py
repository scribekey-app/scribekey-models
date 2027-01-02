"""Score runs: score.py <data_dir> <results.json> <runs_dir> [<runs_dir> ...]

A run is <system>[+hints].<set>.jsonl from rivals.py, sherpa_cli.py or the December benches, or bench.c's raw
output, whose event arrays are joined here. WER, entity match and the 95% paired bootstrap are
bench/asr/cohere-transcribe-2's; differences are against BASELINE, what the app recommends on a Standard phone.
`numbers` is the share of FLEURS's numerals written correctly. For a live run, `revisedWords` is how many of every
100 words on screen change at an update, leaving out the last word, and `committedByStop` is the share of final
words that could no longer change when the recording stopped.
"""

import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import jiwer
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

ASR_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ASR_ROOT), str(ASR_ROOT / "cohere-transcribe-2"), str(ASR_ROOT / "entities")]

import cases
from _common.scoring import N_BOOT, boot_rate, ci95, hint_list, key, spans
from score import fleurs_entities

BASELINE = "moonshine-v2-base-en"
SETS = ("fleurs_en", "fleurs_en_sub", "libri_other", "entities", "noisy", "nonspeech")
norm = EnglishTextNormalizer()
rng = np.random.default_rng(20270102)


def join(words: list[dict]) -> str:
    return "".join(("" if w.get("join") else " ") + w["text"] for w in words).strip()


def read_live(events: list[dict]) -> tuple[str, dict]:
    committed, before_stop, shown, revised, first = [], 0, 0, 0, None
    previous: list[str] = []
    for push in events:
        for e in push["e"]:
            if e["type"] == "commit":
                committed += e["words"]
            elif e["type"] == "replace":
                committed = list(e["words"])
            elif e["type"] == "partial":
                view = [key(w["text"]) for w in committed + e["open"] + e["tail"]]
                if view and first is None:
                    first = push["at"]
                settled = previous[:-1]  # the word still being spoken is expected to change
                kept = SequenceMatcher(None, settled, view, autojunk=False).get_matching_blocks()
                shown += len(settled)
                revised += len(settled) - sum(block.size for block in kept)
                previous = view
        if push["at"] >= 0:
            before_stop = len(committed)
    return join(committed), {
        "shown": shown,
        "revised": revised,
        "first": first,
        "before": before_stop,
        "final": len(committed),
    }


def read_run(path: Path) -> dict[str, dict]:
    rows = {}
    with open(path) as f:
        for r in map(json.loads, f):
            if "events" in r:
                if "finishSeconds" in r:
                    r["hyp"], r["live"] = read_live(r["events"])
                else:
                    r["hyp"] = join([w for piece in r["events"] for w in piece])
            rows[r["id"]] = r
    return rows


def numerals(text: str) -> Counter:
    return Counter(w for w in norm(text).split() if any(c.isdigit() for c in w))


def measure(rows: list[dict], clip_set: str, hyps: dict[str, dict]) -> dict:
    texts = [hyps[r["id"]]["hyp"] for r in rows]
    errors, words, hit, total = [], [], [], []
    for row, text in zip(rows, texts, strict=True):
        ref = norm(row["ref"])
        m = jiwer.process_words(ref, norm(text) or "<empty>")
        errors.append(m.substitutions + m.deletions + m.insertions)
        words.append(len(ref.split()))
        entities = (
            row["terms"]
            if clip_set in ("entities", "noisy")
            else fleurs_entities(row["raw"])
            if clip_set.startswith("fleurs")
            else []
        )
        hit.append(sum(key(e) in spans(text) for e in entities))
        total.append(len(entities))
    out = {k: np.array(v, float) for k, v in zip("ewht", (errors, words, hit, total), strict=True)}
    if clip_set.startswith("fleurs"):
        pairs = [(numerals(r["ref"]), numerals(t)) for r, t in zip(rows, texts, strict=True)]
        said = sum(sum(a.values()) for a, _ in pairs)
        out["numbers"] = round(100 * sum(sum((a & b).values()) for a, b in pairs) / said, 1)
    out["empty"] = sum(not t for t in texts)
    out["decode"] = sum(hyps[r["id"]]["decodeSeconds"] for r in rows)
    out["live"] = [hyps[r["id"]]["live"] for r in rows if "live" in hyps[r["id"]]]
    out["hyps"] = hyps
    return out


def main():
    data, dest = Path(sys.argv[1]), Path(sys.argv[2])
    sets = {}
    for s in SETS:
        with open(data / f"{s}.jsonl") as f:
            sets[s] = [json.loads(line) for line in f]
    hints = {r["id"]: hint_list(r, cases.DICTIONARY) for r in sets["entities"]}
    runs: dict[str, dict[str, dict]] = {s: {} for s in SETS}
    for folder in sys.argv[3:]:
        for path in sorted(Path(folder).glob("*.jsonl")):
            system, clip_set = path.name[: -len(".jsonl")].rsplit(".", 1)
            hyps = read_run(path)
            for s in (clip_set, "fleurs_en_sub") if clip_set == "fleurs_en" else (clip_set,):
                if all(r["id"] in hyps for r in sets[s]):
                    runs[s].setdefault(system, measure(sets[s], s, hyps))
                else:
                    print("incomplete", path.name, file=sys.stderr)
    report = {}
    for s in SETS:
        rows, report[s] = sets[s], {}
        idx = rng.integers(0, len(rows), (N_BOOT, len(rows)))
        base = runs[s].get(BASELINE)
        for system, m in sorted(runs[s].items()):
            if s == "nonspeech":
                report[s][system] = {"clipsWithText": len(rows) - m["empty"], "clips": len(rows)}
                continue
            wer = boot_rate(m["e"], m["w"], idx)
            r = {"wer": round(100 * m["e"].sum() / m["w"].sum(), 2), "werCi": ci95(wer)}
            if base and system != BASELINE:
                r["werDelta"] = ci95(wer - boot_rate(base["e"], base["w"], idx))
            if m["t"].sum():
                ent = boot_rate(m["h"], m["t"], idx)
                r["entity"] = round(100 * m["h"].sum() / m["t"].sum(), 2)
                r["entityCi"] = ci95(ent)
                if base and system != BASELINE:
                    r["entityDelta"] = ci95(ent - boot_rate(base["h"], base["t"], idx))
            if "numbers" in m:
                r["numbers"] = m["numbers"]
            r["emptyClips"] = m["empty"]
            r["hostRealTimeFactor"] = round(sum(x["seconds"] for x in rows) / m["decode"], 1)
            if s in ("entities", "noisy") and "+hints" in system:
                r["unsaidHintTermsWritten"] = sum(
                    sum(
                        key(t) in spans(m["hyps"][x["id"]]["hyp"])
                        for t in hints[x["id"]]
                        if t not in x["terms"]
                    )
                    for x in rows
                )
            if m["live"]:
                total = {
                    k: sum(x[k] or 0 for x in m["live"])
                    for k in ("shown", "revised", "before", "final")
                }
                firsts = sorted(x["first"] for x in m["live"] if x["first"] is not None)
                r["revisedWords"] = round(100 * total["revised"] / total["shown"], 1)
                r["committedByStop"] = round(100 * total["before"] / total["final"], 1)
                r["firstWordsAtSecondsMedian"] = firsts[len(firsts) // 2]
            report[s][system] = r
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=1) + "\n")
    for s, systems in report.items():
        for system, r in systems.items():
            print(s, system, json.dumps(r))


if __name__ == "__main__":
    main()
