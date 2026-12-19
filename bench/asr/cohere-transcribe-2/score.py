"""Score the runs in <out>: WER, entity match, speed, peak memory, paired bootstrap CIs against the default.

    score.py <data_dir> <out_dir> <results.json>

WER is corpus WER after Whisper's English normaliser (jiwer), as bench/asr/fleurs. Entity match is the share
of a set's entities that appear in the transcript: lower-cased, accents and punctuation dropped, and allowed to
span up to four transcript words ("Zigbee 2 MQTT" matches Zigbee2MQTT). FLEURS entities are the capitalised
words of its raw transcription that do not start a sentence (proper nouns, mostly). A 95% interval is the
2.5th to 97.5th percentile of 10,000 resamples of clips; a difference is called only when its paired
interval excludes zero.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

N_BOOT = 10_000
BASELINE = "parakeet-unified"
norm = EnglishTextNormalizer()
rng = np.random.default_rng(20261211)


def key(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s if not unicodedata.combining(c)).lower())


def spans(hyp: str) -> set[str]:
    words = [key(w) for w in re.split(r"[\s\-/]+", hyp)]
    words = [w for w in words if w]
    return {
        "".join(words[i:j])
        for i in range(len(words))
        for j in range(i + 1, min(i + 5, len(words) + 1))
    }


def fleurs_entities(raw: str) -> list[str]:
    out, start = [], True
    for tok in raw.split():
        word = tok.strip("\"'()[],;:")
        if (
            word
            and word[0].isupper()
            and not start
            and word not in ("I", "I'm", "I've", "I'd", "I'll")
            and key(word)
        ):
            out.append(word)
        start = tok.endswith((".", "!", "?"))
    return out


def boot_rate(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return num[idx].sum(axis=1) / np.maximum(den[idx].sum(axis=1), 1)


def ci(samples: np.ndarray, scale=100.0) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo) * scale, 2), round(float(hi) * scale, 2)]


def peak_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    m = re.search(r"(\d+)\s+maximum resident set size", path.read_text())
    return round(int(m.group(1)) / 2**20) if m else None


def main():
    data, out, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    sets = {}
    for s in ("fleurs_en", "fleurs_en_sub", "libri_other", "entities"):
        with open(data / f"{s}.jsonl") as f:
            sets[s] = [json.loads(line) for line in f]
    runs = {}
    paths = sorted(out.glob("*.jsonl"))
    # Runs over the whole of FLEURS also stand for themselves on its every-fourth-clip subset.
    paths += [p for p in paths if p.name.endswith(".fleurs_en.jsonl")]
    seen = set()
    for path in paths:
        run, clip_set = path.name[: -len(".jsonl")].rsplit(".", 1)
        if (run, clip_set) in seen:
            clip_set = "fleurs_en_sub"
        seen.add((run, clip_set))
        with open(path) as f:
            hyps = {r["id"]: r for r in map(json.loads, f)}
        if clip_set == "fleurs_en_sub":
            hyps = {r["id"]: hyps[r["id"]] for r in sets[clip_set] if r["id"] in hyps}
        rows = sets[clip_set]
        if len(hyps) != len(rows):
            print("incomplete", path.name, file=sys.stderr)
            continue
        refs = [norm(r["ref"]) for r in rows]
        texts = [hyps[r["id"]]["hyp"] for r in rows]
        errs, words = [], []
        for ref, hyp in zip(refs, texts):
            m = jiwer.process_words(ref, norm(hyp) or "<empty>")
            errs.append(m.substitutions + m.deletions + m.insertions)
            words.append(len(ref.split()))
        ents = [
            r["terms"]
            if clip_set == "entities"
            else fleurs_entities(r["raw"])
            if clip_set.startswith("fleurs")
            else []
            for r in rows
        ]
        hit = [sum(key(e) in spans(t) for e in es) for es, t in zip(ents, texts)]
        forced = None
        if clip_set == "entities":  # hint-list terms written although never said
            forced = sum(
                sum(key(t) in spans(text) for t in hyps[r["id"]]["hints"] if t not in r["terms"])
                for r, text in zip(rows, texts)
            )
        audio = sum(r["seconds"] for r in rows)
        decode = sum(hyps[r["id"]]["decodeSeconds"] for r in rows)
        system = run.split("+")[0]
        timefile = out / (
            f"{run}.{path.name.rsplit('.', 2)[1]}.server.time"
            if system.startswith("rumble-q")
            else f"{run}.{path.name.rsplit('.', 2)[1]}.time"
        )
        runs[(run, clip_set)] = {
            "errs": np.array(errs, float),
            "words": np.array(words, float),
            "hit": np.array(hit, float),
            "ents": np.array([len(e) for e in ents], float),
            "texts": texts,
            "forced": forced,
            "rtfx": round(audio / decode, 1),
            "peakMb": peak_mb(timefile),
            "languagePrefix": sum(t.lower().startswith("language ") for t in texts),
            "bad": sum(e / max(w, 1) >= 0.5 for e, w in zip(errs, words)),
        }

    result = {"baseline": BASELINE, "sets": {}}
    for clip_set, rows in sets.items():
        idx = rng.integers(0, len(rows), size=(N_BOOT, len(rows)))
        base = runs.get((BASELINE, clip_set))
        table = {}
        for (run, s), r in sorted(runs.items()):
            if s != clip_set:
                continue
            wer_b = boot_rate(r["errs"], r["words"], idx)
            row = {
                "clips": len(rows),
                "wer": round(r["errs"].sum() / r["words"].sum() * 100, 2),
                "werCi": ci(wer_b),
                "realTimeFactor": r["rtfx"],
                "peakRssMb": r["peakMb"],
                "clipsAtHalfWer": int(r["bad"]),
                "startsWithLanguageTag": int(r["languagePrefix"]),
            }
            if r["ents"].sum():
                em_b = boot_rate(r["hit"], r["ents"], idx)
                row.update(
                    entities=int(r["ents"].sum()),
                    entityMatch=round(r["hit"].sum() / r["ents"].sum() * 100, 2),
                    entityMatchCi=ci(em_b),
                )
            if r["forced"] is not None:
                row["unsaidHintTermsWritten"] = int(r["forced"])
            if base is not None and run != BASELINE:
                d = wer_b - boot_rate(base["errs"], base["words"], idx)
                row["werDiffVsBaseline"] = round(
                    (r["errs"].sum() / r["words"].sum() - base["errs"].sum() / base["words"].sum())
                    * 100,
                    2,
                )
                row["werDiffCi"] = ci(d)
                if r["ents"].sum():
                    d = boot_rate(r["hit"], r["ents"], idx) - boot_rate(
                        base["hit"], base["ents"], idx
                    )
                    row["entityMatchDiffVsBaseline"] = round(
                        (r["hit"].sum() / r["ents"].sum() - base["hit"].sum() / base["ents"].sum())
                        * 100,
                        2,
                    )
                    row["entityMatchDiffCi"] = ci(d)
            shipped = runs.get((BASELINE + "+hints", clip_set))
            if shipped is not None and run != BASELINE + "+hints" and r["ents"].sum():
                # The default as the app runs it for someone with a Dictionary: hotwords on.
                d = boot_rate(r["hit"], r["ents"], idx) - boot_rate(
                    shipped["hit"], shipped["ents"], idx
                )
                row["entityMatchDiffVsBaselineWithHints"] = round(
                    (r["hit"].sum() - shipped["hit"].sum()) / r["ents"].sum() * 100, 2
                )
                row["entityMatchDiffVsBaselineWithHintsCi"] = ci(d)
                d = boot_rate(r["errs"], r["words"], idx) - boot_rate(
                    shipped["errs"], shipped["words"], idx
                )
                row["werDiffVsBaselineWithHints"] = round(
                    (r["errs"].sum() - shipped["errs"].sum()) / r["words"].sum() * 100, 2
                )
                row["werDiffVsBaselineWithHintsCi"] = ci(d)
            nohint = runs.get((run.split("+")[0], clip_set))
            if "+hints" in run and nohint is not None:
                d = boot_rate(r["hit"], r["ents"], idx) - boot_rate(
                    nohint["hit"], nohint["ents"], idx
                )
                row["entityMatchDiffVsNoHints"] = round(
                    (r["hit"].sum() - nohint["hit"].sum()) / r["ents"].sum() * 100, 2
                )
                row["entityMatchDiffVsNoHintsCi"] = ci(d)
                d = boot_rate(r["errs"], r["words"], idx) - boot_rate(
                    nohint["errs"], nohint["words"], idx
                )
                row["werDiffVsNoHints"] = round(
                    (r["errs"].sum() - nohint["errs"].sum()) / r["words"].sum() * 100, 2
                )
                row["werDiffVsNoHintsCi"] = ci(d)
            table[run] = row
        result["sets"][clip_set] = table
    dest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for clip_set, table in result["sets"].items():
        print(f"\n## {clip_set}")
        for run, row in table.items():
            print(
                f"{run:28} WER {row['wer']:6.2f} {row['werCi']}  d={row.get('werDiffVsBaseline', '')} {row.get('werDiffCi', '')}"
                f"  EM {row.get('entityMatch', '')} {row.get('entityMatchCi', '')} d={row.get('entityMatchDiffVsBaseline', '')} {row.get('entityMatchDiffCi', '')}"
                f"  vsDefault+hints={row.get('entityMatchDiffVsBaselineWithHints', '')} {row.get('entityMatchDiffVsBaselineWithHintsCi', '')}"
                f"  hintsΔ={row.get('entityMatchDiffVsNoHints', '')} {row.get('entityMatchDiffVsNoHintsCi', '')} forced={row.get('unsaidHintTermsWritten', '')}"
                f"  x{row['realTimeFactor']} {row['peakRssMb']}MB bad={row['clipsAtHalfWer']} lang={row['startsWithLanguageTag']}"
            )


if __name__ == "__main__":
    main()
