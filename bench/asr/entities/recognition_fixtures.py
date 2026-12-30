"""Render independently authored recognition fixtures with eSpeak NG 1.52.0."""

import argparse
import hashlib
import json
import random
import subprocess
import tempfile
import wave
from pathlib import Path
from struct import pack, unpack

RATE = 16_000
VERSION = 1
ENGINE = "1.52.0"
VOICES = {"us": "en-us", "gb": "en-gb"}
HINTS = ["April Reed", "Misty Vale", "Watermark", "Marek", "Cairns"]

# Group by confusable pair or utterance family before applying any voice or corruption.
# A segment may use a language override for a name. The target text is independent of
# the phonetic spellings passed to eSpeak.
GROUPS = {
    "reed": (
        "development",
        [
            {"id": "name", "ref": "File it under April Reed", "entity": "April Reed"},
            {
                "id": "ordinary",
                "ref": "File it under April read",
                "ordinary": ["April read", "April Reed"],
            },
        ],
    ),
    "vale": (
        "evaluation",
        [
            {"id": "name", "ref": "The guide mentions Misty Vale", "entity": "Misty Vale"},
            {
                "id": "ordinary",
                "ref": "The guide mentions misty veil",
                "ordinary": ["misty veil", "Misty Vale"],
            },
        ],
    ),
    "boundary": (
        "evaluation",
        [
            {
                "id": "joined",
                "ref": "Look for the watermark",
                "boundary": ["watermark", "water mark"],
            },
            {
                "id": "split",
                "ref": "Put a water mark beside it",
                "boundary": ["water mark", "watermark"],
            },
        ],
    ),
    "marek": (
        "evaluation",
        [
            {
                "id": "native",
                "ref": "Ask Marek first",
                "segments": [("Ask", None), ("Marek", "pl"), ("first", None)],
                "entity": "Marek",
                "condition": "native-name",
            },
            {
                "id": "english",
                "ref": "Ask Marek first",
                "spoken": "Ask Mah reck first",
                "entity": "Marek",
            },
        ],
    ),
    "cairns": (
        "evaluation",
        [
            {
                "id": "au",
                "ref": "Send the parcel to Cairns",
                "spoken": "Send the parcel to cans",
                "entity": "Cairns",
                "condition": "en-AU-pronunciation-proxy",
            },
            {
                "id": "ordinary",
                "ref": "Send the parcel with the cans",
                "ordinary": ["cans", "Cairns"],
            },
        ],
    ),
    "digits": (
        "evaluation",
        [
            {
                "id": "code",
                "ref": "Label it B7 K772",
                "spoken": "Label it B seven K seven seven two",
            },
            {"id": "count", "ref": "Count 2 7 7 2", "spoken": "Count two seven seven two"},
        ],
    ),
    "correction": (
        "evaluation",
        [
            {
                "id": "retry",
                "ref": "Set it to nine sorry set it to five",
                "correction": "set it to five",
            },
            {
                "id": "interruption",
                "ref": "Use the east gate no use the west gate",
                "segments": [("Use the east gate", None), ("no use the west gate", None)],
                "correction": "use the west gate",
                "condition": "interruption",
            },
        ],
    ),
    "short": ("evaluation", [{"id": "yes", "ref": "Yes", "condition": "short-word"}]),
    "chunk": (
        "evaluation",
        [{"id": "crossing", "ref": "Waterproofing comes first", "condition": "chunk-crossing"}],
    ),
    "quiet": (
        "evaluation",
        [
            {"id": "zero", "ref": "", "condition": "silence"},
            {"id": "room", "ref": "", "condition": "room"},
        ],
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def noise(frames, seed):
    rng = random.Random(seed)
    level = 0
    for _ in range(frames):
        level = (7 * level + rng.randint(-800, 800)) // 8
        yield level


def synthesize(text, voice, path):
    subprocess.run(
        ["espeak-ng", "-v", voice, "-s", "155", "-w", str(path), "--stdin"],
        input=text,
        text=True,
        check=True,
    )
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 22_050)
        samples = unpack(f"<{wav.getnframes()}h", wav.readframes(wav.getnframes()))
    # Integer linear interpolation avoids resampler and floating-point version drift.
    output = []
    peak = max(map(abs, samples), default=0) or 1
    for frame in range((len(samples) - 1) * RATE // 22_050):
        index, fraction = divmod(frame * 22_050, RATE)
        interpolated = samples[index] * (RATE - fraction) + samples[index + 1] * fraction
        output.append(interpolated * 12_000 // (RATE * peak))
    return output


def render(output):
    engine = subprocess.check_output(["espeak-ng", "--version"], text=True).split()[3]
    if engine != ENGINE:
        raise ValueError(f"Expected eSpeak NG {ENGINE}, found {engine}")
    output.mkdir(parents=True, exist_ok=True)
    clips = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "speech.wav"
        for group, (split, cases) in GROUPS.items():
            for case in cases:
                condition = case.get("condition", "clean")
                variants = VOICES if case["ref"] else {"none": ""}
                for speaker, voice in variants.items():
                    conditions = ["clean", "room"] if condition == "clean" else [condition]
                    for variant in conditions:
                        clip_id = f"{group}-{case['id']}-{speaker}-{variant}"
                        if voice:
                            segments = case.get(
                                "segments", [(case.get("spoken", case["ref"]), None)]
                            )
                            lead = 2_560 if variant == "chunk-crossing" else 1_600
                            samples = [0] * lead
                            for i, (text, override) in enumerate(segments):
                                if i and variant == "interruption":
                                    samples.extend([0] * 4_800)
                                    # Short non-speech burst in the pause.
                                    samples.extend(x * 14 for x in noise(1_600, clip_id))
                                samples.extend(synthesize(text, override or voice, path))
                            # Keep the correction close to the end of the input.
                            samples.extend([0] * 640)
                        else:
                            samples = [0] * (3 * RATE)
                        if variant == "room":
                            samples = [
                                a + b
                                for a, b in zip(samples, noise(len(samples), clip_id), strict=True)
                            ]
                        wav_path = output / f"{clip_id}.wav"
                        with wave.open(str(wav_path), "wb") as wav:
                            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                            wav.writeframes(pack(f"<{len(samples)}h", *samples))
                        annotations = {
                            key: case[key]
                            for key in ("entity", "ordinary", "boundary", "correction")
                            if key in case
                        }
                        clips.append(
                            dict(
                                id=clip_id,
                                group=group,
                                split=split,
                                speaker=f"espeak-{speaker}" if voice else "none",
                                source="synthetic" if voice else "non-speech",
                                voice=voice or None,
                                condition=variant,
                                ref=case["ref"],
                                audio=wav_path.name,
                                frames=len(samples),
                                sha256=digest(wav_path),
                                **annotations,
                            )
                        )
    manifest = {
        "version": VERSION,
        "sample_rate": RATE,
        "synthesizer": f"eSpeak NG {engine}",
        "hints": HINTS,
        "clips": clips,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered {len(clips)} clips into {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
