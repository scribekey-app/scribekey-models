"""Transcribe one clip set with one system; writes <out>/<system>[+hints].<set>.jsonl.

    run.py <system> <set> <data_dir> <out_dir> [--hints]

Systems (all CPU, 2 threads, greedy, language fixed to English):
  parakeet-unified   catalogue export of today's English default, sherpa-onnx 2.0.2 (nemo_transducer)
  nano-sherpa-int8   Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8, sherpa-onnx 2.0.2 (cohere_transcribe), clean mode
  rumble-sherpa-int8 csukuangfj/sherpa-onnx-rumble-2-flash-int8-2026-12-04, sherpa-onnx 2.0.2 (qwen3_asr)
  qwen3-asr          the catalogue's Qwen3-ASR 0.6B export, for the hints comparison only
  rumble-q8 / rumble-q5  AtomicChat GGUF through llama-server (llama.cpp b12774, has the qwen3a tail fix #32697), -ngl 0
  nano-hf / t2-hf    CohereLabs checkpoints in transformers (fp32), clean mode; t2-hf runs on MPS (accuracy only)

--hints gives each clip a 30-term Dictionary list (its own terms plus seeded fillers), the app's
Qwen3-ASR cap (MAX_PROMPT_HOTWORDS). Parakeet takes them as hotwords at score 1.5 with modified beam
search (the app's HOTWORDS_SCORE); Qwen3-ASR as the stream's hotwords option, as the app does; Nano
(transformers only) through the decoder's <|startofcontext|> slot, which the model card does not document.
"""

import base64
import json
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "entities"))
sys.path.insert(0, str(HERE.parent / "fleurs"))
import cases

THREADS = 2
RATE = 16000
HINTS = 30
MODELS = Path(os.environ.get("BENCH_MODELS", "/Volumes/MacDev/scribekey-bench/cohere/models"))
APP = Path(os.environ.get("SCRIBEKEY_APP", ""))  # app checkout, for the bundled hotwords vocabulary


def hint_list(row: dict) -> list[str]:
    rng = random.Random(row["id"])
    others = [t for t in cases.DICTIONARY if t not in row.get("terms", [])]
    return row.get("terms", []) + rng.sample(others, HINTS - len(row.get("terms", [])))


def sherpa_system(name: str, hints: bool):
    import sherpa_onnx

    if name == "parakeet-unified":
        import measure  # bench/asr/fleurs: catalogue entry, pinned download, sha256 check

        model = measure.entry("parakeet-unified-0.6b")
        d = measure.fetch_model(model)
        kw = {
            "encoder": f"{d}/encoder.int8.onnx",
            "decoder": f"{d}/decoder.int8.onnx",
            "joiner": f"{d}/joiner.int8.onnx",
            "tokens": f"{d}/tokens.txt",
            "model_type": "nemo_transducer",
            "num_threads": THREADS,
        }
        if hints:
            kw.update(
                decoding_method="modified_beam_search",
                hotwords_score=1.5,
                modeling_unit="bpe",
                bpe_vocab=str(APP / "app/src/main/assets/hotwords/parakeet-unified-0.6b.bpe.vocab"),
            )
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(**kw)

        def stream(h):
            return rec.create_stream("/".join(h)) if h else rec.create_stream()
    elif name == "nano-sherpa-int8":
        d = MODELS / "nano-sherpa-int8"
        rec = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=f"{d}/encoder.onnx",
            decoder=f"{d}/decoder.onnx",
            tokens=f"{d}/tokens.txt",
            language="en",
            use_itn=True,
            num_threads=THREADS,
        )
        if hints:
            raise SystemExit("sherpa-onnx cohere_transcribe takes no hotwords")

        def stream(h):
            return rec.create_stream()
    elif name in ("rumble-sherpa-int8", "qwen3-asr"):
        if name == "qwen3-asr":
            import measure

            d = measure.fetch_model(measure.entry("qwen3-asr-0.6b"))
        else:
            d = MODELS / "rumble-sherpa-int8"
        rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=f"{d}/conv_frontend.onnx",
            encoder=f"{d}/encoder.int8.onnx",
            decoder=f"{d}/decoder.int8.onnx",
            tokenizer=f"{d}/tokenizer",
            num_threads=THREADS,
        )

        def stream(h):
            s = rec.create_stream()
            if h:
                s.set_option("hotwords", ",".join(t.replace(",", " ") for t in h))
            return s
    else:
        raise SystemExit(name)

    def transcribe(audio, h):
        import measure

        texts = []
        for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
            s = stream(h)
            s.accept_waveform(RATE, part)
            rec.decode_stream(s)
            texts.append(s.result.text.strip())
        return " ".join(t for t in texts if t)

    return transcribe


def gguf_system(name: str, hints: bool):
    model, mmproj = {
        "rumble-q8": ("Rumble-2-Flash-Q8_0.gguf", "mmproj-Rumble-2-Flash-F16.gguf"),
        "rumble-q5": ("Rumble-2-Flash-AD-Q5_K_M.gguf", "mmproj-Rumble-2-Flash-Q8_0.gguf"),
    }[name]
    if hints:
        raise SystemExit("GGUF runs measure accuracy and speed only")
    port = 18080 + (name == "rumble-q5")
    with open(Path(os.environ.get("TMPDIR", "/tmp")) / f"{name}.server.log", "w") as log:
        server = subprocess.Popen(
            [
                "/usr/bin/time",
                "-l",
                "llama-server",
                "-m",
                str(MODELS / "rumble" / model),
                "--mmproj",
                str(MODELS / "rumble" / mmproj),
                "-ngl",
                "0",
                "--no-mmproj-offload",
                "-t",
                str(THREADS),
                "--port",
                str(port),
                "-c",
                "4096",
                "--temp",
                "0",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
            break
        except (urllib.error.URLError, OSError):
            time.sleep(1)
    import atexit
    import io

    atexit.register(lambda: (server.terminate(), server.wait()))

    def transcribe(audio, h):
        buf = io.BytesIO()
        sf.write(buf, audio, RATE, format="WAV", subtype="PCM_16")
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(buf.getvalue()).decode(),
                                "format": "wav",
                            },
                        }
                    ],
                }
            ],
            "temperature": 0,
            "chat_template_kwargs": {"language": "English"},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"][
            "content"
        ].strip()

    return transcribe


def hf_system(name: str, hints: bool):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(THREADS)
    repo, rev, device = {
        "nano-hf": (
            "CohereLabs/cohere-transcribe-2.0-nano",
            "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
            "cpu",
        ),
        "t2-hf": (
            "CohereLabs/cohere-transcribe-2.0",
            "48365bd792a8542f8a833ee468c261106a9dc80d",
            "mps",
        ),
    }[name]
    processor = AutoProcessor.from_pretrained(repo, revision=rev)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(repo, revision=rev, dtype=torch.float32)
        .to(device)
        .eval()
    )
    tok = processor.tokenizer

    def transcribe(audio, h):
        inputs = processor.apply_transcription_request(
            audio, language="en", transcript_mode="clean"
        )
        if h:  # undocumented: words between <|startofcontext|> and <|startoftranscript|>
            ids = (
                inputs["decoder_input_ids"]
                if "decoder_input_ids" in inputs
                else inputs["input_ids"]
            )
            soc = tok.convert_tokens_to_ids("<|startofcontext|>")
            ctx = tok(" " + " ".join(h), add_special_tokens=False)["input_ids"]
            rows = [r.tolist() for r in ids]
            rows = [r[: r.index(soc) + 1] + ctx + r[r.index(soc) + 1 :] for r in rows]
            key = "decoder_input_ids" if "decoder_input_ids" in inputs else "input_ids"
            inputs[key] = torch.tensor(rows)
            if "decoder_attention_mask" in inputs:
                inputs["decoder_attention_mask"] = torch.ones_like(inputs[key])
        inputs = inputs.to(device, dtype=torch.float32)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=448)
        if h:  # the returned sequence starts with the prompt, context included: keep what was generated
            return " ".join(
                t.strip()
                for t in tok.batch_decode(out[:, len(rows[0]) :], skip_special_tokens=True)
            )
        return processor.decode(
            out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )[0].strip()

    return transcribe


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    system, clip_set, data, out = args[0], args[1], Path(args[2]), Path(args[3])
    hints = "--hints" in sys.argv
    with open(data / f"{clip_set}.jsonl") as f:
        rows = [json.loads(line) for line in f]
    if system.endswith("-hf"):
        transcribe = hf_system(system, hints)
    elif system.startswith("rumble-q"):
        transcribe = gguf_system(system, hints)
    else:
        transcribe = sherpa_system(system, hints)
    x, _ = sf.read(rows[-1]["wav"], dtype="float32")
    transcribe(x, hint_list(rows[-1]) if hints else [])  # warm-up
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{system}{'+hints' if hints else ''}.{clip_set}.jsonl"
    with open(path, "w") as f:
        for row in rows:
            audio, _ = sf.read(row["wav"], dtype="float32")
            h = hint_list(row) if hints else []
            t = time.perf_counter()
            hyp = transcribe(audio, h)
            dt = time.perf_counter() - t
            f.write(
                json.dumps({"id": row["id"], "hyp": hyp, "decodeSeconds": round(dt, 4), "hints": h})
                + "\n"
            )
            f.flush()
    print(path, flush=True)


if __name__ == "__main__":
    main()
