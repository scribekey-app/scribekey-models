import glob
import json
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import sherpa_onnx
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

ASR_ROOT = Path(__file__).resolve().parent
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from _common.audio import RATE, load_wav_16k

en, basic = EnglishTextNormalizer(), BasicTextNormalizer()


def mk(d):
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt",
        model_type="nemo_transducer",
        num_threads=2,
    )


rs = {"v3": mk("v3"), "ultra": mk("ultra")}
rng = np.random.default_rng(1)

out = {}
for js in sorted(glob.glob("clips/*.json")):
    name = js.split("/")[-1][:-5]
    with open(js) as f:
        rows = json.load(f)
    norm = en if name.startswith(("libri", "fl_en")) else basic
    pool = [load_wav_16k(r["wav"]) for r in rows]
    refs = [norm(r["ref"]) for r in rows]
    for cond in ("clean", "babble5dB"):
        hyps = {k: [] for k in rs}
        dur = 0
        tm = dict.fromkeys(rs, 0.0)
        for i, _r in enumerate(rows):
            x = pool[i]
            if cond != "clean":
                b = np.zeros_like(x)
                for j in rng.choice(len(pool), 3, replace=False):
                    y = pool[j]
                    y = np.resize(y, len(x))
                    b += y
                g = np.sqrt(np.mean(x**2) / (np.mean(b**2) + 1e-9) / 10 ** (5 / 10))
                x = x + g * b
            dur += len(x) / RATE
            for k, rc in rs.items():
                s = rc.create_stream()
                s.accept_waveform(RATE, x)
                t = time.time()
                rc.decode_stream(s)
                tm[k] += time.time() - t
                hyps[k].append(norm(s.result.text))
        keep = [i for i, r in enumerate(refs) if r.strip()]
        res = {k: jiwer.wer([refs[i] for i in keep], [hyps[k][i] for i in keep]) for k in rs}
        # per-clip paired win/loss
        pc = {k: [jiwer.wer(refs[i], hyps[k][i]) if hyps[k][i] else 1.0 for i in keep] for k in rs}
        d = np.array(pc["ultra"]) - np.array(pc["v3"])
        out[f"{name}/{cond}"] = {
            "n": len(keep),
            "audio_s": round(dur),
            "wer": {k: round(v * 100, 2) for k, v in res.items()},
            "ultra_better": int((d < 0).sum()),
            "ultra_worse": int((d > 0).sum()),
            "rtfx": {k: round(dur / tm[k], 1) for k in rs},
        }
        print(name, cond, out[f"{name}/{cond}"], flush=True)
with open("bench_out.json", "w") as f:
    json.dump(out, f, indent=1)
