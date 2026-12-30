"""Granite TurboCTC int8 ONNX: front end and CTC greedy decode, 2 CPU threads."""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fleurs"))
import measure


def load(model: Path):
    torch.set_num_threads(measure.THREADS)
    options = ort.SessionOptions()
    options.intra_op_num_threads = measure.THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model / "onnx/model_int8.onnx"), options, providers=["CPUExecutionProvider"]
    )
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    mel = torchaudio.transforms.MelSpectrogram(
        16000, n_fft=512, win_length=400, hop_length=160, n_mels=80
    )

    def features(wave):
        x = torch.from_numpy(wave)[None]
        n_frames = 2 * -(-(x.shape[1] // 160) // 2)
        n_frames = max(n_frames, 8)
        need = (n_frames - 1) * 160 + 1
        if x.shape[1] < need:
            x = torch.nn.functional.pad(x, (0, need - x.shape[1]))
        m = mel(x)[..., :n_frames].clip(min=1e-10).log10()
        m = torch.maximum(m, m.amax(dim=(-2, -1), keepdim=True) - 8.0) / 4 + 1
        m = torch.cat((m, torchaudio.functional.compute_deltas(m, win_length=3)), dim=-2)
        m = m.transpose(-2, -1).contiguous()
        return m.reshape(1, -1, 2 * m.shape[-1]).numpy()

    def transcribe(audio):
        texts = []
        for part in measure.segments(audio, measure.MAX_SEGMENT_SECONDS):
            logits = session.run(
                ["logits"], {"input_features": features(np.asarray(part, np.float32))}
            )[0]
            ids, prev = [], -1
            for i in logits[0].argmax(-1):
                if i != prev and i != 0:
                    ids.append(int(i))
                prev = i
            texts.append(tok.decode(ids).strip())
        return " ".join(t for t in texts if t)

    return transcribe
