"""Package Granite as a sherpa-onnx `omnilingual_asr_ctc` model: raw 16 kHz audio in, logits out.

    export_sherpa.py <model_dir> <out_dir>

The log-mel front end goes into the graph, in front of the int8 encoder. sherpa-onnx normalises the
waveform for this model type, so the graph first rescales it to a 0.5 peak, the level
bench/asr/fleurs scores every clip at.
"""

import json
import sys
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F
import torchaudio


class FrontEnd(torch.nn.Module):
    def __init__(self):
        super().__init__()
        mel = torchaudio.transforms.MelSpectrogram(
            16000, n_fft=512, win_length=400, hop_length=160, n_mels=80
        )
        window = torch.zeros(512)
        window[56:456] = torch.hann_window(400)
        angle = 2 * torch.pi * torch.outer(torch.arange(257.0), torch.arange(512.0)) / 512
        self.register_buffer("cos", (torch.cos(angle) * window).unsqueeze(1))
        self.register_buffer("sin", (torch.sin(angle) * window).unsqueeze(1))
        self.register_buffer("bank", mel.mel_scale.fb.T)

    def forward(self, x):
        x = x * (0.5 / x.abs().amax().clamp(min=1e-6))
        padded = F.pad(x.unsqueeze(1), (256, 256), mode="reflect")
        power = (
            F.conv1d(padded, self.cos, stride=160) ** 2
            + F.conv1d(padded, self.sin, stride=160) ** 2
        )
        m = torch.matmul(self.bank, power)
        frames = ((x.shape[1] // 160 + 1) // 2) * 2
        m = m[..., :frames].clamp(min=1e-10).log10()
        m = torch.maximum(m, m.amax() - 8.0) / 4 + 1
        edged = F.pad(m, (1, 1), mode="replicate")
        delta = (edged[..., 2:] - edged[..., :-2]) / 2
        stacked = torch.cat((m, delta), dim=1).transpose(1, 2)
        return stacked.reshape(1, -1, 320)


def package_for_sherpa(encoder_onnx: Path, tokenizer_json: Path, out: Path) -> None:
    """Merge the log-mel front end with the int8 encoder and emit tokens.txt."""
    out.mkdir(parents=True, exist_ok=True)
    encoder = onnx.load(str(encoder_onnx))
    opset = next(o.version for o in encoder.opset_import if o.domain in ("", "ai.onnx"))
    front = out / "front.onnx"
    torch.onnx.export(
        FrontEnd().eval(),
        (torch.randn(1, 48000),),
        str(front),
        input_names=["x"],
        output_names=["front_features"],
        dynamic_axes={"x": {0: "n", 1: "samples"}, "front_features": {0: "n", 1: "frames"}},
        opset_version=opset,
        dynamo=False,
    )
    first = onnx.load(str(front))
    first.ir_version = encoder.ir_version
    del first.opset_import[:]
    first.opset_import.extend(encoder.opset_import)
    merged = onnx.compose.merge_models(
        first, encoder, io_map=[("front_features", "input_features")]
    )
    onnx.save(merged, str(out / "model.int8.onnx"))
    front.unlink()

    vocab = json.loads(tokenizer_json.read_text(encoding="utf-8"))["model"]["vocab"]
    tokens = sorted(vocab.items(), key=lambda kv: kv[1])
    (out / "tokens.txt").write_text(
        "".join(f"{'<blk>' if i == 0 else t} {i}\n" for t, i in tokens), encoding="utf-8"
    )


def main() -> None:
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    package_for_sherpa(model_dir / "onnx/model_int8.onnx", model_dir / "tokenizer.json", out)


if __name__ == "__main__":
    main()
