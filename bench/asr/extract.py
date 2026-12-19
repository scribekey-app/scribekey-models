import io
import json
import os
import sys

import pyarrow.parquet as pq
import soundfile as sf


def extract_clips(src: str, name: str, n: int, root: str | None = None) -> dict[str, object]:
    pf = pq.ParquetFile(src)
    cols = pf.schema.names
    tcol = "transcription" if "transcription" in cols else "text"
    rows: list[dict[str, object]] = []
    seen = 0
    stride = max(1, pf.metadata.num_rows // n)
    base = f"{root}/clips" if root else "clips"
    os.makedirs(f"{base}/{name}", exist_ok=True)
    for b in pf.iter_batches(batch_size=64):
        for r in b.to_pylist():
            if seen % stride == 0 and len(rows) < n:
                a = r["audio"] if "audio" in r else {"bytes": r["bytes"]}
                x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                p = f"{base}/{name}/{len(rows):03d}.wav"
                sf.write(p, x, sr)
                rows.append({"wav": p, "ref": r[tcol]})
            seen += 1
        if len(rows) >= n:
            break
    with open(f"{base}/{name}.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle)
    audio_s = sum(sf.info(r["wav"]).duration for r in rows)
    return {
        "rows": rows,
        "rows_in_shard": pf.metadata.num_rows,
        "stride": stride,
        "tcol": tcol,
        "audio_s": audio_s,
    }


def main() -> None:
    src, name, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    root = sys.argv[4] if len(sys.argv) > 4 else None
    result = extract_clips(src, name, n, root=root)
    print(name, len(result["rows"]), result["audio_s"])


if __name__ == "__main__":
    main()
