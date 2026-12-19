import importlib.util
import sys
from pathlib import Path

_SHARED_EXTRACT = Path(__file__).resolve().parents[1] / "extract.py"
_SPEC = importlib.util.spec_from_file_location("_asr_extract", _SHARED_EXTRACT)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Could not load shared extractor at {_SHARED_EXTRACT}")
_SHARED_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SHARED_MODULE)


def main() -> None:
    src, name, n, root = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    result = _SHARED_MODULE.extract_clips(src, name, n, root=root)
    print(
        name,
        len(result["rows"]),
        "rows_in_shard",
        result["rows_in_shard"],
        "stride",
        result["stride"],
        "tcol",
        result["tcol"],
        "audio_s",
        result["audio_s"],
    )


if __name__ == "__main__":
    main()
