"""Shared FLEURS dataset config, parquet loading, and profile WAV assembly helpers.

Optional heavy dependencies (`pyarrow.parquet`, `huggingface_hub`, `numpy`, `soundfile`) are
imported lazily inside functions so host profiler workers keep low baseline RSS.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from _common.audio import PEAK_LEVEL, RATE, scale_audio

# transcribe.cpp scripts/wer/languages.py, for the codes this catalogue uses.
FLEURS: dict[str, str] = {
    "af": "af_za",
    "am": "am_et",
    "ar": "ar_eg",
    "as": "as_in",
    "ast": "ast_es",
    "az": "az_az",
    "be": "be_by",
    "bg": "bg_bg",
    "bn": "bn_in",
    "bs": "bs_ba",
    "ca": "ca_es",
    "ceb": "ceb_ph",
    "ckb": "ckb_iq",
    "cs": "cs_cz",
    "cy": "cy_gb",
    "da": "da_dk",
    "de": "de_de",
    "el": "el_gr",
    "en": "en_us",
    "es": "es_419",
    "et": "et_ee",
    "fa": "fa_ir",
    "fi": "fi_fi",
    "fil": "fil_ph",
    "fr": "fr_fr",
    "ga": "ga_ie",
    "gl": "gl_es",
    "gu": "gu_in",
    "ha": "ha_ng",
    "he": "he_il",
    "hi": "hi_in",
    "hr": "hr_hr",
    "hu": "hu_hu",
    "hy": "hy_am",
    "id": "id_id",
    "ig": "ig_ng",
    "is": "is_is",
    "it": "it_it",
    "ja": "ja_jp",
    "jv": "jv_id",
    "ka": "ka_ge",
    "kk": "kk_kz",
    "km": "km_kh",
    "kn": "kn_in",
    "ko": "ko_kr",
    "ky": "ky_kg",
    "lb": "lb_lu",
    "lo": "lo_la",
    "lt": "lt_lt",
    "lv": "lv_lv",
    "mi": "mi_nz",
    "mk": "mk_mk",
    "ml": "ml_in",
    "mn": "mn_mn",
    "mr": "mr_in",
    "ms": "ms_my",
    "mt": "mt_mt",
    "my": "my_mm",
    "nb": "nb_no",
    "ne": "ne_np",
    "nl": "nl_nl",
    "pa": "pa_in",
    "pl": "pl_pl",
    "ps": "ps_af",
    "pt": "pt_br",
    "ro": "ro_ro",
    "ru": "ru_ru",
    "sd": "sd_in",
    "sk": "sk_sk",
    "sl": "sl_si",
    "sr": "sr_rs",
    "sv": "sv_se",
    "sw": "sw_ke",
    "ta": "ta_in",
    "te": "te_in",
    "tg": "tg_tj",
    "th": "th_th",
    "tr": "tr_tr",
    "uk": "uk_ua",
    "ur": "ur_pk",
    "uz": "uz_uz",
    "vi": "vi_vn",
    "xh": "xh_za",
    "yo": "yo_ng",
    "yue": "yue_hant_hk",
    "zh": "cmn_hans_cn",
    "zu": "zu_za",
}

CER_LANGS: set[str] = {"zh", "yue", "ja", "ko", "th", "km", "lo", "my"}


def load_fleurs_test(
    language: str,
    cache_dir: Path,
    *,
    max_clips: int = 0,
    peak_level: float | None = None,
    delete_parquet: bool = False,
) -> list[tuple[str, Any, str]]:
    """Download and decode the google/fleurs test parquet split for `language`."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    config = FLEURS[language]
    parquet_path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=str(cache_dir / "hf"),
    )
    table_rows = pq.read_table(parquet_path, columns=["path", "audio", "transcription"]).to_pylist()
    if max_clips > 0 and max_clips < len(table_rows):
        try:
            import numpy as np

            idx = np.linspace(0, len(table_rows) - 1, max_clips, dtype=int)
            table_rows = [table_rows[int(i)] for i in idx]
        except ImportError:
            if max_clips == 1:
                table_rows = [table_rows[0]]
            else:
                step = (len(table_rows) - 1) / (max_clips - 1)
                table_rows = [table_rows[int(i * step)] for i in range(max_clips)]

    rows: list[tuple[str, Any, str]] = []
    for row in table_rows:
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        if sr != RATE:
            raise SystemExit(f"{language}: FLEURS clip at {sr} Hz")
        if peak_level is not None:
            audio = scale_audio(audio, peak_level)
        clip_id = Path(row["path"] or row["audio"]["path"]).stem
        rows.append((clip_id, audio, row["transcription"]))

    if delete_parquet:
        resolved = Path(parquet_path).resolve()
        if resolved.exists():
            resolved.unlink()
        link = Path(parquet_path)
        if link.exists() or link.is_symlink():
            link.unlink()

    return rows


def ensure_profile_wav(
    wav_path: Path,
    cache_dir: Path,
    *,
    target_seconds: float = 30.8,
    language: str = "en",
) -> Path:
    """Create a deterministic 16 kHz mono WAV from FLEURS test clips if absent."""
    if wav_path.exists():
        return wav_path

    # Import pyarrow lazily so parent and --single processes stay lean (~40 MB RSS before load).
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    config = FLEURS[language]
    parquet_path = hf_hub_download(
        "google/fleurs",
        f"{config}/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
        cache_dir=cache_dir / "hf",
    )
    table_rows = pq.read_table(parquet_path, columns=["audio"]).to_pylist()
    chunks: list[Any] = []
    total_samples = 0
    target_samples = int(target_seconds * RATE)
    for row in table_rows:
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        assert sr == RATE
        audio = scale_audio(audio, PEAK_LEVEL)
        chunks.append(audio)
        total_samples += len(audio)
        if total_samples >= target_samples:
            break
    combined = np.concatenate(chunks)[:target_samples]
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), combined, RATE)
    return wav_path
