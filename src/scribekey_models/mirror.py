"""ScribeKey's own copies of the speech models it lists, so a deleted or gated upstream page breaks no download."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scribekey_models.guardrails import OWN_COPY_PREFIX, file_urls
from scribekey_models.health import probe_source_metadata

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = OWN_COPY_PREFIX.removeprefix("https://huggingface.co/").rstrip("/")


@dataclass(frozen=True)
class Licence:
    """A licence that allows an unchanged copy, and what the copy has to carry."""

    card: str
    text: str
    credit: str
    notice: str = ""


NVIDIA_LICENCE = (
    "https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
)
# Read a licence before adding it here. MIT is absent because its text names the holder: copy it from the source model.
LICENCES = {
    "Apache-2.0": Licence("license: apache-2.0", "LICENSE", "the Apache License 2.0"),
    "CC-BY-4.0": Licence(
        "license: cc-by-4.0",
        "assets/licences/CC-BY-4.0.txt",
        "[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)",
    ),
    "NVIDIA Open Model License": Licence(
        f"license: other\nlicense_name: nvidia-open-model-license\nlicense_link: {NVIDIA_LICENCE}",
        "assets/licences/NVIDIA-Open-Model-License.txt",
        "the NVIDIA Open Model License, by NVIDIA Corporation (see `NOTICE`)",
        "Licensed by NVIDIA Corporation under the NVIDIA Open Model License\n",
    ),
    "OpenMDW-1.1": Licence(
        "license: other\nlicense_name: openmdw-1.1\nlicense_link: https://openmdw.ai/license/1-1/",
        "assets/licences/OpenMDW-1.1.txt",
        "the OpenMDW License Agreement 1.1",
    ),
}


def licence_for(model: dict[str, Any]) -> Licence:
    licence_id = model["provenance"]["licenseId"]
    if licence_id not in LICENCES:
        raise ValueError(
            f"No licence '{licence_id}' in mirror.py. Read it, check it allows a public copy, then add it to LICENCES."
        )
    return LICENCES[licence_id]


def copy_repository(model: dict[str, Any]) -> str:
    return f"{ACCOUNT}/{model['provenance']['exportRepository'].split('/')[-1]}"


def model_card(model: dict[str, Any], also_credit: str = "") -> str:
    source = model["provenance"]
    export, original = source["exportRepository"], source["sourceModel"]
    licence = licence_for(model)
    credit = f" It also builds on {also_credit}." if also_credit else ""
    return f"""---
{licence.card}
---
Unchanged copy of [{export}](https://huggingface.co/{export}) at revision `{source["exportRevision"]}`, an ONNX
export of [{original}](https://huggingface.co/{original}). ScribeKey keeps it so the app's download does not depend
on one account. Each file's SHA-256 is checked against the ScribeKey catalogue.

Licensed under {licence.credit}. The full text is in `LICENSE`. All credit goes to the authors of both.{credit}
"""


def with_own_copy(text: str, model: dict[str, Any], repository: str, revision: str) -> str:
    """The catalogue YAML with the copy listed under each file's own download, comments and layout kept."""
    for file in model["files"]:
        line = f"        downloadUrl: {file['downloadUrl']}\n"
        if text.count(line) != 1 or file.get("downloadUrls"):
            raise ValueError(
                f"Add the copy of {model['id']}:{file['name']} to speech.yaml by hand."
            )
        copy = f"https://huggingface.co/{repository}/resolve/{revision}/{file['name']}"
        text = text.replace(line, f"{line}        downloadUrls:\n          - {copy}\n")
    return text


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_copy(url: str, file: dict[str, Any]) -> None:
    """Hugging Face states the SHA-256 of a large file. A small one is downloaded again."""
    stated = probe_source_metadata(url, 30.0).sha256
    if stated is None:
        with urllib.request.urlopen(url, timeout=60) as response:
            stated = hashlib.sha256(response.read()).hexdigest()
    if stated != file["sha256"]:
        raise ValueError(f"{url} has SHA-256 {stated}, not {file['sha256']}")


def copy_model(model: dict[str, Any], catalogue: Path, *, also_credit: str = "") -> str:
    """Copies one model to ScribeKey's account, checks it there and lists it in the catalogue. Returns its page."""
    licence, repository = licence_for(model), copy_repository(model)
    with_own_copy(catalogue.read_text(encoding="utf-8"), model, repository, "0" * 40)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for file in model["files"]:
            target = root / file["name"]
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-o", str(target), file["downloadUrl"]],
                check=True,
            )
            if _sha256(target) != file["sha256"]:
                raise ValueError(
                    f"{file['downloadUrl']} no longer matches the catalogue. Nothing was uploaded."
                )
        (root / "README.md").write_text(model_card(model, also_credit), encoding="utf-8")
        (root / "LICENSE").write_bytes((ROOT / licence.text).read_bytes())
        if licence.notice:
            (root / "NOTICE").write_text(licence.notice, encoding="utf-8")
        message = f"Unchanged copy of {model['provenance']['exportRepository']}"
        subprocess.run(
            ["hf", "upload", repository, str(root), ".", "--commit-message", message], check=True
        )
    with urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repository}", timeout=30
    ) as response:
        revision = json.load(response)["sha"]
    for file in model["files"]:
        _check_copy(f"https://huggingface.co/{repository}/resolve/{revision}/{file['name']}", file)
    text = with_own_copy(catalogue.read_text(encoding="utf-8"), model, repository, revision)
    catalogue.write_text(text, encoding="utf-8")
    return f"https://huggingface.co/{repository}"


def copy_status(model: dict[str, Any]) -> str:
    owned = [any(url.startswith(OWN_COPY_PREFIX) for url in file_urls(f)) for f in model["files"]]
    return f"{sum(owned)}/{len(owned)} files copied"
