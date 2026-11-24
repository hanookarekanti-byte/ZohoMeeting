from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

from .pipeline import MODEL_FILENAME, MODEL_URL

MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
DEFAULT_MODEL_DIRECTORY = (
    Path.home() / ".cache" / "zohomeetingiq" / "speaker_identity"
)


def install_yunet_model(
    destination_directory: Path = DEFAULT_MODEL_DIRECTORY,
) -> Path:
    destination_directory = Path(destination_directory).expanduser()
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / MODEL_FILENAME
    if destination.is_file():
        existing_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
        if existing_hash == MODEL_SHA256:
            return destination

    with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
        content = response.read(2 * 1024 * 1024 + 1)
    if len(content) > 2 * 1024 * 1024:
        raise ValueError("YuNet model download exceeded the 2 MiB safety limit.")
    if hashlib.sha256(content).hexdigest() != MODEL_SHA256:
        raise ValueError("YuNet model SHA-256 verification failed.")

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination_directory,
            prefix=".yunet-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
    return destination


if __name__ == "__main__":
    print(install_yunet_model())
