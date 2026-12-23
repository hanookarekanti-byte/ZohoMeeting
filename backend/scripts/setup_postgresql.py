import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from postgresql_store import ensure_schema, replace_transcript_segments, upsert_meeting


def sync_recording(meeting_id: str, directory: Path) -> int:
    metadata_path = directory / "embeddings" / "embedding_metadata.json"
    embeddings_path = directory / "embeddings" / "embeddings.npy"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    passages = metadata.get("passages")
    if not isinstance(passages, list):
        raise ValueError(f"Invalid passages in {metadata_path}")

    embeddings = None
    model_name = metadata.get("model")
    if embeddings_path.is_file():
        embeddings = np.load(embeddings_path, mmap_mode="r")

    title = directory.name
    upsert_meeting(
        meeting_id,
        title,
        status="ready",
        source_path=str(directory),
        embedding_model=model_name,
        metadata=metadata,
    )
    return replace_transcript_segments(
        meeting_id,
        passages,
        embeddings=embeddings,
        model_name=model_name,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create and optionally populate the local PostgreSQL schema."
    )
    parser.add_argument(
        "--sync-data",
        action="store_true",
        help="Sync embedding metadata and passages under data/recordings.",
    )
    args = parser.parse_args()

    ensure_schema()
    print("[SUCCESS] PostgreSQL schema is ready.")

    if args.sync_data:
        recordings_root = PROJECT_ROOT / "data" / "recordings"
        synced = 0
        for directory in sorted(recordings_root.iterdir()):
            if directory.is_dir():
                try:
                    count = sync_recording(directory.name, directory)
                    synced += count
                except (FileNotFoundError, ValueError) as exc:
                    print(f"[SKIP] {directory.name}: {exc}")
        print(f"[SUCCESS] Synced {synced} transcript segments.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
