from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from project_config import DATA_DIR
from .pipeline import run_identity_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate local speaker identity sidecars without Zoho API calls."
    )
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write identity sidecars here instead of the recording's default directory.",
    )
    parser.add_argument("--max-turns", type=int, default=120)
    parser.add_argument(
        "--sampling-interval-seconds",
        type=float,
        default=1.0,
        help="Target interval between identity frames; transitions are sampled more densely.",
    )
    parser.add_argument(
        "--transition-window-seconds",
        type=float,
        default=0.75,
        help="Time around each diarized interval boundary to sample densely.",
    )
    parser.add_argument(
        "--rebuild-embeddings",
        action="store_true",
        help="Rebuild searchable passages and embeddings after identity processing.",
    )
    args = parser.parse_args()

    recording_id = str(args.recording_id).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", recording_id):
        parser.error("recording-id must contain only letters, numbers, '.', '_' or '-'.")
    if args.sampling_interval_seconds <= 0:
        parser.error("sampling-interval-seconds must be positive.")
    if args.transition_window_seconds < 0:
        parser.error("transition-window-seconds must be non-negative.")

    recording_dir = args.data_dir.expanduser().resolve() / "recordings" / recording_id
    video_path = recording_dir / "original.mp4"
    transcript_path = recording_dir / "transcripts" / "diarized_transcript.json"
    result = run_identity_pipeline(
        recording_id,
        video_path,
        transcript_path,
        output_dir=args.output_dir,
        maximum_turns=max(0, args.max_turns),
        sampling_interval_seconds=args.sampling_interval_seconds,
        transition_window_seconds=args.transition_window_seconds,
    )
    if args.rebuild_embeddings:
        from auto_main import rebuild_recording_embeddings

        searchable_path = (
            recording_dir / "transcripts" / "searchable_passages.json"
        )
        recording_name = recording_id
        if searchable_path.is_file():
            with searchable_path.open("r", encoding="utf-8") as handle:
                previous_passages = json.load(handle)
            if isinstance(previous_passages, dict):
                recording_name = str(
                    previous_passages.get("recording_name") or recording_id
                )
        result["embedding_rebuild"] = rebuild_recording_embeddings(
            recording_dir,
            recording_id,
            recording_name,
            result,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
