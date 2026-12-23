import json
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np

from postgresql_store import (
    ensure_schema,
    log_event,
    replace_transcript_segments,
    upsert_meeting,
    connection,
)
from psycopg.types.json import Jsonb


PROJECT_ROOT = Path(__file__).resolve().parent


def _database_safe_metadata(value):
    if isinstance(value, dict):
        safe = {}
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized.endswith("_path") or normalized.endswith("_dir"):
                continue
            if normalized in {
                "output_dir",
                "source_video_path",
                "pipeline_log_path",
                "audio_path",
                "video_path",
                "path",
                "dir",
                "file",
                "source_file",
                "source_transcript",
            }:
                continue
            safe[key] = _database_safe_metadata(child)
        return safe
    if isinstance(value, list):
        return [_database_safe_metadata(child) for child in value]
    if isinstance(value, str):
        if len(value) >= 3 and value[1:3] == ":\\":
            return None
        if value.startswith("/") or value.startswith("\\\\"):
            return None
    return value


def persist_processed_recording(
    recording_id: str,
    title: str,
    recording_dir: Path,
    manifest: Mapping,
    *,
    cleanup_files: bool = True,
) -> dict:
    ensure_schema()

    video_path = Path(manifest.get("video_path") or recording_dir / "original.mp4")
    if not video_path.is_file():
        raise FileNotFoundError("Processed original.mp4 was not found.")

    embedding_metadata_path = Path(manifest["embedding_metadata_path"])
    passages_path = Path(manifest["searchable_passages_path"])
    embeddings_path = Path(manifest["embeddings_path"])
    final_json_path = Path(manifest["final_json_path"])

    for path in (
        embedding_metadata_path,
        passages_path,
        embeddings_path,
        final_json_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(str(path))

    from r2_store import (
        get_meeting_video_metadata,
        upload_meeting_artifacts,
        upload_meeting_video,
    )

    r2_video = get_meeting_video_metadata(recording_id)
    if r2_video is None or r2_video["bytes"] != video_path.stat().st_size:
        r2_video = upload_meeting_video(video_path, recording_id)
    artifact_candidates = (
        recording_dir / "manifest.json",
        recording_dir / "transcripts" / "diarization_named.json",
        passages_path,
        embedding_metadata_path,
        recording_dir / "recording_details.json",
        recording_dir / "_whisperx" / "final_transcript.json",
        final_json_path,
        embeddings_path,
    )
    artifact_files = {}
    for path in artifact_candidates:
        if not path.is_file():
            continue
        try:
            artifact_name = path.relative_to(recording_dir).as_posix()
        except ValueError:
            artifact_name = path.name
        artifact_files[artifact_name] = path
    r2_artifacts = upload_meeting_artifacts(recording_id, artifact_files)
    video_storage = "r2"
    database_metadata = _database_safe_metadata(dict(manifest))
    database_metadata["video_storage"] = video_storage
    database_metadata["r2_artifacts"] = r2_artifacts
    embedding_metadata = json.loads(
        embedding_metadata_path.read_text(encoding="utf-8")
    )

    upsert_meeting(
        recording_id,
        title,
        status="persisting",
        source_path=None,
        r2_bucket=r2_video["bucket"],
        r2_object_key=r2_video["key"],
        r2_public_url=None,
        embedding_model=embedding_metadata.get("model"),
        metadata=database_metadata,
    )

    passage_data = json.loads(passages_path.read_text(encoding="utf-8"))
    passages = passage_data.get("passages") or []
    embeddings = np.load(embeddings_path)
    segment_count = replace_transcript_segments(
        recording_id,
        passages,
        embeddings=embeddings,
        model_name=embedding_metadata.get("model"),
    )

    candidates = [
        recording_dir / "manifest.json",
        recording_dir / "transcripts" / "diarization_named.json",
        passages_path,
        embedding_metadata_path,
        recording_dir / "recording_details.json",
        recording_dir / "_whisperx" / "final_transcript.json",
        final_json_path,
        embeddings_path,
    ]

    with connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM meeting_artifacts WHERE meeting_id = %s",
                (recording_id,),
            )
            inserted_artifact_names = set()
            for path in candidates:
                if not path.is_file():
                    continue
                try:
                    relative_name = path.relative_to(recording_dir).as_posix()
                except ValueError:
                    relative_name = path.name
                if relative_name in inserted_artifact_names:
                    continue
                inserted_artifact_names.add(relative_name)
                if path.suffix.lower() == ".json":
                    parsed = json.loads(path.read_text(encoding="utf-8"))
                    cursor.execute(
                        """
                        INSERT INTO meeting_artifacts (
                            meeting_id, artifact_name, artifact_kind,
                            content_json, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (
                            recording_id,
                            relative_name,
                            "json",
                            Jsonb(_database_safe_metadata(parsed)),
                            Jsonb({
                                "source_path": relative_name,
                                "size_bytes": path.stat().st_size,
                            }),
                        ),
                    )

    final_metadata = dict(database_metadata)
    final_metadata["status"] = "processed"
    final_stages = dict(final_metadata.get("stages") or {})
    final_stages["database_cloud_sync"] = {
        "status": "completed",
        "segment_count": segment_count,
    }
    final_metadata["stages"] = final_stages
    upsert_meeting(
        recording_id,
        title,
        status="processed",
        source_path=None,
        r2_bucket=r2_video["bucket"],
        r2_object_key=r2_video["key"],
        r2_public_url=None,
        embedding_model=embedding_metadata.get("model"),
        metadata=final_metadata,
    )

    pipeline_log_path = Path(manifest.get("pipeline_log_path") or "")
    if pipeline_log_path.is_file():
        pipeline_log_text = pipeline_log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )[ -100000: ]
        log_event(
            "INFO",
            "pipeline",
            "recording_processed",
            status="success",
            meeting_id=recording_id,
            details={
                "title": title,
                "video_storage": video_storage,
                "segment_count": segment_count,
                "log_storage": "PostgreSQL application_logs",
                "log_text": pipeline_log_text,
            },
        )
    else:
        log_event(
            "INFO",
            "pipeline",
            "recording_processed",
            status="success",
            meeting_id=recording_id,
            details={
                "title": title,
                "video_storage": video_storage,
                "segment_count": segment_count,
            },
        )

    if cleanup_files:
        hybrid_output_dir = Path(manifest.get("hybrid_output_dir") or "")
        if (
            hybrid_output_dir.is_dir()
            and hybrid_output_dir != recording_dir
            and PROJECT_ROOT in hybrid_output_dir.parents
        ):
            shutil.rmtree(hybrid_output_dir, ignore_errors=True)

        shutil.rmtree(recording_dir, ignore_errors=False)
    return {
        "meeting_id": recording_id,
        "r2_bucket": r2_video["bucket"],
        "r2_object_key": r2_video["key"],
        "r2_artifacts": r2_artifacts,
        "segment_count": segment_count,
        "video_storage": video_storage,
        "video_path": None,
    }
