import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from pathlib import PurePosixPath

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_r2_client():
    account_id = os.getenv("R2_ACCOUNT_ID", "").strip()
    endpoint = os.getenv("R2_ENDPOINT", "").strip()
    access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    region = os.getenv("R2_REGION", "auto").strip()
    if not account_id or not access_key or not secret_key:
        raise RuntimeError(
            "R2 credentials are missing. Set R2_ACCOUNT_ID, "
            "R2_ACCESS_KEY_ID, and R2_SECRET_ACCESS_KEY in .env."
        )
    if not endpoint:
        endpoint = "https://{}.r2.cloudflarestorage.com".format(account_id)
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )


def get_r2_bucket() -> str:
    bucket = os.getenv("R2_BUCKET_NAME", "").strip()
    if not bucket:
        raise RuntimeError("R2_BUCKET_NAME is not configured in .env.")
    return bucket


def meeting_video_key(meeting_id: str) -> str:
    if (
        not meeting_id
        or meeting_id in {".", ".."}
        or "/" in meeting_id
        or "\\" in meeting_id
    ):
        raise ValueError("Invalid meeting ID for R2 video storage.")
    prefix = os.getenv(
        "R2_VIDEO_PREFIX",
        os.getenv("R2_TEMP_PREFIX", "meetings"),
    ).strip().strip("/")
    if not prefix or any(part in {".", ".."} for part in prefix.split("/")):
        raise ValueError("R2_TEMP_PREFIX must be a non-empty object prefix.")
    return "{}/{}/original.mp4".format(prefix, meeting_id)


def _is_missing_object(error: ClientError) -> bool:
    code = str(error.response.get("Error", {}).get("Code", ""))
    return code in {"404", "NoSuchKey", "NotFound"}


def get_video_metadata(bucket: str, key: str) -> dict | None:
    try:
        response = get_r2_client().head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if _is_missing_object(exc):
            return None
        raise RuntimeError("Could not inspect R2 video object.") from exc
    return {
        "bucket": bucket,
        "key": key,
        "bytes": int(response.get("ContentLength", 0)),
        "content_type": response.get("ContentType") or "video/mp4",
        "etag": response.get("ETag"),
    }


def get_meeting_video_metadata(meeting_id: str) -> dict | None:
    return get_video_metadata(get_r2_bucket(), meeting_video_key(meeting_id))


def upload_meeting_video(video_path: Path, meeting_id: str) -> dict:
    video_path = Path(video_path)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise ValueError("R2 source video is missing or empty.")
    bucket = get_r2_bucket()
    key = meeting_video_key(meeting_id)
    client = get_r2_client()
    try:
        client.upload_file(
            str(video_path),
            bucket,
            key,
            ExtraArgs={
                "ContentType": "video/mp4",
                "Metadata": {"meeting-id": meeting_id},
            },
        )
        metadata = get_video_metadata(bucket, key)
    except ClientError as exc:
        raise RuntimeError("R2 video upload failed.") from exc
    if metadata is None or metadata["bytes"] != video_path.stat().st_size:
        raise RuntimeError("R2 video upload verification failed.")
    return metadata


def _artifact_content_type(path: Path) -> str:
    return {
        ".json": "application/json",
        ".txt": "text/plain; charset=utf-8",
        ".npy": "application/octet-stream",
    }.get(path.suffix.lower(), "application/octet-stream")


def upload_meeting_artifacts(
    meeting_id: str,
    artifacts: dict[str, Path],
) -> dict[str, dict]:
    video_key = meeting_video_key(meeting_id)
    artifact_prefix = video_key.rsplit("/", 1)[0] + "/artifacts/"
    bucket = get_r2_bucket()
    client = get_r2_client()
    uploaded = {}
    for artifact_name, artifact_path in artifacts.items():
        relative_path = PurePosixPath(str(artifact_name).replace("\\", "/"))
        if (
            relative_path.is_absolute()
            or not relative_path.parts
            or any(part in {"", ".", ".."} for part in relative_path.parts)
        ):
            raise ValueError("Invalid R2 meeting artifact name.")
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(
                "Meeting artifact was not found: {}".format(path)
            )
        key = artifact_prefix + relative_path.as_posix()
        try:
            client.upload_file(
                str(path),
                bucket,
                key,
                ExtraArgs={
                    "ContentType": _artifact_content_type(path),
                    "Metadata": {"meeting-id": meeting_id},
                },
            )
            metadata = client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            raise RuntimeError(
                "R2 meeting artifact upload failed for {}.".format(artifact_name)
            ) from exc
        if int(metadata.get("ContentLength", 0)) != path.stat().st_size:
            raise RuntimeError(
                "R2 meeting artifact upload verification failed for {}.".format(
                    artifact_name
                )
            )
        uploaded[relative_path.as_posix()] = {
            "bucket": bucket,
            "key": key,
            "bytes": int(metadata["ContentLength"]),
            "content_type": metadata.get("ContentType")
            or _artifact_content_type(path),
        }
    return uploaded


def download_video(bucket: str, key: str, destination: Path) -> dict:
    destination = Path(destination)
    metadata = get_video_metadata(bucket, key)
    if metadata is None:
        raise FileNotFoundError(
            "R2 source video was not found for object key {}.".format(key)
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        get_r2_client().download_file(bucket, key, str(destination))
    except ClientError as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError("R2 video download failed.") from exc
    if (
        not destination.is_file()
        or destination.stat().st_size != metadata["bytes"]
        or metadata["bytes"] <= 0
    ):
        destination.unlink(missing_ok=True)
        raise RuntimeError("Downloaded R2 video failed size verification.")
    return metadata


@contextmanager
def materialize_meeting_video(bucket: str, key: str):
    with tempfile.TemporaryDirectory(prefix="meetingiq-r2-processing-") as directory:
        video_path = Path(directory) / "original.mp4"
        download_video(bucket, key, video_path)
        yield video_path


def get_video_url(
    bucket: str,
    key: str,
    expires_seconds: int = 3600,
) -> str:
    if not 1 <= expires_seconds <= 604800:
        raise ValueError("R2 video URL expiry must be between 1 and 604800 seconds.")
    return get_r2_client().generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expires_seconds,
    )


def get_meeting_video_url(meeting_id: str, expires_seconds: int = 3600) -> str:
    return get_video_url(
        get_r2_bucket(),
        meeting_video_key(meeting_id),
        expires_seconds=expires_seconds,
    )


def delete_video(bucket: str, key: str) -> None:
    try:
        get_r2_client().delete_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        raise RuntimeError("Could not delete R2 video object.") from exc


def delete_meeting_video(meeting_id: str) -> None:
    delete_video(get_r2_bucket(), meeting_video_key(meeting_id))
