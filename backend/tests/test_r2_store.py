from pathlib import Path

import pytest
from botocore.exceptions import ClientError

import r2_store


class FakeR2Client:
    def __init__(self):
        self.uploads = []
        self.downloads = []
        self.objects = {}
        self.content_types = {}

    def upload_file(self, filename, bucket, key, ExtraArgs):
        payload = Path(filename).read_bytes()
        self.uploads.append((bucket, key, ExtraArgs))
        self.objects[(bucket, key)] = payload
        self.content_types[(bucket, key)] = ExtraArgs.get(
            "ContentType",
            "application/octet-stream",
        )

    def head_object(self, Bucket, Key):
        payload = self.objects.get((Bucket, Key))
        if payload is None:
            raise ClientError(
                {"Error": {"Code": "404"}},
                "HeadObject",
            )
        return {
            "ContentLength": len(payload),
            "ContentType": self.content_types.get(
                (Bucket, Key),
                "video/mp4",
            ),
            "ETag": '"etag"',
        }

    def download_file(self, bucket, key, filename):
        self.downloads.append((bucket, key))
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        return "https://r2.test/{}/{}?expires={}".format(
            Params["Bucket"],
            Params["Key"],
            ExpiresIn,
        )

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)


@pytest.fixture
def r2_client(monkeypatch):
    client = FakeR2Client()
    monkeypatch.setenv("R2_ACCOUNT_ID", "account")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("R2_BUCKET_NAME", "meeting-videos")
    monkeypatch.setenv("R2_VIDEO_PREFIX", "meetings")
    monkeypatch.setattr(r2_store, "get_r2_client", lambda: client)
    return client


def test_upload_stores_one_logical_video_object_in_r2(tmp_path, r2_client):
    video_path = tmp_path / "meeting.mp4"
    video_path.write_bytes(b"mp4-video-content")

    result = r2_store.upload_meeting_video(video_path, "zoho-recording-1")

    assert result == {
        "bucket": "meeting-videos",
        "key": "meetings/zoho-recording-1/original.mp4",
        "bytes": len(b"mp4-video-content"),
        "content_type": "video/mp4",
        "etag": '"etag"',
    }
    assert r2_client.uploads == [(
        "meeting-videos",
        "meetings/zoho-recording-1/original.mp4",
        {
            "ContentType": "video/mp4",
            "Metadata": {"meeting-id": "zoho-recording-1"},
        },
    )]


def test_materialize_downloads_r2_video_and_removes_temporary_copy(
    tmp_path,
    r2_client,
):
    key = "meetings/local_video/original.mp4"
    r2_client.objects[("meeting-videos", key)] = b"stored-video"

    with r2_store.materialize_meeting_video("meeting-videos", key) as path:
        assert path.is_file()
        assert path.read_bytes() == b"stored-video"
        temporary_path = path

    assert not temporary_path.exists()
    assert r2_client.downloads == [("meeting-videos", key)]


def test_meeting_artifacts_are_saved_under_the_meeting_r2_prefix(
    tmp_path,
    r2_client,
):
    transcript = tmp_path / "final_transcript.json"
    transcript.write_text('{"turns":[]}', encoding="utf-8")
    embedding = tmp_path / "embeddings.npy"
    embedding.write_bytes(b"npy-data")

    uploaded = r2_store.upload_meeting_artifacts(
        "zoho-1",
        {
            "transcripts/final_transcript.json": transcript,
            "embeddings/embeddings.npy": embedding,
        },
    )

    assert uploaded["transcripts/final_transcript.json"]["key"] == (
        "meetings/zoho-1/artifacts/transcripts/final_transcript.json"
    )
    assert uploaded["transcripts/final_transcript.json"]["content_type"] == (
        "application/json"
    )
    assert uploaded["embeddings/embeddings.npy"]["content_type"] == (
        "application/octet-stream"
    )


def test_meeting_artifact_upload_rejects_traversal(tmp_path, r2_client):
    transcript = tmp_path / "transcript.json"
    transcript.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="artifact name"):
        r2_store.upload_meeting_artifacts(
            "zoho-1",
            {"../outside.json": transcript},
        )


def test_missing_r2_video_is_reported_without_hiding_other_errors(r2_client):
    assert r2_store.get_meeting_video_metadata("missing-meeting") is None


def test_delete_meeting_video_removes_only_the_source_mp4(r2_client):
    source_key = "meetings/zoho-1/original.mp4"
    artifact_key = "meetings/zoho-1/artifacts/transcript.json"
    r2_client.objects[("meeting-videos", source_key)] = b"video"
    r2_client.objects[("meeting-videos", artifact_key)] = b"{}"

    r2_store.delete_meeting_video("zoho-1")

    assert ("meeting-videos", source_key) not in r2_client.objects
    assert r2_client.objects[("meeting-videos", artifact_key)] == b"{}"


def test_presigned_video_url_uses_database_object_pointer(r2_client):
    url = r2_store.get_video_url(
        "meeting-videos",
        "meetings/zoho-1/original.mp4",
        expires_seconds=900,
    )

    assert url.endswith("expires=900")


def test_presigned_video_url_rejects_excessive_expiry(r2_client):
    with pytest.raises(ValueError, match="expiry"):
        r2_store.get_video_url(
            "meeting-videos",
            "meetings/zoho-1/original.mp4",
            expires_seconds=604801,
        )


def test_meeting_video_key_rejects_path_traversal(monkeypatch):
    monkeypatch.setenv("R2_VIDEO_PREFIX", "meetings")
    with pytest.raises(ValueError, match="meeting ID"):
        r2_store.meeting_video_key("../other")
