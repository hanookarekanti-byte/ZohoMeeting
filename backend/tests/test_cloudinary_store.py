import io
import os
import subprocess
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import cloudinary_store
from project_config import get_ffmpeg_bin


class CloudinaryResponse(io.BytesIO):
    def __init__(self, url, payload):
        super().__init__(payload)
        self.url = url

    def geturl(self):
        return self.url


def test_large_upload_is_split_and_timestamped_before_upload(tmp_path, monkeypatch):
    source = tmp_path / "large.mp4"
    source.write_bytes(b"large")
    first_part = tmp_path / "part-0000.mp4"
    second_part = tmp_path / "part-0001.mp4"
    first_part.write_bytes(b"first")
    second_part.write_bytes(b"second")
    upload_calls = []

    monkeypatch.setattr(cloudinary_store, "CLOUDINARY_SEGMENT_LIMIT_BYTES", 1)
    monkeypatch.setattr(cloudinary_store, "_probe_duration", lambda _path: 20.0)
    monkeypatch.setattr(
        cloudinary_store,
        "_split_video",
        lambda *_args: ([first_part, second_part], [9.5, 10.5], 20.0),
    )

    def upload(path, public_id):
        upload_calls.append((Path(path), public_id))
        return {
            "public_id": public_id,
            "secure_url": "https://res.cloudinary.com/demo/{}.mp4".format(
                public_id
            ),
        }

    monkeypatch.setattr(cloudinary_store, "upload_manual_video", upload)

    result = cloudinary_store.upload_manual_video_segments(source, "digest")

    assert [segment["segment_index"] for segment in result["segments"]] == [0, 1]
    assert result["segments"][0]["segment_start_seconds"] == 0
    assert result["segments"][0]["segment_end_seconds"] == 9.5
    assert result["segments"][1]["segment_start_seconds"] == 9.5
    assert result["segments"][1]["segment_end_seconds"] == 20
    assert len(upload_calls) == 2
    assert result["secure_url"] is None


def test_cloudinary_segments_are_downloaded_and_reassembled_temporarily(
    tmp_path,
    monkeypatch,
):
    ffmpeg_bin = tmp_path / "ffmpeg-bin"
    ffmpeg_bin.mkdir()
    (ffmpeg_bin / "ffmpeg.exe").write_bytes(b"")
    monkeypatch.setattr(cloudinary_store, "get_ffmpeg_bin", lambda: ffmpeg_bin)

    urls = {
        "https://res.cloudinary.com/demo/first.mp4": b"\x00\x00\x00\x10ftypfirst",
        "https://res.cloudinary.com/demo/second.mp4": b"\x00\x00\x00\x10ftypsecond",
    }
    monkeypatch.setattr(
        cloudinary_store,
        "urlopen",
        lambda url, timeout: CloudinaryResponse(url, urls[url]),
    )
    run_calls = []

    def fake_ffmpeg(command, **kwargs):
        run_calls.append((command, kwargs))
        Path(command[-1]).write_bytes(b"\x00\x00\x00\x10ftypjoined")
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(cloudinary_store.subprocess, "run", fake_ffmpeg)
    segments = [
        {
            "segment_index": 1,
            "cloudinary_url": "https://res.cloudinary.com/demo/second.mp4",
        },
        {
            "segment_index": 0,
            "cloudinary_url": "https://res.cloudinary.com/demo/first.mp4",
        },
    ]

    with cloudinary_store.materialize_manual_video_segments(segments) as video_path:
        assert video_path.name == "reassembled.mp4"
        assert video_path.read_bytes().endswith(b"joined")
        command, kwargs = run_calls[0]
        concat_path = Path(command[command.index("-i") + 1])
        assert concat_path.read_text(encoding="utf-8") == (
            "file 'part-0001.mp4'\nfile 'part-0002.mp4'\n"
        )
        assert kwargs["cwd"] == video_path.parent

    assert not video_path.exists()


def test_ffmpeg_splits_mp4_into_independently_playable_under_limit_segments(
    tmp_path,
    monkeypatch,
):
    ffmpeg_bin = get_ffmpeg_bin()
    if ffmpeg_bin is None:
        pytest.skip("FFmpeg is not installed.")
    ffmpeg_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ffmpeg_path = ffmpeg_bin / ffmpeg_name
    if not ffmpeg_path.is_file():
        pytest.skip("FFmpeg executable is not available.")

    source = tmp_path / "source.mp4"
    result = subprocess.run(
        [
            str(ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "25",
            "-keyint_min",
            "25",
            "-sc_threshold",
            "0",
            "-b:v",
            "1000k",
            "-maxrate",
            "1000k",
            "-bufsize",
            "2000k",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    parts, durations, source_duration = cloudinary_store._split_video(
        source,
        tmp_path / "segments",
        max_segment_bytes=300_000,
    )

    assert len(parts) > 1
    assert all(part.stat().st_size <= 300_000 for part in parts)
    assert sum(durations) == pytest.approx(source_duration, abs=0.25)
    assert source_duration == pytest.approx(10, abs=0.25)

    parts_by_url = {
        "https://res.cloudinary.com/demo/part-{}.mp4".format(index): part
        for index, part in enumerate(parts)
    }
    monkeypatch.setattr(
        cloudinary_store,
        "urlopen",
        lambda url, timeout: CloudinaryResponse(
            url,
            parts_by_url[url].read_bytes(),
        ),
    )
    cloudinary_segments = [
        {
            "segment_index": index,
            "cloudinary_url": url,
        }
        for index, url in enumerate(parts_by_url)
    ]
    with cloudinary_store.materialize_manual_video_segments(
        cloudinary_segments,
    ) as reassembled_video:
        assert cloudinary_store._probe_duration(reassembled_video) == pytest.approx(
            source_duration,
            abs=0.25,
        )
