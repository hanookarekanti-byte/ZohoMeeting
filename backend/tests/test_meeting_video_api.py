import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.responses import FileResponse, RedirectResponse

import app


class MeetingVideoApiTests(unittest.TestCase):
    def setUp(self):
        playback_enabled = patch.object(
            app,
            "MEETING_VIDEO_PLAYBACK_ENABLED",
            True,
        )
        playback_enabled.start()
        self.addCleanup(playback_enabled.stop)

    def test_video_playback_endpoints_are_disabled_by_default(self):
        with (
            patch.object(app, "MEETING_VIDEO_PLAYBACK_ENABLED", False),
            patch.object(app, "get_database_meeting_data") as get_meeting,
        ):
            with self.assertRaises(HTTPException) as url_response:
                app.get_meeting_video_url("meeting-1")
            with self.assertRaises(HTTPException) as stream_response:
                app.stream_meeting_video("meeting-1")

        self.assertEqual(url_response.exception.status_code, 410)
        self.assertEqual(stream_response.exception.status_code, 410)
        self.assertIn("currently disabled", url_response.exception.detail)
        get_meeting.assert_not_called()

    def test_redirects_database_video_to_r2_signed_url(self):
        meeting = {
            "r2_bucket": "meeting-videos",
            "r2_object_key": "meetings/zoho-1/original.mp4",
            "cloudinary_url": "https://res.cloudinary.com/demo/old.mp4",
        }
        signed_url = "https://r2.example/signed-video"
        with (
            patch.object(
                app,
                "get_database_meeting_data",
                return_value={"meeting": meeting},
            ),
            patch.object(app, "get_video_url", return_value=signed_url) as sign,
            patch.object(app, "log_event"),
        ):
            response = app.stream_meeting_video("zoho-1")

        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(response.headers["location"], signed_url)
        sign.assert_called_once_with(
            "meeting-videos",
            "meetings/zoho-1/original.mp4",
        )

    def test_redirects_database_video_to_cloudinary(self):
        meeting = {
            "cloudinary_public_id": "meetingiq/manual/video",
            "cloudinary_url": "https://res.cloudinary.com/demo/video/upload/video.mp4",
        }
        with (
            patch.object(
                app,
                "get_database_meeting_data",
                return_value={"meeting": meeting},
            ),
            patch.object(app, "log_event"),
        ):
            response = app.stream_meeting_video("local_meeting")

        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(response.headers["location"], meeting["cloudinary_url"])

    def test_redirects_to_first_segment_when_video_is_segmented(self):
        first_url = "https://res.cloudinary.com/demo/part-1.mp4"
        with patch.object(
            app,
            "get_database_meeting_data",
            return_value={
                "meeting": {
                    "cloudinary_url": None,
                    "video_segments": [{"cloudinary_url": first_url}],
                },
            },
        ):
            response = app.stream_meeting_video("local_meeting")

        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(response.headers["location"], first_url)

    def test_completed_meeting_with_deleted_source_returns_gone(self):
        with patch.object(
            app,
            "get_database_meeting_data",
            return_value={
                "meeting": {
                    "metadata": {"source_video_retained": False},
                    "video_segments": [],
                },
            },
        ):
            with self.assertRaises(HTTPException) as response:
                app.stream_meeting_video("completed-meeting")

        self.assertEqual(response.exception.status_code, 410)
        self.assertIn("deleted after processing", response.exception.detail)

    def test_streams_retained_zoho_video_from_local_video_store(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "retained.mp4"
            video_path.write_bytes(b"zoho video")
            with (
                patch.object(
                    app,
                    "get_database_meeting_data",
                    side_effect=FileNotFoundError,
                ),
                patch.object(app, "zoho_video_path", return_value=video_path),
            ):
                response = app.stream_meeting_video("zoho-meeting")

        self.assertIsInstance(response, FileResponse)
        self.assertEqual(Path(response.path), video_path)

    def test_streams_original_video_for_a_discovered_meeting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "original.mp4"
            video_path.write_bytes(b"video")
            meeting = {"id": "meeting-1", "path": temp_dir}

            with (
                patch.object(
                    app,
                    "get_database_meeting_data",
                    side_effect=FileNotFoundError,
                ),
                patch.object(app, "discover_recordings", return_value=[meeting]),
            ):
                response = app.stream_meeting_video("meeting-1")

            self.assertIsInstance(response, FileResponse)
            self.assertEqual(Path(response.path), video_path)
            self.assertEqual(response.media_type, "video/mp4")
            self.assertEqual(response.headers["accept-ranges"], "bytes")

    def test_returns_not_found_for_unknown_meeting_or_missing_video(self):
        with (
            patch.object(
                app,
                "get_database_meeting_data",
                side_effect=FileNotFoundError,
            ),
            patch.object(app, "discover_recordings", return_value=[]),
        ):
            with self.assertRaises(HTTPException) as unknown_meeting:
                app.stream_meeting_video("missing")
        self.assertEqual(unknown_meeting.exception.status_code, 404)

        with tempfile.TemporaryDirectory() as temp_dir:
            meeting = {"id": "meeting-1", "path": temp_dir}
            with (
                patch.object(
                    app,
                    "get_database_meeting_data",
                    side_effect=FileNotFoundError,
                ),
                patch.object(app, "discover_recordings", return_value=[meeting]),
            ):
                with self.assertRaises(HTTPException) as missing_video:
                    app.stream_meeting_video("meeting-1")
        self.assertEqual(missing_video.exception.status_code, 404)

    def test_video_response_honors_byte_ranges_for_timestamp_seeking(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "original.mp4"
            video_path.write_bytes(b"0123456789")
            meeting = {"id": "meeting-1", "path": temp_dir}

            with (
                patch.object(
                    app,
                    "get_database_meeting_data",
                    side_effect=FileNotFoundError,
                ),
                patch.object(app, "discover_recordings", return_value=[meeting]),
            ):
                response = app.stream_meeting_video("meeting-1")

            messages = []

            async def send(message):
                messages.append(message)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def request_range():
                await response(
                    {
                        "type": "http",
                        "method": "GET",
                        "headers": [(b"range", b"bytes=3-5")],
                        "asgi": {"spec_version": "2.4"},
                        "extensions": {},
                    },
                    receive,
                    send,
                )

            asyncio.run(request_range())

            response_start = next(
                message for message in messages
                if message["type"] == "http.response.start"
            )
            response_body = b"".join(
                message.get("body", b"")
                for message in messages
                if message["type"] == "http.response.body"
            )
            headers = dict(response_start["headers"])
            self.assertEqual(response_start["status"], 206)
            self.assertEqual(headers[b"content-range"], b"bytes 3-5/10")
            self.assertEqual(response_body, b"345")


if __name__ == "__main__":
    unittest.main()
