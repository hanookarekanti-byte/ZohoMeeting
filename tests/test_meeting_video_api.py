import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.responses import FileResponse

import app


class MeetingVideoApiTests(unittest.TestCase):
    def test_streams_original_video_for_a_discovered_meeting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "original.mp4"
            video_path.write_bytes(b"video")
            meeting = {"id": "meeting-1", "path": temp_dir}

            with patch.object(app, "discover_recordings", return_value=[meeting]):
                response = app.stream_meeting_video("meeting-1")

            self.assertIsInstance(response, FileResponse)
            self.assertEqual(Path(response.path), video_path)
            self.assertEqual(response.media_type, "video/mp4")
            self.assertEqual(response.headers["accept-ranges"], "bytes")

    def test_returns_not_found_for_unknown_meeting_or_missing_video(self):
        with patch.object(app, "discover_recordings", return_value=[]):
            with self.assertRaises(HTTPException) as unknown_meeting:
                app.stream_meeting_video("missing")
        self.assertEqual(unknown_meeting.exception.status_code, 404)

        with tempfile.TemporaryDirectory() as temp_dir:
            meeting = {"id": "meeting-1", "path": temp_dir}
            with patch.object(app, "discover_recordings", return_value=[meeting]):
                with self.assertRaises(HTTPException) as missing_video:
                    app.stream_meeting_video("meeting-1")
        self.assertEqual(missing_video.exception.status_code, 404)

    def test_video_response_honors_byte_ranges_for_timestamp_seeking(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "original.mp4"
            video_path.write_bytes(b"0123456789")
            meeting = {"id": "meeting-1", "path": temp_dir}

            with patch.object(app, "discover_recordings", return_value=[meeting]):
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
