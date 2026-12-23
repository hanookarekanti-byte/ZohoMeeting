import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

from zoho_hybrid_pipeline import urllib_downloader


class _Response:
    status = 206

    def __init__(self, content, content_range=None):
        self.content = content
        self.headers = {
            "Content-Type": "video/mp4",
            "Content-Range": content_range
            or "bytes 0-{}/{}".format(len(content) - 1, len(content)),
        }

    def read(self, size=-1):
        return self.content[:size]

    def close(self):
        pass


class UrllibDownloaderTests(unittest.TestCase):
    def test_downloads_and_validates_a_complete_mp4_range(self):
        content = b"\x00\x00\x00\x18ftypisom"
        response = _Response(content)
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "original.mp4"
            with (
                patch.object(
                    urllib_downloader,
                    "_open_response",
                    return_value=response,
                ) as open_response,
                patch.object(urllib_downloader, "CHUNK_SIZE", len(content)),
            ):
                result = urllib_downloader.download_recording(
                    {"id": "recording-1"},
                    "token",
                    destination,
                )

            self.assertEqual(destination.read_bytes(), content)
            self.assertEqual(result["bytes"], len(content))
            self.assertEqual(result["transport"], "urllib")
            self.assertEqual(
                open_response.call_args.args[1]["Range"],
                "bytes=0-{}".format(len(content) - 1),
            )

    def test_rejects_non_mp4_content_without_replacing_destination(self):
        response = _Response(b"badbytes")
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "original.mp4"
            with (
                patch.object(
                    urllib_downloader,
                    "_open_response",
                    return_value=response,
                ),
                patch.object(urllib_downloader, "CHUNK_SIZE", 8),
                self.assertRaisesRegex(RuntimeError, "MP4 signature"),
            ):
                urllib_downloader.download_recording(
                    {"id": "recording-2"},
                    "token",
                    destination,
                )

            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_name("original.mp4.part").exists())

    def test_resumes_a_valid_partial_download(self):
        prefix = b"\x00\x00\x00\x18ftypisom"
        remainder = b"rest"
        response = _Response(remainder, "bytes 12-15/16")
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "original.mp4"
            destination.with_name("original.mp4.part").write_bytes(prefix)
            with (
                patch.object(
                    urllib_downloader,
                    "_open_response",
                    return_value=response,
                ) as open_response,
                patch.object(urllib_downloader, "CHUNK_SIZE", 4),
            ):
                result = urllib_downloader.download_recording(
                    {"id": "recording-3"},
                    "token",
                    destination,
                )

            self.assertEqual(destination.read_bytes(), prefix + remainder)
            self.assertEqual(
                open_response.call_args.args[1]["Range"],
                "bytes=12-15",
            )
            self.assertEqual(result["bytes"], 16)

    def test_persistent_http_error_stops_after_three_attempts(self):
        error = HTTPError(
            "https://gateway.example/video",
            502,
            "Bad Gateway",
            None,
            None,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "original.mp4"
            with (
                patch.object(
                    urllib_downloader,
                    "_open_response",
                    side_effect=error,
                ) as open_response,
                patch.object(urllib_downloader, "CHUNK_SIZE", 8),
                patch.object(urllib_downloader, "MIN_CHUNK_SIZE", 2),
                patch.object(urllib_downloader.time, "sleep"),
                self.assertRaisesRegex(
                    urllib_downloader.RetryableDownloadError,
                    "HTTP 502",
                ),
            ):
                urllib_downloader.download_recording(
                    {"id": "recording-4"},
                    "token",
                    destination,
                )

            self.assertEqual(open_response.call_count, 3)
            self.assertFalse(destination.with_name("original.mp4.part").exists())


if __name__ == "__main__":
    unittest.main()
