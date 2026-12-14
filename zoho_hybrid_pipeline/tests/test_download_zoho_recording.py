import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import download_zoho_recording


class _Response:
    def __init__(self, status_code, content=b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.closed = False

    def close(self):
        self.closed = True

    def iter_content(self, chunk_size):
        if self.content:
            yield self.content


class DownloadRetryTests(unittest.TestCase):
    def test_pre_downloaded_video_skips_second_transfer_and_writes_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            video_path = output_dir / "original.mp4"
            video_path.write_bytes(b"\x00\x00\x00\x18ftypisom")
            video_result = {
                "status": "success",
                "path": str(video_path),
                "size_bytes": video_path.stat().st_size,
                "transport": "urllib",
                "ranges": 1,
            }
            with (
                patch.object(
                    download_zoho_recording,
                    "BASE_URL",
                    "https://gateway.example",
                ),
                patch.object(
                    download_zoho_recording,
                    "_download_video_in_ranges",
                ) as download_video,
                patch.object(
                    download_zoho_recording,
                    "_download_transcript",
                    return_value={"status": "not_available"},
                ),
            ):
                result = download_zoho_recording.download_one_recording(
                    {"id": "recording-1"},
                    "token",
                    output_dir,
                    video_result=video_result,
                )

            download_video.assert_not_called()
            self.assertEqual(result["mp4"]["transport"], "urllib")
            self.assertTrue((output_dir / "metadata.json").is_file())

    def test_persistent_gateway_error_waits_and_resumes_same_range(self):
        mp4_bytes = b"\x00\x00\x00\x18ftypisom"
        responses = [
            _Response(502),
            _Response(502),
            _Response(502),
            _Response(502),
            _Response(
                206,
                mp4_bytes,
                {
                    "Content-Type": "video/mp4",
                    "Content-Range": "bytes 0-11/12",
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "recording.mp4"
            with (
                patch.object(download_zoho_recording, "CHUNK_SIZE", 64 * 1024),
                patch.object(download_zoho_recording, "MIN_CHUNK_SIZE", 64 * 1024),
                patch.object(
                    download_zoho_recording.requests,
                    "get",
                    side_effect=responses,
                ) as get,
                patch.object(download_zoho_recording.time, "sleep") as sleep,
            ):
                result = download_zoho_recording._download_video_in_ranges(
                    "https://gateway.example/video",
                    "token",
                    destination,
                )
                downloaded_bytes = destination.read_bytes()

        self.assertEqual(result["status"], "success")
        self.assertEqual(downloaded_bytes, mp4_bytes)
        self.assertEqual(get.call_count, 5)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2, 5],
        )
        self.assertTrue(all(response.closed for response in responses))

    def test_rate_limit_retry_honors_retry_after(self):
        mp4_bytes = b"\x00\x00\x00\x18ftypisom"
        responses = [
            _Response(429, headers={"Retry-After": "10"}),
            _Response(
                206,
                mp4_bytes,
                {
                    "Content-Type": "video/mp4",
                    "Content-Range": "bytes 0-11/12",
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "recording.mp4"
            with (
                patch.object(
                    download_zoho_recording.requests,
                    "get",
                    side_effect=responses,
                ) as get,
                patch.object(download_zoho_recording.time, "sleep") as sleep,
            ):
                result = download_zoho_recording._download_video_in_ranges(
                    "https://gateway.example/video",
                    "token",
                    destination,
                )
                downloaded_bytes = destination.read_bytes()

        self.assertEqual(result["status"], "success")
        self.assertEqual(downloaded_bytes, mp4_bytes)
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(10.0)

    def test_persistent_range_error_falls_back_to_full_stream(self):
        mp4_bytes = b"\x00\x00\x00\x18ftypisom"
        responses = [
            _Response(502),
            _Response(502),
            _Response(502),
            _Response(
                302,
                headers={"Location": "https://cdn.example/recording"},
            ),
            _Response(
                200,
                mp4_bytes,
                {
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(mp4_bytes)),
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "recording.mp4"
            with (
                patch.object(download_zoho_recording, "CHUNK_SIZE", 64 * 1024),
                patch.object(download_zoho_recording, "MIN_CHUNK_SIZE", 64 * 1024),
                patch.object(
                    download_zoho_recording,
                    "BASE_URL",
                    "https://gateway.example",
                ),
                patch.object(
                    download_zoho_recording.requests,
                    "get",
                    side_effect=responses,
                ) as get,
                patch.object(download_zoho_recording.time, "sleep"),
            ):
                result = download_zoho_recording._download_video_in_ranges(
                    "https://gateway.example/video",
                    "token",
                    destination,
                )
                downloaded_bytes = destination.read_bytes()

        self.assertEqual(result["status"], "success")
        self.assertEqual(downloaded_bytes, mp4_bytes)
        self.assertEqual(get.call_count, 5)
        full_stream_request = get.call_args_list[3]
        self.assertNotIn("Range", full_stream_request.kwargs["headers"])
        self.assertTrue(full_stream_request.kwargs["stream"])
        self.assertIn("Authorization", full_stream_request.kwargs["headers"])
        redirected_request = get.call_args_list[4]
        self.assertNotIn("Authorization", redirected_request.kwargs["headers"])

    def test_full_stream_416_retries_with_smaller_byte_range(self):
        mp4_bytes = b"\x00\x00\x00\x18ftypisom"
        responses = [
            _Response(502),
            _Response(502),
            _Response(502),
            _Response(416),
            _Response(502),
            _Response(502),
            _Response(502),
            _Response(
                206,
                mp4_bytes,
                {
                    "Content-Type": "video/mp4",
                    "Content-Range": "bytes 0-11/12",
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "recording.mp4"
            with (
                patch.object(download_zoho_recording, "CHUNK_SIZE", 128 * 1024),
                patch.object(download_zoho_recording, "MIN_CHUNK_SIZE", 64 * 1024),
                patch.object(
                    download_zoho_recording,
                    "BASE_URL",
                    "https://gateway.example",
                ),
                patch.object(
                    download_zoho_recording.requests,
                    "get",
                    side_effect=responses,
                ) as get,
                patch.object(download_zoho_recording.time, "sleep") as sleep,
            ):
                result = download_zoho_recording._download_video_in_ranges(
                    "https://gateway.example/video",
                    "token",
                    destination,
                )
                downloaded_bytes = destination.read_bytes()

        self.assertEqual(result["status"], "success")
        self.assertEqual(downloaded_bytes, mp4_bytes)
        self.assertEqual(get.call_count, 8)
        self.assertEqual(
            get.call_args_list[0].kwargs["headers"]["Range"],
            "bytes=0-131071",
        )
        self.assertNotIn("Range", get.call_args_list[3].kwargs["headers"])
        self.assertEqual(
            get.call_args_list[4].kwargs["headers"]["Range"],
            "bytes=0-65535",
        )
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            [1, 2, 1, 2, 5],
        )
        self.assertTrue(all(response.closed for response in responses))


if __name__ == "__main__":
    unittest.main()
