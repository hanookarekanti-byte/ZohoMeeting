import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import run_webcamoff_optimized as optimized
from stages.speaker_resolution import reconcile_names


class OptimizedRunnerTests(unittest.TestCase):
    def test_defaults_use_separate_output_and_five_second_ocr_refresh(self):
        args = optimized.parse_args([])

        self.assertEqual(args.start, 0.0)
        self.assertIsNone(args.end)
        self.assertEqual(args.output_dir, optimized.DEFAULT_OUTPUT)
        self.assertEqual(
            args.ocr_model_size,
            optimized.DEFAULT_OCR_MODEL_SIZE,
        )
        self.assertEqual(
            args.ocr_refresh_seconds,
            optimized.DEFAULT_OCR_REFRESH_SECONDS,
        )
        self.assertNotEqual(args.output_dir, optimized.baseline.DEFAULT_OUTPUT)

    def test_small_model_selects_paddleocr_v6_models(self):
        class FakePaddleOCR:
            def __init__(
                self,
                text_detection_model_name=None,
                text_recognition_model_name=None,
                use_textline_orientation=False,
                use_doc_orientation_classify=True,
                use_doc_unwarping=True,
            ):
                self.options = {
                    "text_detection_model_name": text_detection_model_name,
                    "text_recognition_model_name": text_recognition_model_name,
                    "use_textline_orientation": use_textline_orientation,
                    "use_doc_orientation_classify": use_doc_orientation_classify,
                    "use_doc_unwarping": use_doc_unwarping,
                }

        ocr = optimized._create_ocr(
            FakePaddleOCR, Path("models"), "small"
        )

        self.assertEqual(
            ocr.options,
            {
                "text_detection_model_name": "PP-OCRv6_small_det",
                "text_recognition_model_name": "PP-OCRv6_small_rec",
                "use_textline_orientation": True,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
            },
        )

    def test_small_model_rejects_unsupported_paddleocr_api(self):
        class LegacyPaddleOCR:
            def __init__(self, lang="en"):
                pass

        with self.assertRaisesRegex(RuntimeError, "requires PaddleOCR 3.x"):
            optimized._create_ocr(LegacyPaddleOCR, Path("models"), "small")

    def test_cuda_device_is_selected_when_available(self):
        selected_devices = []
        paddle = SimpleNamespace(
            device=SimpleNamespace(
                is_compiled_with_cuda=lambda: True,
                cuda=SimpleNamespace(device_count=lambda: 1),
                set_device=selected_devices.append,
            )
        )

        with patch("builtins.print") as print_mock:
            device = optimized._configure_ocr_device(paddle)

        self.assertEqual(selected_devices, ["gpu:0"])
        self.assertEqual(device, "cuda")
        print_mock.assert_called_once_with(
            "PaddlePaddle CUDA detected; OCR will use GPU 0.",
            flush=True,
        )

    def test_cuda_build_without_gpu_falls_back_to_cpu(self):
        selected_devices = []
        paddle = SimpleNamespace(
            device=SimpleNamespace(
                is_compiled_with_cuda=lambda: True,
                cuda=SimpleNamespace(device_count=lambda: 0),
                set_device=selected_devices.append,
            )
        )

        with patch("builtins.print") as print_mock:
            device = optimized._configure_ocr_device(paddle)

        self.assertEqual(selected_devices, ["cpu"])
        self.assertEqual(device, "cpu")
        print_mock.assert_called_once_with(
            "WARNING: No usable PaddlePaddle CUDA device; OCR will use CPU.",
            flush=True,
        )

    def test_cuda_ocr_initialization_failure_retries_on_cpu_in_auto_mode(self):
        selected_devices = []
        paddle = SimpleNamespace(
            device=SimpleNamespace(set_device=selected_devices.append)
        )
        cpu_ocr = object()

        with (
            patch.object(
                optimized,
                "_create_ocr",
                side_effect=[
                    RuntimeError("CUDA out of memory"),
                    cpu_ocr,
                ],
            ) as create_ocr,
            patch("builtins.print"),
        ):
            ocr, device = optimized._create_ocr_with_cpu_fallback(
                object,
                "medium",
                paddle,
                "cuda",
                "auto",
            )

        self.assertIs(ocr, cpu_ocr)
        self.assertEqual(device, "cpu")
        self.assertEqual(selected_devices, ["cpu"])
        self.assertEqual(create_ocr.call_count, 2)

    def test_cuda_ocr_inference_failure_retries_frame_on_cpu_in_auto_mode(self):
        selected_devices = []
        paddle = SimpleNamespace(
            device=SimpleNamespace(set_device=selected_devices.append)
        )
        cpu_ocr = object()
        expected_observation = {"participants": []}

        with (
            patch.object(
                optimized.baseline,
                "_observe_frame",
                side_effect=[
                    RuntimeError("CUDA out of memory"),
                    expected_observation,
                ],
            ),
            patch.object(optimized, "_create_ocr", return_value=cpu_ocr),
            patch("builtins.print"),
        ):
            observation, ocr, device = optimized._observe_frame_with_cpu_fallback(
                None,
                None,
                1.0,
                object(),
                paddle,
                object,
                "medium",
                "cuda",
                "auto",
            )

        self.assertIs(observation, expected_observation)
        self.assertIs(ocr, cpu_ocr)
        self.assertEqual(device, "cpu")
        self.assertEqual(selected_devices, ["cpu"])

    def test_explicit_cuda_does_not_retry_ocr_inference_on_cpu(self):
        with (
            patch.object(
                optimized.baseline,
                "_observe_frame",
                side_effect=RuntimeError("CUDA out of memory"),
            ),
            patch.object(optimized, "_create_ocr") as create_ocr,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                optimized._observe_frame_with_cpu_fallback(
                    None,
                    None,
                    1.0,
                    object(),
                    SimpleNamespace(device=SimpleNamespace(set_device=lambda _x: None)),
                    object,
                    "medium",
                    "cuda",
                    "cuda",
                )

        create_ocr.assert_not_called()

    def test_explicit_cuda_mode_fails_when_no_device_is_available(self):
        paddle = SimpleNamespace(
            device=SimpleNamespace(
                is_compiled_with_cuda=lambda: True,
                cuda=SimpleNamespace(device_count=lambda: 0),
                set_device=lambda _device: None,
            )
        )

        with (
            patch.dict("os.environ", {"ZOHOMEETINGIQ_DEVICE": "cuda"}),
            self.assertRaisesRegex(RuntimeError, "no usable CUDA GPU"),
        ):
            optimized._configure_ocr_device(paddle)

    def test_label_change_triggers_ocr_refresh_but_stable_label_does_not(self):
        try:
            import cv2
        except ImportError as error:
            self.skipTest("OpenCV is unavailable: {}".format(error))

        participant = {
            "name": "Alex",
            "label_bounds": [30, 30, 95, 52],
        }
        anchor_frame = cv2.UMat(90, 180, cv2.CV_8UC3).get()
        anchor_frame[:] = 0
        cv2.putText(
            anchor_frame, "Alex", (30, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
        )
        anchor = {
            "participants": [participant],
        }
        signatures = optimized._label_signatures(
            cv2, anchor_frame, anchor["participants"]
        )

        self.assertFalse(
            optimized._cached_labels_changed(
                cv2, anchor_frame.copy(), anchor, signatures
            )
        )

        changed_frame = anchor_frame.copy()
        changed_frame[30:52, 30:95] = 0
        cv2.putText(
            changed_frame, "Jo", (30, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
        )
        self.assertTrue(
            optimized._cached_labels_changed(
                cv2, changed_frame, anchor, signatures
            )
        )

    def test_label_refresh_requires_consensus_for_multiple_participants(self):
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            self.skipTest("OpenCV/NumPy is unavailable: {}".format(error))

        keys = [
            ("Alex", (index, 0, index + 1, 1))
            for index in range(4)
        ]
        reference = {
            key: np.zeros((8, 8), dtype=np.uint8)
            for key in keys
        }
        one_changed = {
            key: np.full((8, 8), 255, dtype=np.uint8) if index == 0
            else reference[key].copy()
            for index, key in enumerate(keys)
        }
        three_changed = {
            key: np.full((8, 8), 255, dtype=np.uint8) if index < 3
            else reference[key].copy()
            for index, key in enumerate(keys)
        }
        anchor = {"participants": []}

        with patch.object(
            optimized,
            "_label_signatures",
            return_value=one_changed,
        ):
            self.assertFalse(
                optimized._cached_labels_changed(
                    cv2, object(), anchor, reference
                )
            )

        with patch.object(
            optimized,
            "_label_signatures",
            return_value=three_changed,
        ):
            self.assertTrue(
                optimized._cached_labels_changed(
                    cv2, object(), anchor, reference
                )
            )

    def test_empty_label_signatures_wait_for_periodic_refresh(self):
        with patch.object(
            optimized,
            "_label_signatures",
            return_value={},
        ):
            self.assertFalse(
                optimized._cached_labels_changed(
                    None, object(), {"participants": []}, {}
                )
            )

    def test_reused_observation_rechecks_mic_on_current_frame(self):
        anchor = {
            "timestamp": 10.0,
            "participants": [{
                "name": "Alex",
                "label_bounds": [1, 2, 20, 10],
                "mic_state": "unknown",
                "mic_confidence": 0.0,
            }],
            "ocr_lines": [{"text": "Alex", "confidence": 0.99}],
        }
        image = SimpleNamespace(shape=(40, 60, 3))
        with patch.object(
            optimized.baseline,
            "_classify_mic_icon",
            return_value=("unmuted", 0.9, "test"),
        ), patch.object(
            optimized.baseline,
            "_mic_icon_bounds",
            return_value=(10, 5, 15, 15),
        ), patch.object(
            optimized.baseline,
            "_detect_layout_prominence",
            return_value={"candidate_name": None},
        ):
            result = optimized._refresh_mic_observation(
                None, image, 11.0, anchor
            )

        self.assertEqual(result["participants"][0]["mic_state"], "unmuted")
        self.assertEqual(result["participants"][0]["mic_confidence"], 0.9)
        self.assertEqual(result["ocr_source_timestamp"], 10.0)
        self.assertEqual(result["ocr_age_seconds"], 1.0)
        self.assertTrue(result["ocr_reused"])
        self.assertEqual(anchor["participants"][0]["mic_state"], "unknown")

    def test_caption_like_ocr_cannot_rename_a_valid_participant(self):
        observation = {
            "timestamp": 1.0,
            "participants": [
                {"name": "Benjamin Piscoya", "ocr_confidence": 0.99},
                {"name": "@Benjamin Piscoya says", "ocr_confidence": 0.99},
            ],
        }

        optimized._reject_caption_labels(observation)
        reconcile_names([observation])

        self.assertEqual(
            [participant["name"] for participant in observation["participants"]],
            ["Benjamin Piscoya"],
        )
        self.assertEqual(
            observation["rejected_participant_labels"],
            [{
                "name": "@Benjamin Piscoya says",
                "reason": "caption_or_mention_prefix",
            }],
        )

    def test_resume_reads_only_uncached_frames(self):
        timestamps = [0.1, 0.2, 0.3, 0.4, 0.5]
        cached = {
            round(timestamp, 3): {
                "timestamp": timestamp,
                "participants": [],
                "ocr_lines": [],
                "ocr_source_timestamp": 0.1,
                "ocr_reused": timestamp != 0.1,
            }
            for timestamp in timestamps[:3]
        }
        cached[0.1]["participants"] = [
            {"name": "Alex"},
            {"name": "@Alex says"},
        ]
        video_capture = SimpleNamespace(
            isOpened=lambda: True,
            release=lambda: None,
        )
        fake_cv2 = SimpleNamespace(
            VideoCapture=lambda _: video_capture,
        )
        read_times = []

        def read_frame(_cv2, _capture, timestamp):
            read_times.append(timestamp)
            return object()

        def observe_frame(_cv2, _image, timestamp, _ocr):
            return {
                "timestamp": timestamp,
                "participants": [],
                "ocr_lines": [],
                "layout_cue": {},
            }

        def reused_observation(_cv2, _image, timestamp, anchor):
            return {
                "timestamp": timestamp,
                "participants": [],
                "ocr_lines": [],
                "layout_cue": {},
                "ocr_source_timestamp": anchor["timestamp"],
                "ocr_age_seconds": timestamp - anchor["timestamp"],
                "ocr_reused": True,
                "ocr_refresh_reason": None,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.write_bytes(b"test")
            checkpoint_path = Path(temp_dir) / "checkpoint.json"
            with patch.dict(
                sys.modules,
                {
                    "cv2": fake_cv2,
                    "paddleocr": SimpleNamespace(PaddleOCR=object),
                    "paddle": SimpleNamespace(
                        device=SimpleNamespace(
                            is_compiled_with_cuda=lambda: False,
                            set_device=lambda _: None,
                        ),
                    ),
                },
            ), patch.object(
                optimized,
                "_load_checkpoint",
                return_value=(cached, {0.1: cached[0.1]}),
            ), patch.object(
                optimized,
                "_read_frame",
                side_effect=read_frame,
            ), patch.object(
                optimized,
                "_label_signatures",
                return_value={},
            ), patch.object(
                optimized.baseline,
                "_create_ocr",
                return_value=object(),
            ), patch.object(
                optimized.baseline,
                "_observe_frame",
                side_effect=observe_frame,
            ), patch.object(
                optimized,
                "_refresh_mic_observation",
                side_effect=reused_observation,
            ):
                result = optimized._collect_observations(
                    video_path,
                    timestamps,
                    checkpoint_path,
                    refresh_seconds=5.0,
                )
            self.assertTrue(checkpoint_path.is_file())

        self.assertEqual(read_times, [0.4, 0.5])
        self.assertEqual(len(result), len(timestamps))
        self.assertEqual(
            [participant["name"] for participant in result[0]["participants"]],
            ["Alex"],
        )

    def test_compact_checkpoint_restores_reused_ocr_lines(self):
        lines = [{"text": "Alex", "confidence": 0.99, "bounds": [1, 2, 3, 4]}]
        observations = {
            1.0: {
                "timestamp": 1.0,
                "participants": [],
                "ocr_lines": lines,
                "ocr_reused": False,
                "ocr_source_timestamp": 1.0,
            },
            1.5: {
                "timestamp": 1.5,
                "participants": [],
                "ocr_lines": lines,
                "ocr_reused": True,
                "ocr_source_timestamp": 1.0,
            },
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.write_bytes(b"test")
            checkpoint_path = Path(temp_dir) / "checkpoint.json"
            payload = optimized._checkpoint_payload(
                video_path, 5.0, observations, []
            )
            self.assertNotIn("ocr_lines", payload["observations"][1])
            self.assertNotIn("ocr_anchors", payload)
            optimized._write_checkpoint(checkpoint_path, payload)

            restored, _ = optimized._load_checkpoint(
                checkpoint_path, video_path, 5.0
            )
            incompatible, _ = optimized._load_checkpoint(
                checkpoint_path, video_path, 5.0, "small"
            )

        self.assertEqual(restored[1.5]["ocr_lines"], lines)
        self.assertEqual(incompatible, {})

    def test_previous_analysis_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.write_bytes(b"test")
            checkpoint_path = Path(temp_dir) / "checkpoint.json"
            payload = optimized._checkpoint_payload(
                video_path, 5.0, {}, []
            )
            payload["analysis_version"] = optimized.ANALYSIS_VERSION - 1
            optimized._write_checkpoint(checkpoint_path, payload)

            restored, _ = optimized._load_checkpoint(
                checkpoint_path, video_path, 5.0
            )

        self.assertEqual(restored, {})


if __name__ == "__main__":
    unittest.main()
