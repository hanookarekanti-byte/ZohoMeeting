import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from speaker_identification.active_speaker_detector import assess_speaker_turn
from speaker_identification.confirmations import load_identity_confirmations
from speaker_identification.device_manager import (
    DeviceReport,
    component_device_report,
    inspect_torch_device,
    run_with_torch_fallback,
)
from speaker_identification.face_landmark_detector import (
    extract_face_landmarks,
    mouth_region,
)
from speaker_identification.identity_resolver import resolve_identities
from speaker_identification.layout_classifier import ZohoLayoutClassifier
from speaker_identification.mouth_motion_analyzer import mouth_motion_score
from speaker_identification.participant_ocr import (
    ParticipantOCR,
    associate_labels_to_faces,
    stable_label_tile_ids,
)
from speaker_identification.participant_tracker import ParticipantTracker
from speaker_identification.participant_ui_detector import ParticipantUIDetector
from speaker_identification.pipeline import _sampling_times
from speaker_identification.schemas import (
    identified_transcript,
    speaker_turn_transcript,
    transcript_sha256,
)
from speaker_identification.speaker_ui_matcher import (
    match_turns_to_ui_speakers,
)
from speaker_identification.video_sync import (
    MediaTiming,
    StreamTiming,
    _combine_timing,
    iter_extract_frames,
)


class SpeakerTurnTranscriptTests(unittest.TestCase):
    def test_merges_only_adjacent_non_overlapping_turns_and_preserves_sources(self):
        source = {
            "recording_id": "rec",
            "speakers": [{
                "speaker_id": "SPEAKER_00",
                "participant_name": "Alex Example",
                "identity_status": "VERIFIED",
            }],
            "conversation": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alex Example",
                    "identity_status": "VERIFIED",
                    "start": 1.0,
                    "end": 2.0,
                    "text": "Good morning.",
                    "overlap": False,
                    "source_chunks": ["chunk_0"],
                    "words": [{"text": "Good", "start": 1.0, "end": 1.2}],
                },
                {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alex Example",
                    "identity_status": "VERIFIED",
                    "start": 2.5,
                    "end": 3.0,
                    "text": "Let's begin.",
                    "overlap": False,
                    "source_chunks": ["chunk_1"],
                    "words": [{"text": "begin.", "start": 2.6, "end": 3.0}],
                },
                {
                    "turn_id": "TURN_3",
                    "speaker_id": "SPEAKER_01",
                    "speaker_name": None,
                    "identity_status": "UNKNOWN",
                    "start": 3.1,
                    "end": 3.5,
                    "text": "One question.",
                    "overlap": False,
                    "source_chunks": ["chunk_1"],
                },
                {
                    "turn_id": "TURN_4",
                    "speaker_id": "SPEAKER_00",
                    "speaker_name": "Alex Example",
                    "identity_status": "VERIFIED",
                    "start": 3.6,
                    "end": 4.0,
                    "text": "Go ahead.",
                    "overlap": True,
                    "source_chunks": ["chunk_1"],
                },
            ],
        }

        result = speaker_turn_transcript(source, "source-hash")

        self.assertEqual(len(result["conversation"]), 3)
        first, interruption, overlapping = result["conversation"]
        self.assertEqual(first["source_turn_ids"], ["TURN_1", "TURN_2"])
        self.assertEqual(first["speaker_name"], "Alex Example")
        self.assertEqual(first["text"], "Good morning. Let's begin.")
        self.assertEqual((first["start"], first["end"]), (1.0, 3.0))
        self.assertEqual(first["source_chunks"], ["chunk_0", "chunk_1"])
        self.assertEqual(len(first["words"]), 2)
        self.assertIsNone(interruption["speaker_name"])
        self.assertEqual(interruption["text"], "One question.")
        self.assertEqual(overlapping["source_turn_ids"], ["TURN_4"])
        self.assertTrue(overlapping["overlap"])
        self.assertEqual(source["conversation"][0]["text"], "Good morning.")
        self.assertEqual(result["source_transcript_sha256"], "source-hash")

    def test_embedding_rebuild_prefers_clean_speaker_turn_sidecar(self):
        import auto_main

        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            transcript_path = (
                recording_dir / "transcripts" / "diarized_transcript.json"
            )
            speaker_turns_path = (
                recording_dir / "speaker_identification" / "speaker_turns.json"
            )
            transcript_path.parent.mkdir(parents=True)
            speaker_turns_path.parent.mkdir(parents=True)
            transcript_path.write_text("{}", encoding="utf-8")
            speaker_turns_path.write_text("{}", encoding="utf-8")
            searchable_path = recording_dir / "searchable_passages.json"
            metadata_path = recording_dir / "embedding_metadata.json"

            with (
                patch.object(
                    auto_main,
                    "build_searchable_passages",
                    return_value=searchable_path,
                ) as build_passages,
                patch.object(
                    auto_main,
                    "vectorize_searchable_passages",
                    return_value=metadata_path,
                ),
            ):
                auto_main.rebuild_recording_embeddings(
                    recording_dir,
                    "rec",
                    "Meeting",
                    {
                        "speaker_turns_path": str(speaker_turns_path),
                        "source_transcript_sha256": "source-hash",
                    },
                )

        self.assertEqual(
            build_passages.call_args.kwargs["transcript_path"],
            speaker_turns_path,
        )

    def test_embedding_rebuild_creates_unknown_clean_turns_without_identity_data(self):
        import auto_main

        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            transcript_path = (
                recording_dir / "transcripts" / "diarized_transcript.json"
            )
            transcript_path.parent.mkdir(parents=True)
            transcript_path.write_text(
                json.dumps({
                    "recording_id": "rec",
                    "conversation": [{
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 1.0,
                        "end": 2.0,
                        "text": "No identity evidence yet.",
                        "overlap": False,
                        "source_chunks": ["chunk_0"],
                    }],
                }),
                encoding="utf-8",
            )
            speaker_turns_path = (
                recording_dir / "speaker_identification" / "speaker_turns.json"
            )
            searchable_path = recording_dir / "searchable_passages.json"
            metadata_path = recording_dir / "embedding_metadata.json"

            with (
                patch.object(
                    auto_main,
                    "build_searchable_passages",
                    return_value=searchable_path,
                ) as build_passages,
                patch.object(
                    auto_main,
                    "vectorize_searchable_passages",
                    return_value=metadata_path,
                ),
            ):
                result = auto_main.rebuild_recording_embeddings(
                    recording_dir,
                    "rec",
                    "Meeting",
                )

            clean = json.loads(speaker_turns_path.read_text(encoding="utf-8"))

        self.assertEqual(result["speaker_turns_path"], str(speaker_turns_path))
        self.assertEqual(
            build_passages.call_args.kwargs["transcript_path"],
            speaker_turns_path,
        )
        self.assertEqual(clean["conversation"][0]["source_turn_ids"], ["TURN_1"])
        self.assertIsNone(clean["conversation"][0]["speaker_name"])
        self.assertEqual(clean["conversation"][0]["identity_status"], "UNKNOWN")

    def test_does_not_merge_across_large_gap_or_identity_status_change(self):
        result = speaker_turn_transcript(
            {
                "conversation": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 0.0,
                        "end": 1.0,
                        "text": "First.",
                        "identity_status": "UNVERIFIED",
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_00",
                        "speaker_name": "Alex",
                        "start": 1.5,
                        "end": 2.0,
                        "text": "Second.",
                        "identity_status": "VERIFIED",
                    },
                    {
                        "turn_id": "TURN_3",
                        "speaker_id": "SPEAKER_00",
                        "speaker_name": "Alex",
                        "start": 4.0,
                        "end": 4.5,
                        "text": "Later.",
                        "identity_status": "VERIFIED",
                    },
                ]
            },
            "source-hash",
        )

        self.assertEqual(len(result["conversation"]), 3)
        self.assertIsNone(result["conversation"][0]["speaker_name"])


class OCRTests(unittest.TestCase):
    def _ocr(self, output_data):
        import pytesseract

        executable = Path(tempfile.gettempdir()) / "tesseract-test.exe"
        with (
            patch(
                "speaker_identification.participant_ocr._tesseract_executable",
                return_value=executable,
            ),
            patch.object(pytesseract, "get_languages", return_value=["eng"]),
        ):
            ocr = ParticipantOCR()
        return ocr, patch.object(
            pytesseract,
            "image_to_data",
            return_value=output_data,
        )

    @staticmethod
    def _data(text, boxes, confidence, lines=None):
        lines = lines or list(range(1, len(text) + 1))
        return {
            "text": text,
            "conf": [str(value) for value in confidence],
            "left": [box[0] for box in boxes],
            "top": [box[1] for box in boxes],
            "width": [box[2] for box in boxes],
            "height": [box[3] for box in boxes],
            "page_num": [1] * len(text),
            "block_num": [1] * len(text),
            "par_num": [1] * len(text),
            "line_num": lines,
        }

    def test_empty_or_unreadable_frame_produces_no_labels(self):
        data = self._data([], [], [])
        ocr, mocked = self._ocr(data)
        with mocked:
            self.assertEqual(ocr.read_labels(np.zeros((20, 20, 3)), 1.0), [])

    def test_multiple_names_are_grouped_and_associated_by_geometry(self):
        scale = ParticipantOCR._UPSCALE_FACTOR
        data = self._data(
            ["Alex", "Jordan"],
            [
                [round(value * scale) for value in box]
                for box in ([15, 48, 34, 12], [105, 48, 48, 12])
            ],
            [92, 88],
        )
        ocr, mocked = self._ocr(data)
        faces = [
            {"track_id": "FACE_TRACK_001", "bbox": [10, 10, 40, 50]},
            {"track_id": "FACE_TRACK_002", "bbox": [100, 10, 55, 50]},
        ]
        with mocked:
            labels = ocr.read_labels(np.zeros((100, 200, 3)), 5.0)
        linked = associate_labels_to_faces(labels, faces)
        self.assertEqual([item["candidate_name"] for item in linked], ["Alex", "Jordan"])
        self.assertEqual(
            [item["track_id"] for item in linked],
            ["FACE_TRACK_001", "FACE_TRACK_002"],
        )
        self.assertTrue(all(item["association_status"] == "SPATIAL_CANDIDATE" for item in linked))

    def test_duplicate_display_labels_at_the_same_time_do_not_merge_tracks(self):
        labels = [
            {
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_001",
                "timestamp": 2.0,
                "association_status": "SPATIAL_CANDIDATE",
            },
            {
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_002",
                "timestamp": 2.0,
                "association_status": "SPATIAL_CANDIDATE",
            },
        ]
        self.assertEqual(stable_label_tile_ids(labels), {})

    def test_repeated_nonduplicate_label_bridges_short_track_ids(self):
        labels = [
            {
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_001",
                "timestamp": 2.0,
                "association_status": "SPATIAL_CANDIDATE",
            },
            {
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_002",
                "timestamp": 5.0,
                "association_status": "SPATIAL_CANDIDATE",
            },
        ]
        aliases = stable_label_tile_ids(labels)
        self.assertEqual(aliases["FACE_TRACK_001"], aliases["FACE_TRACK_002"])


class VisualTrackingTests(unittest.TestCase):
    def test_face_tracks_use_only_spatial_continuity(self):
        tracker = ParticipantTracker(maximum_gap_seconds=1.0)
        detection = {
            "bbox": [10.0, 10.0, 40.0, 50.0],
            "landmarks": [],
            "score": 0.95,
        }
        first = tracker.update(0.0, [detection], (200, 100))
        second = tracker.update(
            0.5,
            [{**detection, "bbox": [12.0, 11.0, 40.0, 50.0]}],
            (200, 100),
        )
        self.assertEqual(first[0]["track_id"], second[0]["track_id"])
        self.assertNotIn("participant_name", second[0])

    def test_five_point_face_landmarks_locate_mouth_without_identity(self):
        face = {
            "bbox": [10, 10, 40, 50],
            "landmarks": [
                [20, 25], [40, 25], [30, 35], [38, 48], [22, 48],
            ],
        }
        points = extract_face_landmarks(face)
        self.assertEqual(set(points), {
            "right_eye", "left_eye", "nose_tip", "mouth_right", "mouth_left",
        })
        self.assertEqual(mouth_region(face, 100, 100), (15, 41, 44, 54))

    def test_static_avatar_has_zero_optical_flow_activity(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        face = {
            "bbox": [20, 10, 40, 60],
            "landmarks": [
                [30, 25], [50, 25], [40, 38], [49, 50], [31, 50],
            ],
        }
        result = mouth_motion_score(frame, frame.copy(), face, face, 0.25)
        self.assertTrue(result["available"])
        self.assertEqual(result["raw_optical_flow"], 0.0)

    def test_missing_motion_and_overlapping_turns_abstain(self):
        turn = {
            "turn_id": "TURN_1",
            "speaker_id": "SPEAKER_00",
            "start": 1.0,
            "end": 2.0,
            "overlap": False,
        }
        unavailable = assess_speaker_turn(turn, [], 0.0)
        self.assertEqual(unavailable["status"], "UNAVAILABLE")
        ambiguous = assess_speaker_turn(
            {**turn, "overlap": True},
            [],
            0.0,
        )
        self.assertEqual(ambiguous["status"], "AMBIGUOUS")
        self.assertIsNone(ambiguous["candidate_track_id"])

    def test_multiple_equally_active_tracks_are_ambiguous(self):
        turn = {
            "turn_id": "TURN_1",
            "speaker_id": "SPEAKER_00",
            "start": 0.0,
            "end": 1.0,
        }
        motion = [
            {"track_id": track, "timestamp": timestamp, "normalized_motion_per_second": 0.5}
            for track in ("FACE_TRACK_001", "FACE_TRACK_002")
            for timestamp in (0.1, 0.3, 0.5)
        ]
        result = assess_speaker_turn(turn, motion, 0.0)
        self.assertEqual(result["status"], "AMBIGUOUS")
        self.assertIsNone(result["candidate_track_id"])


class ParticipantUITests(unittest.TestCase):
    @staticmethod
    def _label(name, x):
        return {
            "candidate_name": name,
            "ocr_text": name,
            "ocr_confidence": 95.0,
            "bbox": [x, 80, 60, 16],
            "timestamp": 10.0,
            "region_type": "participant_sidebar",
            "participant_name_candidate": True,
            "participant_tile_id": f"TILE_{x}",
            "tile_bbox": [max(0, x - 50), 40, 160, 100],
        }

    def _detector_with_icon_scores(
        self,
        labels,
        muted=False,
        camera_gap=10,
    ):
        detector = ParticipantUIDetector()
        tiles = [
            {
                "bbox": [label["bbox"][0] - 50, 20, 200, 100],
                "area": 20_000,
                "area_ratio": 0.2,
            }
            for label in labels
        ]
        muted_template = detector._muted_mic

        def icon_score(gray, label, template):
            if gray.size == 0:
                return 0.0, (0, 0)
            if template is muted_template:
                return (0.99 if muted else 0.1), (
                    label["bbox"][0] + label["bbox"][2] + 10,
                    label["bbox"][1],
                )
            return 0.99, (
                label["bbox"][0] + label["bbox"][2] + camera_gap,
                label["bbox"][1],
            )

        return detector, tiles, icon_score

    def test_camera_icon_position_never_establishes_mic_state_or_speaker(self):
        import numpy as np

        labels = [self._label("Alex", 100)]
        detector, tiles, icon_score = self._detector_with_icon_scores(labels)
        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(
                np.zeros((200, 400, 3), dtype=np.uint8),
                10.0,
                labels,
            )
        self.assertEqual(observations[0]["microphone_state"], "UNKNOWN")
        self.assertEqual(observations[0]["camera_state"], "CAMERA_OFF")
        self.assertIsNone(observations[0]["mic_icon_bbox"])
        self.assertIsNotNone(observations[0]["camera_icon_bbox"])
        self.assertEqual(active["status"], "UNKNOWN")
        self.assertIsNone(active["participant_name"])
        self.assertFalse(active["unique_unmuted_mic_candidate"])

    def test_camera_icon_far_from_label_does_not_imply_unmuted(self):
        import numpy as np

        labels = [self._label("Alex", 100)]
        detector, tiles, icon_score = self._detector_with_icon_scores(
            labels,
            camera_gap=30,
        )
        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(
                np.zeros((200, 400, 3), dtype=np.uint8),
                10.0,
                labels,
            )
        self.assertEqual(observations[0]["microphone_state"], "UNKNOWN")
        self.assertEqual(active["status"], "UNKNOWN")

    def test_camera_icon_position_does_not_create_open_mic_candidates(self):
        import numpy as np

        labels = [self._label("Alex", 100), self._label("Jordan", 350)]
        detector, tiles, _ = self._detector_with_icon_scores(labels)

        def icon_score(gray, label, template):
            if template is detector._muted_mic:
                return 0.1, (0, 0)
            gap = 10 if label["candidate_name"] == "Alex" else 30
            return 0.99, (
                label["bbox"][0] + label["bbox"][2] + gap,
                label["bbox"][1],
            )

        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(
                np.zeros((200, 600, 3), dtype=np.uint8),
                10.0,
                labels,
            )

        self.assertEqual(active["status"], "UNKNOWN")
        self.assertIsNone(active["participant_name"])
        self.assertFalse(active["unique_unmuted_mic_candidate"])
        self.assertTrue(all(
            item["microphone_state"] == "UNKNOWN"
            for item in observations
        ))

    def test_multiple_camera_icons_do_not_create_speaker_candidates(self):
        import numpy as np

        labels = [self._label("Alex", 100), self._label("Jordan", 350)]
        detector, tiles, icon_score = self._detector_with_icon_scores(labels)
        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(
                np.zeros((200, 600, 3), dtype=np.uint8),
                10.0,
                labels,
            )
        self.assertEqual(active["status"], "UNKNOWN")
        self.assertIsNone(active["participant_name"])
        self.assertTrue(all(
            item["microphone_state"] == "UNKNOWN"
            for item in observations
        ))

    def test_speaking_indicator_resolves_camera_off_tiles(self):
        import cv2
        import numpy as np

        labels = [self._label("Alex", 100), self._label("Jordan", 350)]
        detector, tiles, icon_score = self._detector_with_icon_scores(labels)
        frame = np.zeros((200, 600, 3), dtype=np.uint8)
        for x, top, bottom in ((72, 84, 90), (79, 79, 90), (86, 83, 90)):
            cv2.rectangle(frame, (x, top), (x + 2, bottom), (0, 255, 0), -1)

        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(frame, 10.0, labels)

        self.assertEqual(
            [item["active_speaker_indicator_verified"] for item in observations],
            [True, False],
        )
        self.assertEqual(active["status"], "CANDIDATE")
        self.assertEqual(active["participant_name"], "Alex")
        self.assertTrue(active["active_speaker_indicator_verified"])
        self.assertEqual(observations[0]["microphone_state"], "UNKNOWN")
        self.assertEqual(active["participant_tile_id"], "TILE_100")
        self.assertIsNotNone(active["active_speaker_indicator_bbox"])
        self.assertIn("contained", active["detection_reason"])

    def test_zoom_gallery_border_selects_the_name_inside_the_active_tile(self):
        import cv2

        labels = [{
            "candidate_name": None,
            "ocr_text": "cr Andrew Brown",
            "ocr_confidence": 95.0,
            "bbox": [100, 135, 120, 16],
            "region_type": "unknown",
            "participant_name_candidate": False,
            "participant_tile_id": None,
            "tile_bbox": None,
        }, {
            "candidate_name": None,
            "ocr_text": "not a participant",
            "ocr_confidence": 95.0,
            "bbox": [350, 135, 120, 16],
            "region_type": "unknown",
            "participant_name_candidate": False,
            "participant_tile_id": None,
            "tile_bbox": None,
        }]
        detector = ParticipantUIDetector()
        frame = np.zeros((220, 620, 3), dtype=np.uint8)
        cv2.rectangle(frame, (70, 60), (270, 180), (0, 255, 0), 3)

        with (
            patch.object(detector, "_icon_match", return_value=(0.1, (0, 0))),
        ):
            observations, active = detector.observe(frame, 10.0, labels)

        self.assertEqual(
            [item["active_speaker_indicator_verified"] for item in observations],
            [True],
        )
        self.assertEqual(active["participant_name"], "Andrew Brown")
        self.assertEqual(
            active["active_speaker_indicator_type"],
            "ZOOM_GALLERY_BORDER",
        )
        self.assertIn(
            "zoom_gallery_active_speaker_border",
            active["evidence_source"],
        )

    def test_browser_chrome_indicator_is_rejected_without_participant_tile(self):
        import numpy as np

        detector = ParticipantUIDetector()
        label = {
            "candidate_name": None,
            "ocr_text": "th",
            "bbox": [322, 131, 8, 7],
            "region_type": "browser_chrome",
            "participant_name_candidate": False,
            "tile_bbox": None,
        }
        with patch.object(
            detector,
            "_green_bar_indicator",
            return_value=[302, 130, 15, 8],
        ):
            observations, active = detector.observe(
                np.zeros((300, 600, 3), dtype=np.uint8),
                702.801,
                [label],
            )

        self.assertEqual(observations, [])
        self.assertEqual(active["status"], "UNKNOWN")
        self.assertEqual(active["evidence_ids"], [])
        self.assertEqual(
            active["rejected_active_indicator_candidates"][0]["region_type"],
            "browser_chrome",
        )

    def test_indicator_outside_recognized_tile_is_not_an_active_event(self):
        import numpy as np

        detector = ParticipantUIDetector()
        label = self._label("Alex", 100)
        with patch.object(
            detector,
            "_green_bar_indicator",
            return_value=[10, 10, 15, 8],
        ):
            observations, active = detector.observe(
                np.zeros((300, 600, 3), dtype=np.uint8),
                10.0,
                [label],
            )

        self.assertEqual(active["status"], "UNKNOWN")
        self.assertFalse(observations[0]["active_speaker_indicator_verified"])
        self.assertEqual(
            active["rejected_active_indicator_candidates"][0][
                "detection_reason"
            ],
            (
                "Indicator-like pixels fell outside the associated "
                "participant tile bounding box."
            ),
        )

    def test_active_indicator_requires_a_stable_participant_tile_id(self):
        import numpy as np

        detector = ParticipantUIDetector()
        label = self._label("Alex", 100)
        label["participant_tile_id"] = None
        with patch.object(
            detector,
            "_green_bar_indicator",
            return_value=[72, 84, 15, 8],
        ):
            observations, active = detector.observe(
                np.zeros((300, 600, 3), dtype=np.uint8),
                10.0,
                [label],
            )

        self.assertEqual(observations, [])
        self.assertEqual(active["status"], "UNKNOWN")
        self.assertEqual(active["evidence_ids"], [])

    def test_shared_screen_ocr_is_not_a_participant_name_candidate(self):
        import numpy as np

        detector = ParticipantUIDetector()
        label = {
            "candidate_name": None,
            "ocr_text": "Jordan Example",
            "bbox": [200, 200, 120, 20],
            "region_type": "shared_screen",
            "participant_name_candidate": False,
            "tile_bbox": None,
        }
        observations, active = detector.observe(
            np.zeros((400, 600, 3), dtype=np.uint8),
            10.0,
            [label],
        )
        self.assertEqual(observations, [])
        self.assertEqual(active["status"], "UNKNOWN")


    def test_muted_microphone_does_not_create_active_candidate(self):
        import numpy as np

        labels = [self._label("Alex", 100)]
        detector, tiles, icon_score = self._detector_with_icon_scores(
            labels,
            muted=True,
        )
        with (
            patch.object(detector, "_visual_tiles", return_value=tiles),
            patch.object(detector, "_icon_match", side_effect=icon_score),
        ):
            observations, active = detector.observe(
                np.zeros((200, 400, 3), dtype=np.uint8),
                10.0,
                labels,
            )
        self.assertEqual(observations[0]["microphone_state"], "MUTED")
        self.assertEqual(active["status"], "UNKNOWN")

    def test_multiscale_template_matches_small_muted_microphone_icon(self):
        import cv2
        import numpy as np

        detector = ParticipantUIDetector()
        template = detector._muted_mic
        small_template = cv2.resize(
            template,
            (15, 15),
            interpolation=cv2.INTER_AREA,
        )
        gray = np.full((120, 180), 128, dtype=np.uint8)
        gray[80:95, 90:105] = small_template

        score, location = detector._icon_match(
            gray,
            self._label("Alex", 20),
            template,
        )

        self.assertGreaterEqual(score, detector._ICON_THRESHOLD)
        self.assertEqual(location, (90, 80))


class LayoutClassifierTests(unittest.TestCase):
    def setUp(self):
        self.classifier = ZohoLayoutClassifier()

    @staticmethod
    def _label(text, x, y):
        return {
            "candidate_name": text,
            "ocr_confidence": 95.0,
            "bbox": [x, y, max(40, len(text) * 7), 16],
            "timestamp": 1.0,
        }

    def test_unknown_layout_does_not_promote_arbitrary_screen_text(self):
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)
        labels = [
            self._label("Alex Example", 420, 250),
            self._label("Jordan Example", 560, 320),
        ]
        result = self.classifier.classify(frame, labels, [])
        self.assertEqual(result["layout_type"], "unknown")
        self.assertEqual(result["participant_name_candidates"], [])
        self.assertTrue(all(
            item["region_type"] == "unknown"
            and item["participant_name_candidate"] is False
            and item["candidate_name"] is None
            for item in result["labels"]
        ))

    def test_repeated_edge_name_rows_form_sidebar_candidates_without_faces(self):
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)
        labels = [
            self._label("Alex Example", 900, 120),
            self._label("Jordan Sample", 900, 300),
            self._label("Taylor Person", 900, 500),
        ]
        result = self.classifier.classify(frame, labels, [])
        self.assertEqual(result["layout_type"], "participant_sidebar")
        self.assertEqual(len(result["participant_name_candidates"]), 3)
        self.assertTrue(all(
            item["region_type"] == "participant_sidebar"
            and item["participant_name_candidate"] is True
            and item["tile_bbox"] is not None
            and item["candidate_label_track_id"]
            for item in result["participant_name_candidates"]
        ))

    def test_browser_band_is_classified_separately_from_sidebar(self):
        frame = np.zeros((800, 1200, 3), dtype=np.uint8)
        labels = [
            self._label("Tab One", 20, 10),
            self._label("Tab Two", 180, 10),
            self._label("Join Meeting", 340, 10),
            self._label("File", 20, 55),
            self._label("Edit", 80, 55),
            self._label("Alex Example", 900, 180),
            self._label("Jordan Sample", 900, 360),
            self._label("Taylor Person", 900, 540),
        ]
        result = self.classifier.classify(frame, labels, [])
        self.assertEqual(
            result["layout_type"],
            "browser_screen_share_with_participant_sidebar",
        )
        self.assertEqual(result["labels"][0]["region_type"], "browser_chrome")
        self.assertEqual(
            result["labels"][5]["region_type"],
            "participant_sidebar",
        )
        self.assertTrue(any(
            region["region_type"] == "shared_screen"
            for region in result["regions"]
        ))


class SynchronizationTests(unittest.TestCase):
    def test_audio_to_video_mapping_applies_measured_offset(self):
        timing = MediaTiming(
            recording_path="video.mp4",
            source="test",
            audio=StreamTiming("audio", 1.0, 10.0, "1/48000"),
            video=StreamTiming("video", 1.25, 10.0, "1/90000", 1920, 1080, 30),
            audio_video_offset_seconds=0.25,
            duration_delta_seconds=0.0,
            synchronization_reliable=True,
            synchronization_reason=None,
        )
        self.assertEqual(timing.audio_to_video_time(3.0), 2.75)

    def test_missing_stream_and_drift_mark_synchronization_unreliable(self):
        audio = StreamTiming("audio", 0.0, 10.0, "1/48000")
        video = StreamTiming("video", 0.0, 12.0, "1/90000", 1920, 1080, 30)
        timing = _combine_timing(
            Path("video.mp4"),
            "test",
            audio,
            video,
            offset_tolerance_seconds=0.25,
        )
        self.assertFalse(timing.synchronization_reliable)
        self.assertIn("differ", timing.synchronization_reason)
        missing_audio = _combine_timing(
            Path("video.mp4"),
            "test",
            None,
            video,
            offset_tolerance_seconds=0.25,
        )
        self.assertFalse(missing_audio.synchronization_reliable)


class VideoFrameStreamingTests(unittest.TestCase):
    def test_iter_extract_frames_yields_without_materializing_the_full_video(self):
        from fractions import Fraction

        from speaker_identification import video_sync

        class FakeFrame:
            time_base = Fraction(1, 1)

            def __init__(self, pts, container):
                self.pts = pts
                self.container = container

            def to_ndarray(self, format):
                self.container.conversion_count += 1
                return np.full((2, 2, 3), self.pts, dtype=np.uint8)

        class FakeContainer:
            def __init__(self):
                self.streams = [SimpleNamespace(
                    type="video",
                    start_time=None,
                    time_base=Fraction(1, 1),
                )]
                self.conversion_count = 0
                self.target_seconds = 0.0
                self.frames = [
                    FakeFrame(index, self)
                    for index in range(3)
                ]

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def seek(self, offset, **kwargs):
                self.target_seconds = offset / video_sync.av.time_base

            def decode(self, stream):
                return (
                    frame
                    for frame in self.frames
                    if frame.pts * frame.time_base >= self.target_seconds
                )

        container = FakeContainer()
        with patch.object(video_sync.av, "open", return_value=container):
            frames = iter_extract_frames(Path("ignored.mp4"), [0.0, 1.0])
            self.assertEqual(container.conversion_count, 0)
            first = next(frames)
            self.assertEqual(container.conversion_count, 1)
            second = next(frames)
            self.assertEqual(container.conversion_count, 2)

        self.assertEqual(first["timestamp"], 0.0)
        self.assertEqual(second["timestamp"], 1.0)


class AdaptiveSamplingTests(unittest.TestCase):
    def test_samples_interval_edges_midpoint_and_dense_transition_windows(self):
        turns = [{
            "turn_id": "TURN_1",
            "speaker_id": "SPEAKER_00",
            "start": 10.0,
            "end": 20.0,
        }]
        samples = _sampling_times(
            turns,
            30.0,
            10,
            1.0,
            3.0,
            sampling_interval_seconds=1.0,
            transition_window_seconds=0.75,
        )
        self.assertIn(10.0, samples)
        self.assertIn(15.0, samples)
        self.assertIn(20.0, samples)
        self.assertIn(9.25, samples)
        self.assertIn(20.75, samples)
        self.assertGreater(len(samples), 3)

    def test_overlapping_turns_are_sampled_but_invalid_interval_rejected(self):
        turns = [
            {
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 1.0,
                "end": 4.0,
                "overlap": True,
            },
            {
                "turn_id": "TURN_2",
                "speaker_id": "SPEAKER_01",
                "start": 2.0,
                "end": 5.0,
                "overlap": True,
            },
        ]
        samples = _sampling_times(
            turns,
            10.0,
            10,
            1.0,
            3.0,
        )
        self.assertIn(1.0, samples)
        self.assertIn(2.0, samples)
        self.assertIn(4.0, samples)
        self.assertIn(5.0, samples)
        with self.assertRaises(ValueError):
            _sampling_times(turns, 10.0, 10, 0.0, 3.0)


class IdentityResolutionTests(unittest.TestCase):
    def test_name_variant_reconciliation_handles_ocr_truncation_and_unicode(self):
        from speaker_identification.speaker_ui_matcher import (
            _reconcile_name_variants,
            discover_participant_names,
        )

        self.assertEqual(
            _reconcile_name_variants(
                ["Cr Andrew Bro", "Andrew Brown"],
                ["ZOOM_TILE_328_358", "ZOOM_TILE_328_358"],
            ),
            "Andrew Brown",
        )
        self.assertEqual(
            _reconcile_name_variants(
                ["Stephanie", "Stephanie Shores"],
                ["ZOOM_TILE_948_6", "ZOOM_TILE_948_6"],
            ),
            "Stephanie Shores",
        )
        self.assertIsNone(
            _reconcile_name_variants(
                ["Andrew Brown", "Liz Stolwyk"],
                ["ZOOM_TILE_1", "ZOOM_TILE_2"],
            )
        )
        catalog = discover_participant_names([
            {
                "participant_name": "Stephanie",
                "participant_tile_id": "ZOOM_TILE_948_6",
                "active_speaker_indicator_verified": True,
                "timestamp": 100.0,
            },
            {
                "participant_name": "Stephanie Shores",
                "participant_tile_id": "ZOOM_TILE_948_6",
                "active_speaker_indicator_verified": True,
                "timestamp": 110.0,
            },
        ])
        self.assertEqual(catalog[0]["participant_name"], "Stephanie Shores")
        self.assertEqual(catalog[0]["observation_count"], 2)

    def test_av_candidate_name_remains_unverified_and_is_not_public_name(self):
        labels = [
            {
                "evidence_id": "OCR_1",
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_001",
                "participant_tile_id": "DISPLAY_TILE_A",
                "association_status": "SPATIAL_CANDIDATE",
            },
            {
                "evidence_id": "OCR_2",
                "candidate_name": "Alex",
                "track_id": "FACE_TRACK_002",
                "participant_tile_id": "DISPLAY_TILE_A",
                "association_status": "SPATIAL_CANDIDATE",
            },
        ]
        result = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            labels,
            {
                "SPEAKER_00": {
                    "candidate_track_id": "DISPLAY_TILE_A",
                    "supporting_turn_count": 2,
                }
            },
        )
        speaker = result["speakers"]["SPEAKER_00"]
        self.assertEqual(speaker["identity_status"], "UNVERIFIED")
        self.assertEqual(speaker["candidate_name"], "Alex")
        self.assertIsNone(speaker["participant_name"])

    def test_first_party_mapping_and_human_confirmation_can_verify(self):
        direct = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            first_party_mapping={
                "SPEAKER_00": {
                    "participant_id": "P1",
                    "participant_name": "Alex",
                }
            },
        )
        self.assertEqual(
            direct["speakers"]["SPEAKER_00"]["identity_status"],
            "VERIFIED",
        )
        confirmed = resolve_identities(
            "rec",
            ["SPEAKER_01"],
            [],
            {},
            human_confirmations={
                "SPEAKER_01": {"participant_name": "Jordan"},
            },
        )
        self.assertEqual(
            confirmed["speakers"]["SPEAKER_01"]["verification_method"],
            "human_confirmation",
        )

    def test_duplicate_names_and_missing_evidence_are_unknown(self):
        labels = []
        for track in ("TILE_A", "TILE_B"):
            for index in (1, 2):
                labels.append({
                    "evidence_id": f"{track}_{index}",
                    "candidate_name": "Alex",
                    "track_id": track,
                    "participant_tile_id": track,
                    "association_status": "SPATIAL_CANDIDATE",
                })
        result = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            labels,
            {"SPEAKER_00": {"candidate_track_id": None}},
        )
        self.assertEqual(result["speakers"]["SPEAKER_00"]["identity_status"], "UNKNOWN")
        self.assertEqual(result["unresolved_duplicate_labels"], ["Alex"])

    def test_identified_transcript_copies_turns_without_mutating_source(self):
        transcript = {
            "recording_id": "rec",
            "speaker_ids": ["SPEAKER_00"],
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 1.0,
                "end": 2.0,
                "text": "words",
                "overlap": False,
                "source_chunks": ["chunk_1"],
                "words": [{"text": "words", "start": 1.2, "end": 1.8}],
            }],
        }
        original_turn = dict(transcript["conversation"][0])
        output = identified_transcript(
            transcript,
            {
                "speakers": {
                    "SPEAKER_00": {
                        "identity_status": "UNVERIFIED",
                        "participant_name": None,
                        "evidence_ids": ["E1"],
                    }
                }
            },
        )
        self.assertEqual(transcript["conversation"][0], original_turn)
        self.assertEqual(output["conversation"][0]["words"], original_turn["words"])
        self.assertIsNone(output["conversation"][0]["speaker_identity"]["participant_name"])

    def test_speaker_candidate_evidence_is_not_repeated_as_direct_turn_evidence(self):
        output = identified_transcript(
            {
                "conversation": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 1.0,
                        "end": 2.0,
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_00",
                        "start": 3.0,
                        "end": 4.0,
                    },
                ],
            },
            {
                "speakers": {
                    "SPEAKER_00": {
                        "identity_status": "UNVERIFIED",
                        "candidate_name": "Alex Example",
                        "participant_name": None,
                        "evidence_ids": ["UI_SPEAKER_CANDIDATE"],
                    }
                }
            },
            {
                "TURN_2": {
                    "status": "UNVERIFIED",
                    "candidate_name": "Alex Example",
                    "evidence_ids": ["UI_TURN_2"],
                    "evidence_source": ["zoho_active_speaker_indicator"],
                }
            },
        )

        unmatched, matched = output["conversation"]
        self.assertEqual(unmatched["identity_status"], "UNKNOWN")
        self.assertEqual(
            unmatched["speaker_identity"]["evidence_scope"],
            "none",
        )
        self.assertEqual(unmatched["speaker_identity"]["evidence_ids"], [])
        self.assertIsNone(unmatched["speaker_identity"]["candidate_name"])
        self.assertEqual(matched["identity_status"], "UNVERIFIED")
        self.assertEqual(
            matched["speaker_identity"]["evidence_scope"],
            "turn",
        )
        self.assertEqual(
            matched["speaker_identity"]["turn_evidence_ids"],
            ["UI_TURN_2"],
        )
        self.assertEqual(
            matched["speaker_identity"]["speaker_evidence_ids"],
            [],
        )
        self.assertEqual(
            output["speakers"][0]["evidence_ids"],
            ["UI_SPEAKER_CANDIDATE"],
        )

    def test_confirmed_identity_overrides_turn_level_candidate(self):
        output = identified_transcript(
            {
                "conversation": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 1.0,
                    "end": 2.0,
                    "words": [],
                }],
            },
            {
                "speakers": {
                    "SPEAKER_00": {
                        "identity_status": "VERIFIED",
                        "participant_name": "Alex",
                        "verification_method": "human_confirmation",
                        "evidence_ids": ["TURN_1"],
                    }
                }
            },
            {
                "TURN_1": {
                    "status": "UNVERIFIED",
                    "candidate_name": "Someone Else",
                    "participant_name": None,
                }
            },
        )
        turn = output["conversation"][0]
        self.assertEqual(turn["speaker_name"], "Alex")
        self.assertEqual(turn["identity_status"], "VERIFIED")

    def test_confirmation_file_validates_recording_speaker_and_turn(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "identity_confirmations.json"
            path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "recording_id": "rec",
                    "confirmations": [{
                        "speaker_id": "SPEAKER_00",
                        "participant_name": "  Alex  Example ",
                        "evidence_turn_ids": ["TURN_1"],
                    }],
                }),
                encoding="utf-8",
            )
            turns = [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "overlap": False,
            }]
            result = load_identity_confirmations(path, "rec", turns)
            self.assertEqual(
                result["SPEAKER_00"]["participant_name"],
                "Alex Example",
            )
            self.assertEqual(result["SPEAKER_00"]["evidence_ids"], ["TURN_1"])
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_identity_confirmations(path, "other-rec", turns)

            invalid_speaker = [{
                **turns[0],
                "speaker_id": "SPEAKER_01",
            }]
            with self.assertRaisesRegex(ValueError, "does not belong"):
                load_identity_confirmations(path, "rec", invalid_speaker)

    def test_repeated_open_mic_observations_do_not_match_a_speaker(self):
        turns = [
            {
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 10.0,
                "end": 12.0,
            },
            {
                "turn_id": "TURN_2",
                "speaker_id": "SPEAKER_00",
                "start": 20.0,
                "end": 22.0,
            },
        ]
        observations = [
            {
                "timestamp": timestamp,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "evidence_ids": [f"UI_{index}"],
            }
            for index, timestamp in enumerate(
                (10.25, 11.25, 20.25, 21.25),
                start=1,
            )
        ]
        matches, speakers = match_turns_to_ui_speakers(turns, observations, 0.0)
        self.assertEqual([item["status"] for item in matches], ["UNKNOWN", "UNKNOWN"])
        self.assertEqual(speakers, {})

    def test_unmuted_mic_state_does_not_identify_a_speaker(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": start + 2.0,
            }
            for turn_id, start in (("TURN_1", 10.0), ("TURN_2", 20.0))
        ]
        observations = [
            {
                "timestamp": timestamp,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "microphone_state": "UNMUTED",
                "unique_unmuted_mic_candidate": True,
                "evidence_ids": [f"UI_{index}"],
            }
            for index, timestamp in enumerate(
                (10.25, 11.25, 20.25, 21.25),
                start=1,
            )
        ]

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=candidates,
        )

        self.assertEqual(
            [item["status"] for item in matches],
            ["UNKNOWN", "UNKNOWN"],
        )
        self.assertEqual(candidates, {})
        self.assertEqual(
            resolved["speakers"]["SPEAKER_00"]["identity_status"],
            "UNKNOWN",
        )

    def test_legacy_mic_only_verified_candidate_is_downgraded(self):
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates={
                "SPEAKER_00": {
                    "candidate_name": "Alex",
                    "identity_status": "VERIFIED",
                    "unique_unmuted_mic_validated": True,
                    "active_speaker_indicator_validated": False,
                }
            },
        )

        speaker = resolved["speakers"]["SPEAKER_00"]
        self.assertEqual(speaker["identity_status"], "UNVERIFIED")
        self.assertEqual(speaker["candidate_name"], "Alex")
        self.assertIsNone(speaker["participant_name"])

    def test_open_mic_candidates_cannot_claim_any_speaker_ids(self):
        turns = [
            {
                "turn_id": f"TURN_{index}",
                "speaker_id": speaker_id,
                "start": start,
                "end": start + 2.0,
            }
            for speaker_id, first_start in (
                ("SPEAKER_00", 10.0),
                ("SPEAKER_01", 30.0),
            )
            for index, start in (
                (1, first_start),
                (2, first_start + 10.0),
            )
        ]
        observations = [
            {
                "timestamp": turn["start"] + 0.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "microphone_state": "UNMUTED",
                "unique_unmuted_mic_candidate": True,
                "evidence_ids": [turn["turn_id"]],
            }
            for turn in turns
        ]

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )

        self.assertEqual(candidates, {})
        self.assertEqual([item["status"] for item in matches], ["UNKNOWN"] * 4)
        self.assertTrue(all(item["participant_name"] is None for item in matches))

    def test_explicitly_validated_speaking_indicator_can_verify(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": start + 2.0,
            }
            for turn_id, start in (("TURN_1", 10.0), ("TURN_2", 20.0))
        ]
        observations = [
            {
                "timestamp": timestamp,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": [f"UI_{index}"],
            }
            for index, timestamp in enumerate(
                (10.25, 11.25, 20.25, 21.25),
                start=1,
            )
        ]
        _, candidates = match_turns_to_ui_speakers(turns, observations, 0.0)
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=candidates,
        )
        self.assertEqual(
            resolved["speakers"]["SPEAKER_00"]["identity_status"],
            "VERIFIED",
        )
        self.assertEqual(
            resolved["speakers"]["SPEAKER_00"]["participant_name"],
            "Alex",
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["verified_turn_ids"],
            ["TURN_1", "TURN_2"],
        )

    def test_one_speaking_indicator_per_turn_overrides_unmuted_ambiguity(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": start + 2.0,
            }
            for turn_id, start in (("TURN_1", 10.0), ("TURN_2", 20.0))
        ]
        observations = [
            {
                "timestamp": 10.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["ACTIVE_1"],
            },
            {
                "timestamp": 11.0,
                "participant_name": None,
                "status": "AMBIGUOUS",
                "evidence_ids": ["MIC_1", "MIC_2"],
            },
            {
                "timestamp": 20.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["ACTIVE_2"],
            },
            {
                "timestamp": 21.0,
                "participant_name": None,
                "status": "AMBIGUOUS",
                "evidence_ids": ["MIC_3", "MIC_4"],
            },
        ]

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )

        self.assertEqual(
            [item["status"] for item in matches],
            ["VERIFIED", "VERIFIED"],
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["identity_status"],
            "VERIFIED",
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["candidate_name"],
            "Alex",
        )

    def test_multiple_indicators_in_one_turn_count_as_one_speaking_event(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": end,
            }
            for turn_id, start, end in (
                ("TURN_1", 10.0, 14.0),
                ("TURN_2", 20.0, 22.0),
                ("TURN_3", 30.0, 32.0),
            )
        ]
        observations = [
            {
                "timestamp": 10.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["ACTIVE_1"],
            },
            {
                "timestamp": 12.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["ACTIVE_2"],
            },
            {
                "timestamp": 20.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "evidence_ids": ["MIC_1"],
            },
            {
                "timestamp": 30.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "evidence_ids": ["MIC_2"],
            },
        ]

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )

        self.assertEqual(
            candidates["SPEAKER_00"]["identity_status"],
            "UNVERIFIED",
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["verified_turn_count"],
            1,
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["verified_turn_ids"],
            ["TURN_1"],
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["active_speaker_indicator_observations"],
            2,
        )
        self.assertEqual(matches[0]["status"], "VERIFIED")
        self.assertIn(
            "zoho_active_speaker_indicator",
            candidates["SPEAKER_00"]["evidence_source"],
        )

    def test_zoom_gallery_name_variants_resolve_to_full_name(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": start + 2.0,
            }
            for turn_id, start in (("TURN_1", 10.0), ("TURN_2", 20.0))
        ]
        observations = [
            {
                "timestamp": start + 0.5,
                "participant_name": "Andrew Brown",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": [f"UI_{index}"],
                "participant_tile_id": "ZOOM_TILE_1",
                "evidence_source": [
                    "meeting_video_display_name",
                    "zoom_gallery_active_speaker_border",
                ],
            }
            for index, start in ((1, 10.25), (2, 10.75), (3, 20.5))
        ]
        observations[1]["participant_name"] = "Andrew"
        observations[1]["timestamp"] = 10.75
        observations[2]["participant_name"] = "Andrew"
        observations[2]["timestamp"] = 20.5

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=candidates,
        )
        identified = identified_transcript(
            {
                "recording_id": "rec",
                "speaker_ids": ["SPEAKER_00"],
                "conversation": turns,
            },
            resolved,
        )

        self.assertEqual(
            [item["status"] for item in matches],
            ["VERIFIED", "VERIFIED"],
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["verification_method"],
            "repeated_timestamped_zoom_gallery_active_speaker_border",
        )
        self.assertEqual(
            identified["conversation"][0]["speaker_name"],
            "Andrew Brown",
        )

        observations_on_different_tiles = [
            {
                "timestamp": timestamp,
                "participant_name": name,
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": [evidence_id],
                "participant_tile_id": tile_id,
                "evidence_source": [
                    "meeting_video_display_name",
                    "zoom_gallery_active_speaker_border",
                ],
            }
            for timestamp, name, evidence_id, tile_id in (
                (10.5, "Andrew Brown", "UI_1", "ZOOM_TILE_1"),
                (20.5, "Andrew", "UI_2", "ZOOM_TILE_2"),
            )
        ]
        _, conflicting_candidates = match_turns_to_ui_speakers(
            turns,
            observations_on_different_tiles,
            0.0,
        )
        self.assertEqual(
            conflicting_candidates["SPEAKER_00"]["identity_status"],
            "UNKNOWN",
        )

    def test_repeated_zoom_gallery_borders_verify_speaker_name(self):
        turns = [
            {
                "turn_id": turn_id,
                "speaker_id": "SPEAKER_00",
                "start": start,
                "end": start + 2.0,
            }
            for turn_id, start in (("TURN_1", 10.0), ("TURN_2", 20.0))
        ]
        observations = [
            {
                "timestamp": start + 0.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": [f"UI_{index}"],
                "evidence_source": [
                    "meeting_video_display_name",
                    "zoom_gallery_active_speaker_border",
                ],
            }
            for index, (_, start) in enumerate(
                (("TURN_1", 10.0), ("TURN_2", 20.0)),
                start=1,
            )
        ]

        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=candidates,
        )
        identified = identified_transcript(
            {
                "recording_id": "rec",
                "speaker_ids": ["SPEAKER_00"],
                "conversation": turns,
            },
            resolved,
        )

        self.assertEqual([item["status"] for item in matches], ["VERIFIED", "VERIFIED"])
        self.assertEqual(
            candidates["SPEAKER_00"]["verification_method"],
            "repeated_timestamped_zoom_gallery_active_speaker_border",
        )
        self.assertEqual(
            identified["conversation"][0]["speaker_name"],
            "Alex",
        )

    def test_multiple_active_indicators_keep_turn_ambiguous(self):
        matches, _ = match_turns_to_ui_speakers(
            [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 10.0,
                "end": 12.0,
            }],
            [{
                "timestamp": 10.5,
                "participant_name": None,
                "status": "AMBIGUOUS",
                "active_speaker_indicator_ambiguous": True,
                "evidence_ids": ["ACTIVE_1", "ACTIVE_2"],
            }],
            0.0,
        )

        self.assertEqual(matches[0]["status"], "AMBIGUOUS")
        self.assertIsNone(matches[0]["participant_name"])

    def test_one_weak_ocr_candidate_cannot_verify_a_global_identity(self):
        turn = {
            "turn_id": "TURN_1",
            "speaker_id": "SPEAKER_00",
            "start": 10.0,
            "end": 12.0,
        }
        single_observation = [{
            "timestamp": 10.5,
            "participant_name": "th",
            "status": "CANDIDATE",
            "active_speaker_indicator_verified": True,
            "evidence_ids": ["UI_1"],
        }]
        matches, speakers = match_turns_to_ui_speakers(
            [turn],
            single_observation,
            0.0,
        )
        self.assertEqual(matches[0]["status"], "VERIFIED")
        self.assertEqual(speakers["SPEAKER_00"]["identity_status"], "UNVERIFIED")
        self.assertEqual(speakers["SPEAKER_00"]["candidate_name"], "th")
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=speakers,
        )
        self.assertEqual(
            resolved["speakers"]["SPEAKER_00"]["identity_status"],
            "UNVERIFIED",
        )
        self.assertIsNone(
            resolved["speakers"]["SPEAKER_00"]["participant_name"]
        )

        conflicting_observations = [
            {
                "timestamp": 10.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["UI_1"],
            },
            {
                "timestamp": 11.5,
                "participant_name": "Jordan",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["UI_2"],
            },
        ]
        matches, candidates = match_turns_to_ui_speakers(
            [turn],
            conflicting_observations,
            0.0,
        )
        self.assertEqual(matches[0]["status"], "AMBIGUOUS")
        self.assertIsNone(matches[0]["participant_name"])
        self.assertEqual(candidates, {})
        resolved = resolve_identities(
            "rec",
            ["SPEAKER_00"],
            [],
            {},
            speaker_ui_candidates=candidates,
        )
        self.assertEqual(
            resolved["speakers"]["SPEAKER_00"]["identity_status"],
            "UNKNOWN",
        )

    def test_conflicting_names_across_speaking_turns_remain_unknown(self):
        turns = [
            {
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 10.0,
                "end": 12.0,
            },
            {
                "turn_id": "TURN_2",
                "speaker_id": "SPEAKER_00",
                "start": 20.0,
                "end": 22.0,
            },
        ]
        observations = [
            {
                "timestamp": 10.5,
                "participant_name": "Alex",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["UI_1"],
            },
            {
                "timestamp": 20.5,
                "participant_name": "Jordan",
                "status": "CANDIDATE",
                "active_speaker_indicator_verified": True,
                "evidence_ids": ["UI_2"],
            },
        ]
        matches, candidates = match_turns_to_ui_speakers(
            turns,
            observations,
            0.0,
        )
        self.assertEqual(
            [item["status"] for item in matches],
            ["VERIFIED", "VERIFIED"],
        )
        self.assertEqual(
            candidates["SPEAKER_00"]["identity_status"],
            "UNKNOWN",
        )
        self.assertIsNone(candidates["SPEAKER_00"]["candidate_name"])

    def test_turn_without_candidate_tile_is_unknown(self):
        matches, speakers = match_turns_to_ui_speakers(
            [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 10.0,
                "end": 12.0,
            }],
            [],
            0.0,
        )
        self.assertEqual(matches[0]["status"], "UNKNOWN")
        self.assertEqual(speakers, {})

    def test_ambiguous_turn_suppresses_global_verified_name(self):
        transcript = {
            "conversation": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 10.0,
                "end": 12.0,
                "words": [],
            }],
        }
        output = identified_transcript(
            transcript,
            {
                "speakers": {
                    "SPEAKER_00": {
                        "identity_status": "VERIFIED",
                        "participant_name": "Alex",
                        "evidence_ids": ["UI_1"],
                    }
                }
            },
            {
                "TURN_1": {
                    "status": "AMBIGUOUS",
                    "evidence_ids": ["UI_2", "UI_3"],
                }
            },
        )
        turn = output["conversation"][0]
        self.assertEqual(turn["identity_status"], "UNKNOWN")
        self.assertIsNone(turn["speaker_name"])


class DeviceTests(unittest.TestCase):
    def test_cuda_unavailable_selects_cpu(self):
        fake_torch = SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cuda=None),
            cuda=SimpleNamespace(is_available=lambda: False),
        )
        report = inspect_torch_device(fake_torch)
        self.assertEqual(report.selected_torch_device, "cpu")
        self.assertFalse(report.cuda_test_passed)

    def test_cuda_inference_failure_retries_cpu(self):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                empty_cache=lambda: None,
                synchronize=lambda *_: None,
            )
        )
        report = DeviceReport(
            True, "test", "12.8", True, True, "cuda:0",
            "GTX test", 1024, 512, None,
        )
        calls = []

        def operation(device):
            calls.append(device)
            if device == "cuda:0":
                raise RuntimeError("CUDA out of memory")
            return "cpu-result"

        with patch.dict("sys.modules", {"torch": fake_torch}):
            result, device = run_with_torch_fallback(operation, report)
        self.assertEqual((result, device), ("cpu-result", "cpu"))
        self.assertEqual(calls, ["cuda:0", "cpu"])

    def test_cpu_failure_is_not_silently_swallowed(self):
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                empty_cache=lambda: None,
                synchronize=lambda *_: None,
            )
        )
        report = DeviceReport(
            True, "test", "12.8", True, True, "cuda:0",
            "GTX test", 1024, 512, None,
        )
        with (
            patch.dict("sys.modules", {"torch": fake_torch}),
            self.assertRaisesRegex(RuntimeError, "failed on CUDA and CPU"),
        ):
            run_with_torch_fallback(
                lambda device: (_ for _ in ()).throw(RuntimeError(device)),
                report,
            )

    def test_device_policy_reports_cpu_cv_and_independent_ollama(self):
        report = component_device_report("cuda:0")
        self.assertEqual(report["optional_pytorch_models"], "cuda:0")
        self.assertEqual(report["opencv_face_detection"], "cpu")
        self.assertEqual(report["tesseract_ocr"], "cpu")
        self.assertEqual(
            report["ollama"],
            "independent local service configuration",
        )


class PipelineArtifactTests(unittest.TestCase):
    def test_pipeline_writes_sidecars_and_preserves_canonical_hash(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from speaker_identification import pipeline

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "original.mp4"
            video_path.write_bytes(b"test-video-placeholder")
            transcript_path = root / "transcripts" / "diarized_transcript.json"
            transcript_path.parent.mkdir(parents=True)
            source = {
                "recording_id": "rec",
                "speaker_ids": ["SPEAKER_00"],
                "conversation": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 1.0,
                    "end": 2.0,
                    "text": "original words",
                    "overlap": False,
                    "source_chunks": ["chunk_1"],
                    "words": [{"text": "original", "start": 1.0, "end": 1.5}],
                }],
            }
            transcript_path.write_text(json.dumps(source), encoding="utf-8")
            original_hash = transcript_sha256(transcript_path)
            timing = MediaTiming(
                str(video_path),
                "test",
                StreamTiming("audio", 0.0, 3.0, "1/16000"),
                StreamTiming("video", 0.0, 3.0, "1/90000", 1920, 1080, 30),
                0.0,
                0.0,
                True,
                None,
            )
            device_report = DeviceReport(
                True, "test", "12.8", False, False, "cpu",
                None, None, None, "test CPU",
            )
            progress_output = StringIO()
            with (
                redirect_stdout(progress_output),
                patch.object(pipeline, "probe_media", return_value=timing),
                patch.object(
                    pipeline,
                    "iter_extract_frames",
                    return_value=[{
                        "timestamp": 1.25,
                        "frame": np.zeros((8, 16, 3), dtype=np.uint8),
                    }],
                ),
                patch.object(
                    pipeline,
                    "ParticipantDetector",
                    side_effect=FileNotFoundError("test model missing"),
                ),
                patch.object(
                    pipeline,
                    "ParticipantOCR",
                    side_effect=FileNotFoundError("test OCR missing"),
                ),
                patch.object(
                    pipeline,
                    "inspect_torch_device",
                    return_value=device_report,
                ),
            ):
                result = pipeline.run_identity_pipeline(
                    "rec",
                    video_path,
                    transcript_path,
                    maximum_turns=1,
                )

            self.assertIn("[IDENTITY][PLAN]", progress_output.getvalue())
            self.assertIn("[IDENTITY][PROGRESS]", progress_output.getvalue())
            self.assertRegex(
                progress_output.getvalue(),
                r"\[IDENTITY\]\[PROGRESS\] \d+%",
            )
            self.assertIn("[IDENTITY][POST]", progress_output.getvalue())
            self.assertEqual(transcript_sha256(transcript_path), original_hash)
            self.assertEqual(result["identity_status_counts"]["UNKNOWN"], 1)
            self.assertTrue(Path(result["speaker_map_path"]).is_file())
            self.assertTrue(Path(result["identity_evidence_path"]).is_file())
            evidence = json.loads(
                Path(result["identity_evidence_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                evidence["frame_observations"],
                [{
                    "timestamp": 1.25,
                    "requested_timestamp": 1.25,
                    "frame_width": 16,
                    "frame_height": 8,
                    "faces_detected": 0,
                    "face_detector_available": False,
                }],
            )
            identified = json.loads(
                Path(result["identified_transcript_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(
                identified["conversation"][0]["words"],
                source["conversation"][0]["words"],
            )
            self.assertEqual(
                identified["conversation"][0]["speaker_identity"]["identity_status"],
                "UNKNOWN",
            )

            confirmation_dir = root / "speaker_identification"
            confirmation_dir.mkdir(exist_ok=True)
            (confirmation_dir / "identity_confirmations.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "recording_id": "rec",
                    "confirmations": [{
                        "speaker_id": "SPEAKER_00",
                        "participant_name": "Alex Example",
                        "evidence_turn_ids": ["TURN_1"],
                    }],
                }),
                encoding="utf-8",
            )
            with (
                patch.object(pipeline, "probe_media", return_value=timing),
                patch.object(pipeline, "iter_extract_frames", return_value=[]),
                patch.object(
                    pipeline,
                    "ParticipantDetector",
                    side_effect=FileNotFoundError("test model missing"),
                ),
                patch.object(
                    pipeline,
                    "ParticipantOCR",
                    side_effect=FileNotFoundError("test OCR missing"),
                ),
                patch.object(
                    pipeline,
                    "inspect_torch_device",
                    return_value=device_report,
                ),
            ):
                confirmed_result = pipeline.run_identity_pipeline(
                    "rec",
                    video_path,
                    transcript_path,
                    maximum_turns=1,
                )

            self.assertEqual(
                confirmed_result["identity_status_counts"]["VERIFIED"],
                1,
            )
            confirmed_transcript = json.loads(
                Path(confirmed_result["identified_transcript_path"]).read_text(
                    encoding="utf-8"
                )
            )
            confirmed_turn = confirmed_transcript["conversation"][0]
            self.assertEqual(confirmed_turn["speaker_name"], "Alex Example")
            self.assertEqual(confirmed_turn["identity_status"], "VERIFIED")
            self.assertEqual(transcript_sha256(transcript_path), original_hash)

    def test_searchable_passages_embed_only_verified_speaker_names(self):
        import auto_main

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            transcript_path = root / "diarized_transcript.json"
            transcript_path.write_text(
                json.dumps({
                    "conversation": [
                        {
                            "turn_id": "TURN_1",
                            "speaker_id": "SPEAKER_00",
                            "start": 1,
                            "end": 2,
                            "text": "Progress is on track.",
                        },
                        {
                            "turn_id": "TURN_2",
                            "speaker_id": "SPEAKER_01",
                            "start": 2,
                            "end": 3,
                            "text": "We will follow up.",
                        },
                    ],
                }),
                encoding="utf-8",
            )
            source_hash = transcript_sha256(transcript_path)
            speaker_map_path = root / "speaker_map.json"
            speaker_map_path.write_text(
                json.dumps({
                    "source_transcript_sha256": source_hash,
                    "speakers": {
                        "SPEAKER_00": {
                            "identity_status": "VERIFIED",
                            "participant_name": "Alex Example",
                            "verification_method": "human_confirmation",
                        },
                        "SPEAKER_01": {
                            "identity_status": "UNVERIFIED",
                            "candidate_name": "Unverified Candidate",
                        },
                    },
                }),
                encoding="utf-8",
            )

            output_path = auto_main.build_searchable_passages(
                transcript_path,
                root / "searchable_passages.json",
                "rec",
                "Meeting",
                speaker_map_path=speaker_map_path,
                speaker_map_source_hash=source_hash,
            )
            passages = json.loads(
                output_path.read_text(encoding="utf-8")
            )["passages"]
            with (
                patch.object(
                    auto_main.torch.cuda,
                    "is_available",
                    return_value=False,
                ),
                patch.object(auto_main, "SentenceTransformer") as model_class,
            ):
                model_class.return_value.encode.return_value = np.ones(
                    (len(passages), 3),
                    dtype=np.float32,
                )
                auto_main.vectorize_searchable_passages(
                    output_path,
                    root / "embeddings",
                    "rec",
                )

            encoded_texts = model_class.return_value.encode.call_args.args[0]

        self.assertIn(
            "SPEAKER_00 (Alex Example): Progress is on track.",
            passages[0]["text"],
        )
        self.assertIn("SPEAKER_01: We will follow up.", passages[0]["text"])
        self.assertNotIn("Unverified Candidate", passages[0]["text"])
        self.assertEqual(encoded_texts, [passage["text"] for passage in passages])

    def test_embedding_name_loader_rejects_legacy_single_turn_ui_verification(self):
        import auto_main

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            transcript_path = root / "diarized_transcript.json"
            transcript_path.write_text('{"conversation": []}', encoding="utf-8")
            source_hash = transcript_sha256(transcript_path)
            speaker_map_path = root / "speaker_map.json"
            speaker_map_path.write_text(
                json.dumps({
                    "source_transcript_sha256": source_hash,
                    "speakers": {
                        "SPEAKER_00": {
                            "identity_status": "VERIFIED",
                            "participant_name": "Legacy UI Name",
                            "verification_method": (
                                "repeated_timestamped_zoho_active_speaker_indicator"
                            ),
                            "active_speaker_indicator_validated": True,
                            "verified_turn_ids": ["TURN_0001"],
                        },
                    },
                }),
                encoding="utf-8",
            )

            names = auto_main._load_verified_speaker_names(
                speaker_map_path,
                {"SPEAKER_00"},
                source_hash,
            )

        self.assertEqual(names, {})

    def test_optional_pipeline_failure_is_isolated_from_ingestion(self):
        import auto_main

        with patch(
            "speaker_identification.pipeline.run_identity_pipeline",
            side_effect=RuntimeError("test identity failure"),
        ):
            result = auto_main.run_optional_identity_processing(
                "rec",
                Path("original.mp4"),
                Path("diarized_transcript.json"),
            )
        self.assertEqual(result["status"], "failed")
        self.assertIn("test identity failure", result["error"])

    def test_ingestion_cleanup_keeps_source_video_for_reprocessing(self):
        import auto_main

        with tempfile.TemporaryDirectory() as temp_dir:
            process_dir = Path(temp_dir)
            source_video = process_dir / "original.mp4"
            audio = process_dir / "audio.wav"
            source_video.write_bytes(b"source")
            audio.write_bytes(b"temporary")
            auto_main.delete_raw_video_files(process_dir)
            self.assertTrue(source_video.is_file())
            self.assertFalse(audio.exists())


if __name__ == "__main__":
    unittest.main()
