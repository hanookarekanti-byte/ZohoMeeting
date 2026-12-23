import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from diarization.run_webcam_off_names import (
    apply_voice_identity,
    apply_voice_profile_matching_only,
    build_named_segments,
)
from diarization.voice_identity import (
    VoiceProfileStore,
    collect_speech_intervals,
    compute_speaker_embeddings,
    _find_cached_embedding_checkpoint,
)


class VoiceProfileStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.profile_path = Path(self.temporary_directory.name) / "profiles.json"

    def make_store(self, path=None, **kwargs):
        return VoiceProfileStore(path=path or self.profile_path, **kwargs)

    def test_persists_verified_profile_and_matches_returning_voice(self):
        store = self.make_store()
        store.enroll_verified(
            "Alice Example",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )

        reloaded = self.make_store()
        result = reloaded.match([0.98, 0.2])

        self.assertEqual(result.status, "matched")
        self.assertEqual(result.speaker_name, "Alice Example")
        self.assertTrue(self.profile_path.is_file())
        self.assertNotIn("audio", self.profile_path.read_text(encoding="utf-8"))

    def test_matching_only_uses_verified_profile_without_creating_profiles(self):
        store = self.make_store()
        store.enroll_verified(
            "Alice Example",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )
        before = self.profile_path.read_text(encoding="utf-8")
        diarization = {
            "turns": [
                {
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 2.0,
                    "text": "hello",
                    "overlap": False,
                },
            ],
        }
        segments = [{
            "speaker_name": "Unknown",
            "candidate_evidence": [{
                "name": "Bob Example",
                "mic_on": True,
                "camera_on": False,
                "validated": True,
            }],
        }]
        evidence = {
            "speakers": {
                "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
            },
        }

        apply_voice_profile_matching_only(
            segments,
            evidence,
            diarization,
            {"SPEAKER_00": [1.0, 0.0]},
            store,
        )

        self.assertEqual(segments[0]["speaker_name"], "Alice Example")
        self.assertEqual(
            segments[0]["identity_status"],
            "matched_persistent_voice_profile",
        )
        self.assertEqual(
            self.profile_path.read_text(encoding="utf-8"),
            before,
        )

    def test_matching_only_does_not_create_a_provisional_profile(self):
        store = self.make_store()
        diarization = {
            "turns": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "hello",
                "overlap": False,
            }],
        }
        segments = [{"speaker_name": "Unknown"}]
        evidence = {
            "speakers": {
                "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
            },
        }

        apply_voice_profile_matching_only(
            segments,
            evidence,
            diarization,
            {"SPEAKER_00": [1.0, 0.0]},
            store,
        )

        self.assertEqual(segments[0]["speaker_name"], "Unknown")
        self.assertFalse(self.profile_path.exists())

    def test_matching_only_ignores_provisional_profiles(self):
        store = self.make_store()
        store.enroll_verified(
            "Alice Example",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )
        store.enroll_provisional("Unconfirmed_test_SPEAKER_00", [0.98, 0.2])
        before = self.profile_path.read_text(encoding="utf-8")
        diarization = {
            "turns": [{
                "turn_id": "TURN_1",
                "speaker_id": "SPEAKER_00",
                "start": 0.0,
                "end": 2.0,
                "text": "hello",
                "overlap": False,
            }],
        }
        segments = [{"speaker_name": "Unknown"}]
        evidence = {"speakers": {"SPEAKER_00": {"speaker_name": None}}}

        apply_voice_profile_matching_only(
            segments,
            evidence,
            diarization,
            {"SPEAKER_00": [0.98, 0.2]},
            store,
        )

        self.assertEqual(segments[0]["speaker_name"], "Alice Example")
        self.assertEqual(
            self.profile_path.read_text(encoding="utf-8"),
            before,
        )

    def test_loads_existing_schema_one_named_profiles(self):
        self.profile_path.write_text(
            json.dumps({
                "schema_version": 1,
                "model_id": "pyannote/speaker-diarization-community-1:embedding",
                "profiles": [{
                    "speaker_name": "Alice Example",
                    "embedding": [1.0, 0.0],
                    "observations": 1,
                    "enrollment_source": "verified_camera_match",
                }],
            }),
            encoding="utf-8",
        )

        result = self.make_store().match([1.0, 0.0])

        self.assertEqual(result.status, "matched")
        self.assertEqual(result.speaker_name, "Alice Example")

    def test_persists_and_matches_provisional_voice_without_naming_it(self):
        store = self.make_store()
        store.enroll_provisional("Unconfirmed_meeting_SPEAKER_00", [1.0, 0.0])

        reloaded = self.make_store()
        result = reloaded.match([0.98, 0.2])

        self.assertEqual(result.status, "matched_provisional")
        self.assertIsNone(result.speaker_name)
        self.assertEqual(
            result.provisional_id,
            "Unconfirmed_meeting_SPEAKER_00",
        )

    def test_promotes_provisional_voice_only_with_verified_identity(self):
        store = self.make_store()
        store.enroll_provisional("Unconfirmed_meeting_SPEAKER_00", [1.0, 0.0])
        store.promote_provisional(
            "Unconfirmed_meeting_SPEAKER_00",
            "Alice Example",
            [0.99, 0.1],
            source="verified_visual_match",
            confidence=0.95,
        )

        reloaded = self.make_store()
        result = reloaded.match([0.98, 0.2])

        self.assertEqual(result.status, "matched")
        self.assertEqual(result.speaker_name, "Alice Example")
        saved = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["provisional_profiles"], [])

    def test_rejects_enrollment_without_verified_camera_evidence(self):
        store = self.make_store()

        with self.assertRaisesRegex(ValueError, "verified meeting evidence"):
            store.enroll_verified(
                "Unknown",
                [1.0, 0.0],
                source="unique_mic_on_during_speech",
                confidence=0.99,
            )
        with self.assertRaisesRegex(ValueError, "verified meeting evidence"):
            store.enroll_verified(
                "Alice",
                [1.0, 0.0],
                source="verified_unique_mic",
                confidence=0.99,
            )
        with self.assertRaisesRegex(ValueError, "at least 0.90"):
            store.enroll_verified(
                "Alice",
                [1.0, 0.0],
                source="verified_camera_match",
                confidence=0.89,
            )
        with self.assertRaisesRegex(ValueError, "Unresolved tile"):
            store.enroll_verified(
                "Tile_1_2",
                [1.0, 0.0],
                source="verified_camera_match",
                confidence=0.99,
            )

    def test_refuses_ambiguous_and_low_similarity_matches(self):
        store = self.make_store(match_threshold=0.8, match_margin=0.08)
        store.enroll_verified(
            "Alice",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )
        store.enroll_verified(
            "Bob",
            [0.99, 0.1],
            source="verified_camera_match",
            confidence=0.9,
        )

        ambiguous = store.match([1.0, 0.0])
        self.assertEqual(ambiguous.status, "ambiguous")
        self.assertIsNone(ambiguous.speaker_name)

        other_store = self.make_store(
            path=Path(self.temporary_directory.name) / "other.json",
            match_threshold=0.8,
        )
        other_store.enroll_verified(
            "Alice",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )
        self.assertEqual(other_store.match([0.0, 1.0]).status, "below_threshold")

    def test_rejects_model_mismatch_and_invalid_profile_dimensions(self):
        store = self.make_store(model_id="model-a")
        store.enroll_verified(
            "Alice",
            [1.0, 0.0],
            source="verified_camera_match",
            confidence=0.9,
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.make_store(model_id="model-b")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            store.match([1.0, 0.0, 0.0])

    def test_finds_cached_pyannote_embedding_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = (
                Path(temporary_directory)
                / "hub"
                / "models--pyannote--speaker-diarization-community-1"
                / "snapshots"
                / "revision"
                / "embedding"
                / "pytorch_model.bin"
            )
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
            with patch.dict(
                "os.environ",
                {"HF_HOME": temporary_directory, "HF_HUB_CACHE": ""},
            ):
                self.assertEqual(
                    _find_cached_embedding_checkpoint(),
                    checkpoint,
                )


class VoiceIdentityIntegrationTests(unittest.TestCase):
    def test_speech_intervals_obey_processed_windows_and_skip_overlap(self):
        diarization = {
            "turns": [
                {
                    "speaker_id": "SPEAKER_00",
                    "words": [{"start": 0.5, "end": 2.0}],
                },
                {
                    "speaker_id": "SPEAKER_01",
                    "overlap": True,
                    "words": [{"start": 1.0, "end": 1.8}],
                },
            ],
        }

        result = collect_speech_intervals(
            diarization,
            [{"start_seconds": 1.0, "end_seconds": 1.5}],
        )

        self.assertEqual(result, {"SPEAKER_00": [(1.0, 1.5)]})

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
    def test_extracts_only_timed_speech_and_embeds_with_injected_model(self):
        class FakeEmbedder:
            sample_rate = 16000

            def __call__(self, waveform):
                return [[1.0, 0.0]]

        with tempfile.TemporaryDirectory() as temporary_directory:
            audio_path = Path(temporary_directory) / "meeting.wav"
            samples = (b"\x00\x04") * (5 * 16000)
            with wave.open(str(audio_path), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(16000)
                audio_file.writeframes(samples)

            embeddings, evidence = compute_speaker_embeddings(
                audio_path,
                {
                    "turns": [{
                        "speaker_id": "SPEAKER_00",
                        "words": [{"start": 0.25, "end": 4.75}],
                    }],
                },
                windows=[
                    {"start_seconds": 0.0, "end_seconds": 2.0},
                    {"start_seconds": 3.0, "end_seconds": 5.0},
                ],
                embedder=FakeEmbedder(),
            )

        self.assertEqual(embeddings["SPEAKER_00"], [1.0, 0.0])
        self.assertEqual(evidence["SPEAKER_00"]["status"], "embedded")
        self.assertEqual(evidence["SPEAKER_00"]["embedding_chunks"], 1)
        self.assertEqual(evidence["SPEAKER_00"]["speech_seconds"], 3.5)

    def test_persistent_voice_match_names_an_unknown_camera_off_turn(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            store.enroll_verified(
                "Alice",
                [1.0, 0.0],
                source="verified_camera_match",
                confidence=0.9,
            )
            diarization = {
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments = [{"speaker_name": "Unknown"}]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
                },
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": None,
                    "method": None,
                    "speaker_name": "Unknown",
                }],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {
                    "status": "embedded",
                    "speech_seconds": 4.0,
                    "embedding_chunks": 1,
                }},
                store,
            )

            self.assertEqual(segments[0]["speaker_name"], "Alice")
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["status"],
                "MATCHED_PERSISTENT_VOICE_PROFILE",
            )

    def test_provisional_voice_profiles_do_not_cross_recording_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            store.enroll_provisional("Unconfirmed_previous_SPEAKER_00", [1.0, 0.0])
            diarization = {
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments = [{"speaker_name": "Unknown"}]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
                },
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": None,
                    "method": None,
                    "speaker_name": "Unknown",
                }],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {
                    "status": "embedded",
                    "speech_seconds": 4.0,
                    "embedding_chunks": 1,
                }},
                store,
            )

            self.assertEqual(segments[0]["speaker_name"], "Unknown")
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"][
                    "provisional_id"
                ],
                "Unconfirmed_meeting_SPEAKER_00",
            )

    def test_webcam_off_mic_candidate_cannot_promote_provisional_profile(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            store.enroll_provisional("Unconfirmed_previous_SPEAKER_00", [1.0, 0.0])
            diarization = {
                "recording_id": "meeting-current",
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "start": 0.0,
                    "end": 4.0,
                    "text": "spoken words",
                    "overlap": False,
                    "words": [{"start": 0.0, "end": 4.0, "text": "spoken words"}],
                }],
            }
            segments = [{"speaker_name": "Unknown"}]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
                },
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": "Alice Example",
                    "method": "unique_mic_on_during_speech",
                    "verified_mic_name": "Alice Example",
                    "verified_mic_support_seconds": 4.0,
                    "speech_seconds": 4.0,
                }],
            }
            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {
                    "status": "embedded",
                    "speech_seconds": 4.0,
                    "embedding_chunks": 1,
                }},
                store,
            )

            self.assertEqual(segments[0]["speaker_name"], "Unknown")
            saved = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["profiles"], [])
            self.assertEqual(len(saved["provisional_profiles"]), 2)

    def test_explicit_user_confirmation_enrolls_and_propagates_within_run(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "turns": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "overlap": False,
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_00",
                        "overlap": False,
                    },
                ],
            }
            segments = [
                {"speaker_name": "Alice"},
                {"speaker_name": "Unknown"},
            ]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {
                        "speaker_name": "Alice",
                        "status": "SINGLE_TURN_EVIDENCE",
                    },
                },
                "turns": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "candidate_name": "Alice",
                        "method": "camera_on_talknet_ranked",
                        "visual_evidence": {
                            "confident": True,
                            "speech_coverage": 0.9,
                            "overlap_seconds": 3.2,
                            "dominance_ratio": None,
                        },
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_00",
                        "candidate_name": None,
                        "method": None,
                        "speaker_name": "Unknown",
                    },
                ],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {
                    "status": "embedded",
                    "speech_seconds": 5.0,
                    "embedding_chunks": 1,
                }},
                store,
                {"SPEAKER_00": "Alice"},
            )

            self.assertEqual(
                [segment["speaker_name"] for segment in segments],
                ["Alice", "Alice"],
            )
            self.assertTrue(store.path.is_file())
            self.assertEqual(store.match([1.0, 0.0]).speaker_name, "Alice")

    def test_live_camera_mic_alone_is_not_named_or_enrolled(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "recording_id": "meeting-123",
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments, evidence = build_named_segments(
                {
                    "turns": [{
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 0.0,
                        "end": 4.0,
                        "text": "spoken words",
                        "overlap": False,
                        "words": [{
                            "start": 0.0,
                            "end": 4.0,
                            "text": "spoken words",
                        }],
                    }],
                },
                {
                    "tiles": {
                        "Alice": [{
                            "start": 0.0,
                            "end": 4.0,
                            "mic_on": True,
                            "camera_on": True,
                            "highlight_border": False,
                            "validated": True,
                            "name_unresolved": False,
                            "confidence": 0.95,
                        }],
                        "Bob": [{
                            "start": 0.0,
                            "end": 4.0,
                            "mic_on": False,
                            "camera_on": True,
                            "highlight_border": False,
                            "validated": True,
                            "name_unresolved": False,
                            "confidence": 0.95,
                        }],
                    },
                },
            )

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {"status": "embedded", "speech_seconds": 4.0}},
                store,
            )

            self.assertEqual(segments[0]["speaker_name"], "Unknown")
            self.assertTrue(store.path.is_file())
            saved = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["profiles"], [])
            self.assertEqual(len(saved["provisional_profiles"]), 1)
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"]["status"],
                "no_profiles",
            )
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"][
                    "provisional_id"
                ],
                saved["provisional_profiles"][0]["provisional_id"],
            )

    def test_unique_mic_without_live_camera_remains_an_unconfirmed_candidate(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments, evidence = build_named_segments(
                {
                    "turns": [{
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 0.0,
                        "end": 4.0,
                        "text": "spoken words",
                        "overlap": False,
                        "words": [{
                            "start": 0.0,
                            "end": 4.0,
                            "text": "spoken words",
                        }],
                    }],
                },
                {
                    "tiles": {
                        "Alice": [{
                            "start": 0.0,
                            "end": 4.0,
                            "mic_on": True,
                            "camera_on": False,
                            "camera_confidence": 0.95,
                            "camera_icon_score": 0.95,
                            "mic_icon_score": 0.1,
                            "highlight_border": False,
                            "validated": True,
                            "name_unresolved": False,
                            "confidence": 0.95,
                        }],
                    },
                },
            )

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {"status": "embedded", "speech_seconds": 4.0}},
                store,
            )

            self.assertEqual(segments[0]["speaker_name"], "Unknown")
            self.assertTrue(store.path.is_file())
            saved = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["profiles"], [])
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"]["status"],
                "no_profiles",
            )
            self.assertEqual(len(saved["provisional_profiles"]), 1)

    def test_confirmed_name_is_used_without_enough_speech_to_enroll(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments = [{"speaker_name": "Unknown"}]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
                },
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": None,
                    "method": None,
                    "speaker_name": "Unknown",
                }],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {},
                {
                    "SPEAKER_00": {
                        "status": "insufficient_speech",
                        "speech_seconds": 2.0,
                        "embedding_chunks": 0,
                    },
                },
                store,
                {"SPEAKER_00": "Alice"},
            )

            self.assertEqual(segments[0]["speaker_name"], "Alice")
            self.assertEqual(
                segments[0]["identity_status"],
                "user_confirmed_name_insufficient_voice",
            )
            self.assertFalse(store.path.exists())

    def test_weak_unique_mic_is_unresolved_and_stores_only_provisional_voice(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "recording_id": "meeting-123",
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "overlap": False,
                }],
            }
            segments, evidence = build_named_segments(
                {
                    "recording_id": "meeting-123",
                    "turns": [{
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "start": 0.0,
                        "end": 4.0,
                        "text": "spoken words",
                        "overlap": False,
                        "words": [{
                            "start": 0.0,
                            "end": 4.0,
                            "text": "spoken words",
                        }],
                    }],
                },
                {
                    "tiles": {
                        "Alice": [{
                            "start": 0.0,
                            "end": 4.0,
                            "mic_on": True,
                            "camera_on": False,
                            "highlight_border": False,
                            "validated": True,
                            "name_unresolved": False,
                            "confidence": 0.8,
                        }],
                    },
                },
            )

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {
                    "status": "embedded",
                    "speech_seconds": 4.0,
                    "embedding_chunks": 1,
                }},
                store,
            )

            self.assertEqual(
                segments[0]["speaker_name"],
                "Unknown",
            )
            self.assertEqual(segments[0]["identity_status"], "unconfirmed_voice")
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"][
                    "provisional_id"
                ],
                "Unconfirmed_meeting_123_SPEAKER_00",
            )
            self.assertTrue(store.path.is_file())
            saved = json.loads(store.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["profiles"], [])
            self.assertEqual(
                saved["provisional_profiles"][0]["provisional_id"],
                "Unconfirmed_meeting_123_SPEAKER_00",
            )

    def test_unconfirmed_voice_preserves_per_turn_mic_candidates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            diarization = {
                "turns": [
                    {"turn_id": "TURN_1", "speaker_id": "SPEAKER_00"},
                    {"turn_id": "TURN_2", "speaker_id": "SPEAKER_00"},
                ],
            }
            segments = [
                {
                    "speaker_name": "Unknown",
                    "speaker_name_candidates": ["Jo"],
                    "candidate_source": "mic_unmuted_during_speech",
                },
                {
                    "speaker_name": "Unknown",
                    "speaker_name_candidates": ["Benjamin Piscoya"],
                    "candidate_source": "mic_unmuted_during_speech",
                },
            ]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None, "status": "UNKNOWN"},
                },
                "turns": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "candidate_name": "Jo",
                        "method": "active_highlight_border",
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_00",
                        "candidate_name": "Benjamin Piscoya",
                        "method": "active_highlight_border",
                    },
                ],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {},
                {"SPEAKER_00": {"status": "insufficient_speech"}},
                store,
            )

            self.assertEqual(
                [segment["speaker_name"] for segment in segments],
                ["Unknown", "Unknown"],
            )
            self.assertEqual(
                [segment["speaker_name_candidates"] for segment in segments],
                [["Jo"], ["Benjamin Piscoya"]],
            )

    def test_two_speakers_cannot_claim_one_profile_in_same_meeting(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            store.enroll_verified(
                "Alice",
                [1.0, 0.0],
                source="verified_visual_match",
                confidence=0.95,
            )
            diarization = {
                "turns": [
                    {"turn_id": "TURN_1", "speaker_id": "SPEAKER_00"},
                    {"turn_id": "TURN_2", "speaker_id": "SPEAKER_01"},
                ],
            }
            segments = [
                {"speaker_name": "Unknown"},
                {"speaker_name": "Unknown"},
            ]
            evidence = {
                "speakers": {
                    "SPEAKER_00": {"speaker_name": None},
                    "SPEAKER_01": {"speaker_name": None},
                },
                "turns": [
                    {
                        "turn_id": "TURN_1",
                        "speaker_id": "SPEAKER_00",
                        "candidate_name": None,
                    },
                    {
                        "turn_id": "TURN_2",
                        "speaker_id": "SPEAKER_01",
                        "candidate_name": None,
                    },
                ],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {
                    "SPEAKER_00": [1.0, 0.0],
                    "SPEAKER_01": [1.0, 0.0],
                },
                {
                    "SPEAKER_00": {"status": "embedded"},
                    "SPEAKER_01": {"status": "embedded"},
                },
                store,
            )

            self.assertEqual(
                [segment["speaker_name"] for segment in segments],
                ["Unknown", "Unknown"],
            )
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"]["status"],
                "profile_claimed_by_multiple_speakers",
            )
            self.assertEqual(
                evidence["speakers"]["SPEAKER_01"]["voice_identity"]["status"],
                "profile_claimed_by_multiple_speakers",
            )

    def test_existing_voice_profile_conflict_does_not_enroll_or_propagate(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = VoiceProfileStore(
                path=Path(temporary_directory) / "profiles.json",
            )
            store.enroll_verified(
                "Bob",
                [1.0, 0.0],
                source="verified_camera_match",
                confidence=0.9,
            )
            diarization = {
                "turns": [
                    {"turn_id": "TURN_1", "speaker_id": "SPEAKER_00"},
                    {"turn_id": "TURN_2", "speaker_id": "SPEAKER_00"},
                ],
            }
            segments = [
                {"speaker_name": "Alice"},
                {"speaker_name": "Unknown"},
            ]
            evidence = {
                "speakers": {"SPEAKER_00": {"speaker_name": "Alice"}},
                "turns": [{
                    "turn_id": "TURN_1",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": "Alice",
                    "method": "camera_on_talknet_ranked",
                    "visual_evidence": {
                        "confident": True,
                        "speech_coverage": 0.9,
                        "overlap_seconds": 3.2,
                        "dominance_ratio": None,
                    },
                }, {
                    "turn_id": "TURN_2",
                    "speaker_id": "SPEAKER_00",
                    "candidate_name": None,
                    "method": None,
                }],
            }

            apply_voice_identity(
                segments,
                evidence,
                diarization,
                {"SPEAKER_00": [1.0, 0.0]},
                {"SPEAKER_00": {"status": "embedded"}},
                store,
            )

            self.assertEqual(segments[1]["speaker_name"], "Unknown")
            self.assertEqual(
                evidence["speakers"]["SPEAKER_00"]["voice_identity"]["status"],
                "camera_voice_profile_conflict",
            )
