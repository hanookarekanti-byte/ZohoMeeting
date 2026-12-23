import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

import app
from speaker_identification import manual_identity_store as identity_store_module
from speaker_identification.manual_identity_store import (
    IdentityStorageError,
    IdentityValidationError,
    MappingVersionConflictError,
    ManualIdentityStore,
    SidecarCorruptError,
    compute_transcript_sha256,
)
from speaker_identification.identity_resolver import resolve_speaker_identity


class ManualIdentityStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "recordings"
        self.meeting_dir = self.root / "meeting-a"
        self.transcript_path = (
            self.meeting_dir / "transcripts" / "diarized_transcript.json"
        )
        self.meeting_dir.mkdir(parents=True)
        self.transcript_path.parent.mkdir()
        self.transcript_path.write_text(
            json.dumps(
                {
                    "recording_id": "prefixed-meeting-a",
                    "speaker_ids": ["SPEAKER_00", "SPEAKER_01"],
                    "conversation": [
                        {"turn_id": "TURN_0001", "speaker_id": "SPEAKER_00"},
                        {"turn_id": "TURN_0002", "speaker_id": "SPEAKER_00"},
                        {"turn_id": "TURN_0003", "speaker_id": "SPEAKER_01"},
                        {
                            "turn_id": "TURN_0004",
                            "speaker_id": "SPEAKER_UNKNOWN",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.other_meeting_dir = self.root / "meeting-b"
        self.other_transcript_path = (
            self.other_meeting_dir / "transcripts" / "diarized_transcript.json"
        )
        self.other_meeting_dir.mkdir(parents=True)
        self.other_transcript_path.parent.mkdir()
        shutil.copyfile(self.transcript_path, self.other_transcript_path)
        self.store = ManualIdentityStore(self.root)

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def verified(name, evidence_turn_ids):
        return {
            "participant_id": None,
            "participant_name": name,
            "status": "VERIFIED",
            "verification_method": "manual_audio_review",
            "evidence_turn_ids": evidence_turn_ids,
            "reviewer": "reviewer",
        }

    def set_speaker(self, speaker_id="SPEAKER_00", name="Alex", version=0):
        return self.store.set_speaker_mapping(
            "meeting-a",
            speaker_id,
            self.verified(name, ["TURN_0001"]),
            expected_mapping_version=version,
        )

    def test_create_empty_sidecar_is_hash_bound_and_saved(self):
        result = self.store.create_empty_sidecar("meeting-a")

        self.assertEqual(result["mapping_version"], 0)
        self.assertEqual(result["mapping_status"], "CURRENT")
        self.assertTrue(result["sidecar_exists"])
        self.assertEqual(
            result["transcript_sha256"],
            hashlib.sha256(self.transcript_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            compute_transcript_sha256(self.transcript_path),
            result["transcript_sha256"],
        )
        self.assertEqual(
            json.loads(
                (
                    self.meeting_dir
                    / "speaker_identification"
                    / "manual_speaker_map.json"
                ).read_text(encoding="utf-8")
            )["speaker_mappings"],
            {},
        )

    def test_mapping_round_trip_preserves_separate_speakers(self):
        self.set_speaker()
        self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_01",
            self.verified("Jamie", ["TURN_0003"]),
            expected_mapping_version=1,
        )

        loaded = self.store.get_sidecar("meeting-a")

        self.assertEqual(loaded["speaker_mappings"]["SPEAKER_00"]["participant_name"], "Alex")
        self.assertEqual(loaded["speaker_mappings"]["SPEAKER_01"]["participant_name"], "Jamie")
        self.assertEqual(loaded["mapping_version"], 2)

    def test_safe_save_records_changes_and_rejects_silent_removal(self):
        self.store.create_empty_sidecar("meeting-a")
        candidate = self.store.get_sidecar("meeting-a")
        candidate["speaker_mappings"]["SPEAKER_00"] = self.verified(
            "Alex", ["TURN_0001"]
        )
        saved = self.store.save_sidecar(
            "meeting-a",
            candidate,
            expected_mapping_version=0,
        )
        self.assertEqual(saved["mapping_version"], 1)
        self.assertEqual(saved["correction_history"][0]["action"], "set")

        candidate = self.store.get_sidecar("meeting-a")
        del candidate["speaker_mappings"]["SPEAKER_00"]
        with self.assertRaises(IdentityValidationError):
            self.store.save_sidecar(
                "meeting-a",
                candidate,
                expected_mapping_version=1,
            )
        self.assertIn(
            "SPEAKER_00",
            self.store.get_sidecar("meeting-a")["speaker_mappings"],
        )

    def test_unknown_unverified_and_verified_statuses_are_preserved(self):
        self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            {
                "status": "UNKNOWN",
                "participant_name": None,
                "participant_id": None,
                "evidence_turn_ids": [],
            },
            expected_mapping_version=0,
        )
        self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_01",
            {
                "status": "UNVERIFIED",
                "participant_name": "Jamie",
                "participant_id": "participant-2",
                "evidence_turn_ids": ["TURN_0003"],
            },
            expected_mapping_version=1,
        )

        unknown = self.store.resolve_identity(
            "meeting-a", "TURN_0001", "SPEAKER_00"
        )
        candidate = self.store.resolve_identity(
            "meeting-a", "TURN_0003", "SPEAKER_01"
        )
        self.assertEqual(unknown["verification_status"], "UNKNOWN")
        self.assertEqual(unknown["display_name"], "SPEAKER_00")
        self.assertFalse(unknown["identity_verified"])
        self.assertEqual(candidate["verification_status"], "UNVERIFIED")
        self.assertEqual(candidate["candidate_name"], "Jamie")
        self.assertEqual(candidate["display_name"], "SPEAKER_01")
        self.assertFalse(candidate["identity_verified"])
        self.set_speaker("SPEAKER_00", "Alex", version=2)
        verified = self.store.resolve_identity(
            "meeting-a", "TURN_0001", "SPEAKER_00"
        )
        self.assertEqual(verified["display_name"], "Alex")
        self.assertEqual(verified["verification_status"], "VERIFIED")
        self.assertTrue(verified["identity_verified"])

    def test_resolver_turn_override_and_meeting_isolation(self):
        self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            self.verified("Rohan", ["TURN_0001"]),
            expected_mapping_version=0,
        )
        self.store.set_speaker_mapping(
            "meeting-b",
            "SPEAKER_00",
            self.verified("Hanook", ["TURN_0001"]),
            expected_mapping_version=0,
        )
        self.store.set_turn_override(
            "meeting-a",
            "TURN_0002",
            {
                **self.verified("Preetha", ["TURN_0002"]),
                "reason": "Independent turn correction",
            },
            expected_mapping_version=1,
        )

        meeting_a = resolve_speaker_identity(
            self.root, "meeting-a", "SPEAKER_00", "TURN_0001"
        )
        meeting_a_turn = resolve_speaker_identity(
            self.root, "meeting-a", "SPEAKER_00", "TURN_0002"
        )
        meeting_b = resolve_speaker_identity(
            self.root, "meeting-b", "SPEAKER_00", "TURN_0001"
        )
        meeting_c = resolve_speaker_identity(
            self.root, "meeting-a", "SPEAKER_01", "TURN_0003"
        )

        self.assertEqual(meeting_a["participant_name"], "Rohan")
        self.assertEqual(meeting_a["identity_source"], "speaker_mapping")
        self.assertEqual(meeting_a_turn["participant_name"], "Preetha")
        self.assertEqual(meeting_a_turn["identity_source"], "turn_override")
        self.assertEqual(meeting_b["participant_name"], "Hanook")
        self.assertEqual(meeting_c["display_name"], "SPEAKER_01")
        self.assertEqual(meeting_c["identity_status"], "UNKNOWN")

    def test_unknown_turn_override_and_stale_sidecar_fail_safe(self):
        self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            self.verified("Rohan", ["TURN_0001"]),
            expected_mapping_version=0,
        )
        self.store.set_turn_override(
            "meeting-a",
            "TURN_0002",
            {
                "participant_id": None,
                "participant_name": None,
                "status": "UNKNOWN",
                "verification_method": "manual_audio_review",
                "evidence_turn_ids": ["TURN_0002"],
                "reviewer": "reviewer",
                "reason": "Unknown speaker",
            },
            expected_mapping_version=1,
        )
        unknown_turn = resolve_speaker_identity(
            self.root, "meeting-a", "SPEAKER_00", "TURN_0002"
        )
        self.assertEqual(unknown_turn["display_name"], "SPEAKER_00")
        self.assertEqual(unknown_turn["identity_status"], "UNKNOWN")
        self.assertIsNone(unknown_turn["identity_source"])

        transcript_path = self.meeting_dir / "transcripts" / "diarized_transcript.json"
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        data["stale_marker"] = True
        transcript_path.write_text(json.dumps(data), encoding="utf-8")
        stale = resolve_speaker_identity(
            self.root, "meeting-a", "SPEAKER_00", "TURN_0001"
        )
        self.assertEqual(stale["display_name"], "SPEAKER_00")
        self.assertEqual(stale["mapping_status"], "STALE")
        self.assertEqual(stale["identity_status"], "UNKNOWN")

    def test_missing_meeting_never_resolves_another_meeting(self):
        result = resolve_speaker_identity(
            self.root, "missing-meeting", "SPEAKER_00", "TURN_0001"
        )
        self.assertEqual(result["speaker_id"], "SPEAKER_00")
        self.assertEqual(result["display_name"], "SPEAKER_00")
        self.assertEqual(result["identity_status"], "UNKNOWN")
        self.assertEqual(result["mapping_status"], "UNAVAILABLE")

    def test_invalid_speaker_and_turn_ids_are_rejected(self):
        with self.assertRaises(IdentityValidationError):
            self.store.set_speaker_mapping(
                "meeting-a",
                "SPEAKER_MISSING",
                self.verified("Alex", ["TURN_0001"]),
                expected_mapping_version=0,
            )
        with self.assertRaises(IdentityValidationError):
            self.store.set_turn_override(
                "meeting-a",
                "TURN_MISSING",
                {
                    **self.verified("Alex", ["TURN_0001"]),
                    "reason": "Correction",
                },
                expected_mapping_version=0,
            )

    def test_invalid_status_and_empty_participant_name_are_rejected(self):
        for mapping in (
            {
                "status": "CONFIRMED",
                "participant_name": "Alex",
                "evidence_turn_ids": ["TURN_0001"],
            },
            {
                "status": "VERIFIED",
                "participant_name": "   ",
                "evidence_turn_ids": ["TURN_0001"],
            },
        ):
            with self.subTest(mapping=mapping):
                with self.assertRaises(IdentityValidationError):
                    self.store.set_speaker_mapping(
                        "meeting-a",
                        "SPEAKER_00",
                        mapping,
                        expected_mapping_version=0,
                    )

    def test_unknown_speaker_only_allows_an_individual_turn_override(self):
        with self.assertRaises(IdentityValidationError):
            self.store.set_speaker_mapping(
                "meeting-a",
                "SPEAKER_UNKNOWN",
                self.verified("Alex", ["TURN_0004"]),
                expected_mapping_version=0,
            )

        result = self.store.set_turn_override(
            "meeting-a",
            "TURN_0004",
            {
                **self.verified("Alex", ["TURN_0004"]),
                "reason": "Individually reviewed turn",
            },
            expected_mapping_version=0,
        )
        self.assertEqual(result["turn_overrides"]["TURN_0004"]["status"], "VERIFIED")

    def test_verified_turn_override_wins_without_propagating(self):
        self.set_speaker(name="Global")
        self.store.set_turn_override(
            "meeting-a",
            "TURN_0002",
            {
                **self.verified("Correction", ["TURN_0002"]),
                "reason": "Individual turn correction",
            },
            expected_mapping_version=1,
        )

        self.assertEqual(
            self.store.resolve_identity(
                "meeting-a", "TURN_0001", "SPEAKER_00"
            )["display_name"],
            "Global",
        )
        self.assertEqual(
            self.store.resolve_identity(
                "meeting-a", "TURN_0002", "SPEAKER_00"
            )["display_name"],
            "Correction",
        )

    def test_correction_retains_prior_value_in_history(self):
        self.set_speaker(name="Alex")
        result = self.store.set_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            self.verified("Taylor", ["TURN_0001"]),
            expected_mapping_version=1,
        )

        self.assertEqual(
            result["correction_history"][1]["previous"]["participant_name"],
            "Alex",
        )
        self.assertEqual(
            result["correction_history"][1]["current"]["participant_name"],
            "Taylor",
        )

    def test_remove_requires_confirmation_and_preserves_audit_history(self):
        self.set_speaker()
        with self.assertRaises(IdentityValidationError):
            self.store.remove_speaker_mapping(
                "meeting-a",
                "SPEAKER_00",
                expected_mapping_version=1,
                confirm=False,
                reason="Correction",
            )

        result = self.store.remove_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            expected_mapping_version=1,
            confirm=True,
            reason="Mapping was incorrect",
        )
        self.assertNotIn("SPEAKER_00", result["speaker_mappings"])
        self.assertEqual(result["correction_history"][-1]["action"], "remove")

    def test_stale_sidecar_is_not_applied_or_mutated_until_revalidated(self):
        self.set_speaker()
        original_hash = self.store.get_sidecar("meeting-a")["transcript_sha256"]
        transcript = json.loads(self.transcript_path.read_text(encoding="utf-8"))
        transcript["notes"] = "Changed after mapping"
        self.transcript_path.write_text(
            json.dumps(transcript), encoding="utf-8"
        )

        stale = self.store.get_status("meeting-a")
        resolved = self.store.resolve_identity(
            "meeting-a", "TURN_0001", "SPEAKER_00"
        )
        self.assertEqual(stale["mapping_status"], "STALE")
        self.assertFalse(stale["mappings_applicable"])
        self.assertNotEqual(stale["current_transcript_sha256"], original_hash)
        self.assertEqual(resolved["display_name"], "SPEAKER_00")
        self.assertFalse(resolved["identity_verified"])
        corrected = self.set_speaker(name="Taylor", version=1)
        self.assertEqual(corrected["mapping_status"], "STALE")
        self.assertEqual(
            self.store.resolve_identity(
                "meeting-a", "TURN_0001", "SPEAKER_00"
            )["display_name"],
            "SPEAKER_00",
        )

        reviewed = self.store.revalidate_sidecar(
            "meeting-a",
            expected_mapping_version=2,
            confirm_mappings_reviewed=True,
            reason="Reviewed transcript revision",
        )
        self.assertEqual(reviewed["mapping_status"], "CURRENT")
        self.assertEqual(
            self.store.resolve_identity(
                "meeting-a", "TURN_0001", "SPEAKER_00"
            )["display_name"],
            "Taylor",
        )

    def test_revalidation_refuses_removed_turn_references_without_discarding(self):
        self.set_speaker()
        transcript = json.loads(self.transcript_path.read_text(encoding="utf-8"))
        transcript["conversation"] = transcript["conversation"][1:]
        self.transcript_path.write_text(
            json.dumps(transcript), encoding="utf-8"
        )

        self.assertEqual(self.store.get_status("meeting-a")["mapping_status"], "STALE")
        with self.assertRaises(SidecarCorruptError):
            self.store.revalidate_sidecar(
                "meeting-a",
                expected_mapping_version=1,
                confirm_mappings_reviewed=True,
                reason="Reviewed transcript revision",
            )
        retained = self.store.get_sidecar("meeting-a")
        self.assertEqual(retained["mapping_status"], "STALE")
        self.assertEqual(
            retained["speaker_mappings"]["SPEAKER_00"]["participant_name"],
            "Alex",
        )
        removed = self.store.remove_speaker_mapping(
            "meeting-a",
            "SPEAKER_00",
            expected_mapping_version=1,
            confirm=True,
            reason="Evidence turn no longer exists",
        )
        self.assertEqual(removed["mapping_status"], "STALE")
        self.assertNotIn("SPEAKER_00", removed["speaker_mappings"])
        current = self.store.revalidate_sidecar(
            "meeting-a",
            expected_mapping_version=2,
            confirm_mappings_reviewed=True,
            reason="Reviewed remaining mappings",
        )
        self.assertEqual(current["mapping_status"], "CURRENT")

    def test_stale_mapping_version_prevents_lost_updates(self):
        self.set_speaker()
        with self.assertRaises(MappingVersionConflictError):
            self.store.set_speaker_mapping(
                "meeting-a",
                "SPEAKER_01",
                self.verified("Jamie", ["TURN_0003"]),
                expected_mapping_version=0,
            )

    def test_mapping_is_isolated_by_meeting_and_sidecar_id(self):
        self.set_speaker()
        unresolved = self.store.resolve_identity(
            "meeting-b", "TURN_0001", "SPEAKER_00"
        )
        self.assertEqual(unresolved["display_name"], "SPEAKER_00")
        self.assertFalse(unresolved["identity_verified"])

        sidecar_a = (
            self.meeting_dir
            / "speaker_identification"
            / "manual_speaker_map.json"
        )
        sidecar_b = (
            self.other_meeting_dir
            / "speaker_identification"
            / "manual_speaker_map.json"
        )
        sidecar_b.parent.mkdir(parents=True)
        shutil.copyfile(sidecar_a, sidecar_b)
        with self.assertRaises(SidecarCorruptError):
            self.store.get_sidecar("meeting-b")

    def test_malformed_sidecar_json_is_reported(self):
        sidecar = (
            self.meeting_dir
            / "speaker_identification"
            / "manual_speaker_map.json"
        )
        sidecar.parent.mkdir(parents=True)
        sidecar.write_text("{", encoding="utf-8")
        with self.assertRaises(SidecarCorruptError):
            self.store.get_sidecar("meeting-a")
        with self.assertRaises(SidecarCorruptError):
            self.set_speaker()

    def test_atomic_save_failure_keeps_previous_sidecar_intact(self):
        self.set_speaker(name="Alex")
        sidecar_path = (
            self.meeting_dir
            / "speaker_identification"
            / "manual_speaker_map.json"
        )
        original_bytes = sidecar_path.read_bytes()
        with patch.object(
            identity_store_module.os,
            "replace",
            side_effect=OSError("simulated replace failure"),
        ):
            with self.assertRaises(IdentityStorageError):
                self.set_speaker(name="Taylor", version=1)
        self.assertEqual(sidecar_path.read_bytes(), original_bytes)

    def test_canonical_transcript_and_embedding_artifact_are_unchanged(self):
        embedding_path = self.meeting_dir / "embeddings" / "embeddings.npy"
        embedding_path.parent.mkdir(parents=True)
        embedding_path.write_bytes(b"fixture embeddings")
        transcript_hash = hashlib.sha256(self.transcript_path.read_bytes()).hexdigest()
        embedding_hash = hashlib.sha256(embedding_path.read_bytes()).hexdigest()

        self.set_speaker()
        self.store.resolve_identity("meeting-a", "TURN_0001", "SPEAKER_00")

        self.assertEqual(
            hashlib.sha256(self.transcript_path.read_bytes()).hexdigest(),
            transcript_hash,
        )
        self.assertEqual(
            hashlib.sha256(embedding_path.read_bytes()).hexdigest(),
            embedding_hash,
        )

    def test_resolution_rejects_mismatched_turn_and_speaker(self):
        with self.assertRaises(IdentityValidationError):
            self.store.resolve_identity(
                "meeting-a", "TURN_0001", "SPEAKER_01"
            )


class ManualIdentityApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "recordings"
        meeting = self.root / "meeting-api"
        transcript = meeting / "transcripts" / "diarized_transcript.json"
        transcript.parent.mkdir(parents=True)
        transcript.write_text(
            json.dumps(
                {
                    "conversation": [
                        {
                            "turn_id": "TURN_0001",
                            "start": 1.0,
                            "end": 2.0,
                            "speaker_id": "SPEAKER_00",
                            "text": "Test turn",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.recordings_patch = patch.object(app, "RECORDINGS_DIR", self.root)
        self.recordings_patch.start()

    def tearDown(self):
        self.recordings_patch.stop()
        self.temp_dir.cleanup()

    def test_api_get_and_put_operations(self):
        initial = app.get_meeting_speaker_identities("meeting-api")
        self.assertFalse(initial["sidecar_exists"])

        payload = app.ManualIdentityMappingRequest(
            participant_name="Alex",
            status="VERIFIED",
            evidence_turn_ids=["TURN_0001"],
            expected_mapping_version=0,
        )
        result = app.put_meeting_speaker_identity(
            "meeting-api", "SPEAKER_00", payload
        )
        self.assertEqual(result["mapping_version"], 1)
        self.assertEqual(
            app.get_meeting_speaker_identity_status("meeting-api")[
                "mapping_status"
            ],
            "CURRENT",
        )

    def test_api_returns_read_only_canonical_turn_fields(self):
        response = app.get_meeting_transcript_turns("meeting-api")

        self.assertEqual(response["meeting_id"], "meeting-api")
        self.assertEqual(len(response["transcript_sha256"]), 64)
        self.assertEqual(
            response["turns"],
            [
                {
                    "turn_id": "TURN_0001",
                    "start": 1.0,
                    "end": 2.0,
                    "speaker_id": "SPEAKER_00",
                    "text": "Test turn",
                    "overlap": False,
                }
            ],
        )

    def test_api_turn_override_delete_and_stale_revalidation(self):
        payload = app.ManualIdentityMappingRequest(
            participant_name="Alex",
            status="VERIFIED",
            evidence_turn_ids=["TURN_0001"],
            expected_mapping_version=0,
        )
        app.put_meeting_speaker_identity("meeting-api", "SPEAKER_00", payload)
        turn_payload = app.ManualTurnOverrideRequest(
            participant_name="Taylor",
            status="VERIFIED",
            evidence_turn_ids=["TURN_0001"],
            reason="Turn-specific correction",
            expected_mapping_version=1,
        )
        result = app.put_meeting_turn_identity_override(
            "meeting-api", "TURN_0001", turn_payload
        )
        self.assertEqual(result["mapping_version"], 2)

        transcript = (
            self.root
            / "meeting-api"
            / "transcripts"
            / "diarized_transcript.json"
        )
        content = json.loads(transcript.read_text(encoding="utf-8"))
        content["notes"] = "Updated"
        transcript.write_text(json.dumps(content), encoding="utf-8")
        revalidation = app.ManualIdentityRevalidateRequest(
            confirm_mappings_reviewed=True,
            expected_mapping_version=2,
            reason="Reviewed changed transcript",
        )
        result = app.revalidate_meeting_speaker_identities(
            "meeting-api", revalidation
        )
        self.assertEqual(result["mapping_status"], "CURRENT")

        removal = app.ManualIdentityResetRequest(
            confirm=True,
            expected_mapping_version=3,
            reason="Remove the turn correction",
        )
        result = app.delete_meeting_turn_identity_override(
            "meeting-api", "TURN_0001", removal
        )
        self.assertNotIn("TURN_0001", result["turn_overrides"])

    def test_api_maps_invalid_meeting_and_id_errors(self):
        with self.assertRaises(HTTPException) as missing:
            app.get_meeting_speaker_identities("missing-meeting")
        self.assertEqual(missing.exception.status_code, 404)

        payload = app.ManualIdentityMappingRequest(
            participant_name="Alex",
            status="VERIFIED",
            evidence_turn_ids=["TURN_0001"],
            expected_mapping_version=0,
        )
        with self.assertRaises(HTTPException) as invalid:
            app.put_meeting_speaker_identity(
                "meeting-api", "SPEAKER_MISSING", payload
            )
        self.assertEqual(invalid.exception.status_code, 422)

    def test_required_routes_are_registered(self):
        registered = {
            (route.path, method)
            for route in app.app.routes
            if hasattr(route, "methods")
            for method in route.methods
        }
        self.assertIn(
            (
                "/api/meetings/{meeting_id}/speaker-identities",
                "GET",
            ),
            registered,
        )
        self.assertIn(
            ("/api/meetings/{meeting_id}/transcript-turns", "GET"),
            registered,
        )
        self.assertIn(
            (
                "/api/meetings/{meeting_id}/speaker-identities/speakers/{speaker_id}",
                "PUT",
            ),
            registered,
        )
        self.assertIn(
            (
                "/api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}",
                "PUT",
            ),
            registered,
        )
        self.assertIn(
            (
                "/api/meetings/{meeting_id}/speaker-identities/turns/{turn_id}",
                "DELETE",
            ),
            registered,
        )
        self.assertIn(
            (
                "/api/meetings/{meeting_id}/speaker-identities/revalidate",
                "POST",
            ),
            registered,
        )
