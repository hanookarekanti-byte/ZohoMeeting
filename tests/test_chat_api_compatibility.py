import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path

import app


class ChatApiCompatibilityTests(unittest.TestCase):
    def test_only_verified_speaker_names_are_added_to_context_and_sources(self):
        original_map = app.speaker_identity_map
        original_conversation = app.diarized_conversation
        turns = [
            {
                "turn_id": "TURN_0001",
                "speaker_id": "SPEAKER_00",
                "start": 10,
                "end": 11,
                "text": "Verified words.",
            },
            {
                "turn_id": "TURN_0002",
                "speaker_id": "SPEAKER_01",
                "start": 11,
                "end": 12,
                "text": "Unverified words.",
            },
        ]
        app.speaker_identity_map = {
            "SPEAKER_00": {
                "participant_name": "Verified Person",
                "identity_status": "VERIFIED",
            },
            "SPEAKER_01": {
                "participant_name": None,
                "candidate_name": "Candidate Person",
                "identity_status": "UNVERIFIED",
            },
        }
        app.diarized_conversation = turns
        try:
            with patch.object(app, "get_context_turns", return_value=turns):
                context, sources = app.build_context([])

            self.assertIn("VERIFIED participant: Verified Person", context)
            self.assertNotIn("Candidate Person", context)
            self.assertEqual(sources[0]["participant_name"], "Verified Person")
            self.assertEqual(sources[1]["identity_status"], "UNKNOWN")
            self.assertIn("SPEAKER_01", context)
            self.assertEqual(sources[1]["speaker_id"], "SPEAKER_01")
            self.assertEqual(app._speaker_display_name("SPEAKER_01"), "SPEAKER_01")
            self.assertNotIn("candidate_name", sources[1])

            indexed_sources = app._sources_for_turn_ids(["TURN_0001", "TURN_0002"])
            self.assertEqual(indexed_sources[0]["participant_name"], "Verified Person")
            self.assertIsNone(indexed_sources[1]["participant_name"])
            self.assertEqual(indexed_sources[1]["speaker_id"], "SPEAKER_01")
        finally:
            app.speaker_identity_map = original_map
            app.diarized_conversation = original_conversation

    def test_ollama_prompt_allows_only_verified_names_with_speaker_ids(self):
        original_map = app.speaker_identity_map
        original_conversation = app.diarized_conversation
        original_speaker_ids = app.diarized_speaker_ids
        app.speaker_identity_map = {
            "SPEAKER_00": {
                "participant_name": "Verified Person",
                "identity_status": "VERIFIED",
            },
            "SPEAKER_01": {
                "participant_name": None,
                "candidate_name": "Candidate Person",
                "identity_status": "UNVERIFIED",
            },
        }
        app.diarized_conversation = [{
            "turn_id": "TURN_0001",
            "speaker_id": "SPEAKER_00",
            "start": 10,
            "end": 11,
            "text": "Progress is on track.",
        }]
        app.diarized_speaker_ids = ["SPEAKER_00"]
        context = (
            "[TURN_0001] [00:00:10] "
            "[VERIFIED participant: Verified Person | SPEAKER_00] "
            "Progress is on track."
        )
        try:
            with patch.object(
                app,
                "call_ollama",
                return_value="SPEAKER_00 reported progress. [[TURN_0001]]",
            ) as call:
                answer = app.generate_answer("Who reported progress?", [], context)

            prompt = "\n".join(
                message["content"] for message in call.call_args.args[0]
            )
            self.assertIn("only when marked VERIFIED", prompt)
            self.assertIn("canonical speaker ID", prompt)
            self.assertNotIn("Candidate Person", prompt)
            self.assertIn("Verified Person reported progress.", answer)
            self.assertIn(
                "[00:00:10 | Verified Person]",
                answer,
            )
            self.assertNotIn("SPEAKER_00", answer)
        finally:
            app.speaker_identity_map = original_map
            app.diarized_conversation = original_conversation
            app.diarized_speaker_ids = original_speaker_ids

    def test_summary_evidence_keeps_unresolved_speaker_ids(self):
        original_map = app.speaker_identity_map
        app.speaker_identity_map = {}
        turns = [{
            "turn_id": "TURN_0001",
            "speaker_id": "SPEAKER_01",
            "start": 10,
            "end": 11,
            "text": "The project is underway.",
        }]
        try:
            summary = app._normalize_meeting_summary(
                {
                    "meeting_overview": "SPEAKER_01 discussed progress.",
                    "important_points": [{
                        "text": "SPEAKER_01 reported progress.",
                        "supporting_turn_ids": ["TURN_0001"],
                    }],
                },
                turns,
            )
        finally:
            app.speaker_identity_map = original_map

        self.assertIn("SPEAKER_01", summary["meeting_overview"])
        self.assertEqual(
            summary["important_points"][0]["speaker_names"],
            ["SPEAKER_01"],
        )
        self.assertEqual(
            summary["supporting_evidence"][0]["speaker_name"],
            "SPEAKER_01",
        )

    def test_semantic_retrieval_works_when_all_speakers_are_unknown(self):
        original_passages = app.passages
        original_embeddings = app.embeddings
        original_model = app.embedding_model

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return app.np.array([1.0, 0.0], dtype=app.np.float32)

        app.passages = [{
            "passage_id": "PASSAGE_0001",
            "start": 10,
            "end": 12,
            "speaker_ids": ["SPEAKER_01"],
            "text": "SPEAKER_01: The project is underway.",
        }]
        app.embeddings = app.np.array([[1.0, 0.0]], dtype=app.np.float32)
        app.embedding_model = EmbeddingStub()
        try:
            results = app.retrieve_passages(
                "project progress",
                classification={"retrieval_strategy": "semantic_only"},
            )
        finally:
            app.passages = original_passages
            app.embeddings = original_embeddings
            app.embedding_model = original_model

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["passage"]["passage_id"],
            "PASSAGE_0001",
        )
        self.assertIn("SPEAKER_01", results[0]["passage"]["text"])

    def test_speaker_map_loader_filters_nonverified_and_unknown_speakers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            identity_dir = recording_dir / "speaker_identification"
            identity_dir.mkdir()
            (identity_dir / "speaker_map.json").write_text(
                '{"speakers": {'
                '"SPEAKER_00": {"identity_status": "VERIFIED", "participant_name": "Pat", "verification_method": "human_confirmation"},'
                '"SPEAKER_01": {"identity_status": "UNVERIFIED", "candidate_name": "Guess"},'
                '"SPEAKER_02": {"identity_status": "VERIFIED", "participant_name": "Not allowed"}'
                '}}',
                encoding="utf-8",
            )
            result = app.load_verified_speaker_map(
                recording_dir,
                ["SPEAKER_00", "SPEAKER_01"],
            )

        self.assertEqual(set(result), {"SPEAKER_00"})
        self.assertEqual(result["SPEAKER_00"]["participant_name"], "Pat")

    def test_legacy_single_turn_ui_verification_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            identity_dir = recording_dir / "speaker_identification"
            identity_dir.mkdir()
            (identity_dir / "speaker_map.json").write_text(
                '{"speakers": {'
                '"SPEAKER_00": {'
                '"identity_status": "VERIFIED",'
                '"participant_name": "Legacy UI Name",'
                '"verification_method": "repeated_timestamped_zoho_active_speaker_indicator",'
                '"active_speaker_indicator_validated": true,'
                '"verified_turn_ids": ["TURN_0001"]'
                '}}}',
                encoding="utf-8",
            )
            result = app.load_verified_speaker_map(
                recording_dir,
                ["SPEAKER_00"],
            )

        self.assertEqual(result, {})

    def test_meeting_selection_response_contract_is_preserved(self):
        selected = {
            "id": "recording-test",
            "title": "Test meeting",
            "path": "local/path",
        }
        with patch.object(app, "load_recording", return_value=selected):
            result = app.select_recording({"recording_id": "recording-test"})

        self.assertEqual(result, {"meeting": selected})

    def test_normal_chat_keeps_existing_sources_and_passages_response(self):
        request = app.ChatRequest(
            question="What was said about the project?",
            recording_id="recording-test",
        )
        classification = {
            "query_type": "topic_specific",
            "confidence": 0.8,
            "requires_full_meeting": False,
            "retrieval_strategy": "hybrid",
            "reason": "topic query",
        }
        retrieved = [{
            "passage": {
                "passage_id": "PASSAGE_0001",
                "start": 10,
                "end": 20,
            },
            "score": 0.75,
        }]
        source = {
            "turn_id": "TURN_0001",
            "timestamp": "00:00:10",
            "speaker_id": "SPEAKER_01",
            "text": "The project is underway.",
        }

        with (
            patch.object(app, "load_recording"),
            patch.object(app, "classify_query", return_value=classification),
            patch.object(app, "retrieve_passages", return_value=retrieved),
            patch.object(app, "build_context", return_value=("context", [source])),
            patch.object(app, "generate_answer", return_value="Grounded answer."),
        ):
            result = app.chat(request)

        self.assertEqual(result["answer"], "Grounded answer.")
        self.assertEqual(result["sources"], [source])
        self.assertEqual(result["evidence"], [source])
        self.assertEqual(result["retrieved_passages"][0]["passage_id"], "PASSAGE_0001")
        self.assertEqual(result["selected_recording_id"], app.selected_recording_id)

    def test_summary_chat_returns_structured_data_and_legacy_evidence_keys(self):
        request = app.ChatRequest(
            question="Summarize the entire meeting.",
            recording_id="recording-test",
        )
        classification = {
            "query_type": "meeting_summary",
            "confidence": 1.0,
            "requires_full_meeting": True,
            "retrieval_strategy": "hybrid",
            "reason": "complete summary",
        }
        summary = {
            "meeting_overview": "The team reviewed project status.",
            "main_topics": [],
            "important_points": [],
            "decisions": [],
            "problems_and_concerns": [],
            "action_items": [],
            "deadlines": [],
            "unresolved_questions": [],
            "supporting_evidence": [{
                "turn_id": "TURN_0001",
                "speaker_id": "SPEAKER_01",
                "timestamp": "00:00:10",
                "text": "Project status was reviewed.",
            }],
        }
        with (
            patch.object(app, "load_recording"),
            patch.object(app, "classify_query", return_value=classification),
            patch.object(app, "summarize_full_meeting", return_value=summary),
        ):
            result = app.chat(request)

        self.assertEqual(result["meeting_summary"], summary)
        self.assertEqual(result["sources"], summary["supporting_evidence"])
        self.assertEqual(result["evidence"], summary["supporting_evidence"])
        self.assertEqual(result["retrieved_passages"], [])

    def test_decision_extraction_chat_returns_compatible_evidence(self):
        request = app.ChatRequest(
            question="What decisions were made?",
            recording_id="recording-test",
        )
        classification = {
            "query_type": "decisions_conclusions",
            "confidence": 1.0,
            "requires_full_meeting": False,
            "retrieval_strategy": "hybrid",
            "reason": "decision query",
        }
        decisions = [{
            "decision": "Use the existing design.",
            "description": "The participants agreed to use the existing design.",
            "supporting_turn_ids": ["TURN_0001"],
            "speaker_ids": ["SPEAKER_01"],
            "timestamp": "00:00:10",
        }]
        source = {
            "turn_id": "TURN_0001",
            "timestamp": "00:00:10",
            "speaker_id": "SPEAKER_01",
            "text": "Agreed, use the existing design.",
        }
        with (
            patch.object(app, "load_recording"),
            patch.object(app, "classify_query", return_value=classification),
            patch.object(app, "extract_meeting_decisions", return_value=decisions),
            patch.object(app, "_sources_for_turn_ids", return_value=[source]),
        ):
            result = app.chat(request)

        self.assertEqual(result["decisions"], decisions)
        self.assertEqual(result["sources"], [source])
        self.assertEqual(result["evidence"], [source])
        self.assertEqual(result["retrieved_passages"], [])


if __name__ == "__main__":
    unittest.main()
