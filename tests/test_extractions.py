import json
import unittest
from unittest.mock import patch

import app


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {
                "turn_id": "TURN_0001",
                "start": 60,
                "end": 64,
                "speaker_id": "SPEAKER_01",
                "text": "We could deploy the update on Friday.",
            },
            {
                "turn_id": "TURN_0002",
                "start": 75,
                "end": 80,
                "speaker_id": "SPEAKER_02",
                "text": "Agreed, we will deploy the update on Friday.",
            },
            {
                "turn_id": "TURN_0003",
                "start": 95,
                "end": 100,
                "speaker_id": "SPEAKER_01",
                "text": "We need to update the test plan.",
            },
        ]

    def test_decisions_require_valid_supporting_turn_ids(self):
        response = json.dumps({
            "decisions": [
                {
                    "decision": "Deploy the update on Friday.",
                    "description": "The participants agreed to deploy the update.",
                    "supporting_turn_ids": ["TURN_0002", "TURN_MADE_UP"],
                },
                {
                    "decision": "Invented decision",
                    "description": "Unsupported",
                    "supporting_turn_ids": ["TURN_MADE_UP"],
                },
            ]
        })
        with patch.object(app, "call_ollama", return_value=response):
            decisions = app.extract_meeting_decisions(self.turns)

        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["supporting_turn_ids"], ["TURN_0002"])
        self.assertEqual(decisions[0]["timestamp"], "00:01:15")
        self.assertEqual(decisions[0]["speaker_ids"], ["SPEAKER_02"])

    def test_no_decision_returns_empty_list(self):
        with patch.object(
            app,
            "call_ollama",
            return_value='{"decisions":[]}',
        ):
            decisions = app.extract_meeting_decisions(self.turns[:1])

        self.assertEqual(decisions, [])

    def test_missing_or_unsupported_owner_and_deadline_are_not_invented(self):
        response = json.dumps({
            "action_items": [
                {
                    "task": "Update the test plan.",
                    "assigned_to": "Alice",
                    "deadline": "Monday",
                    "status": "In progress",
                    "supporting_turn_ids": ["TURN_0003"],
                }
            ]
        })
        with patch.object(app, "call_ollama", return_value=response):
            actions = app.extract_meeting_action_items(self.turns[2:])

        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["assigned_to"], "Not specified")
        self.assertEqual(actions[0]["deadline"], "Not specified")
        self.assertEqual(actions[0]["status"], "Not specified")
        self.assertEqual(actions[0]["supporting_turn_ids"], ["TURN_0003"])

    def test_explicit_owner_and_deadline_are_retained(self):
        turns = [{
            "turn_id": "TURN_0004",
            "start": 120,
            "end": 126,
            "speaker_id": "SPEAKER_03",
            "text": "Alex will prepare the test plan by Friday.",
        }]
        response = json.dumps({
            "action_items": [
                {
                    "task": "Prepare the test plan.",
                    "assigned_to": "Alex",
                    "deadline": "Friday",
                    "status": "Not specified",
                    "supporting_turn_ids": ["TURN_0004"],
                }
            ]
        })
        with patch.object(app, "call_ollama", return_value=response):
            actions = app.extract_meeting_action_items(turns)

        self.assertEqual(actions[0]["assigned_to"], "Alex")
        self.assertEqual(actions[0]["deadline"], "Friday")
        self.assertEqual(actions[0]["timestamp"], "00:02:00")

    def test_citation_validation_rejects_turns_not_in_context(self):
        old_conversation = app.diarized_conversation
        old_speakers = app.diarized_speaker_ids
        old_identity_map = app.speaker_identity_map
        try:
            app.diarized_conversation = self.turns
            app.diarized_speaker_ids = ["SPEAKER_01", "SPEAKER_02"]
            app.speaker_identity_map = {}
            answer = "The group agreed to deploy. [[TURN_0002]]"
            accepted = app.validate_and_format_citations(
                answer,
                "[TURN_0002] [00:01:15] [SPEAKER_02] Agreed.",
            )
            rejected = app.validate_and_format_citations(
                "A claim. [[TURN_9999]]",
                "[TURN_0002] [00:01:15] [SPEAKER_02] Agreed.",
            )
        finally:
            app.diarized_conversation = old_conversation
            app.diarized_speaker_ids = old_speakers
            app.speaker_identity_map = old_identity_map

        self.assertIn("[00:01:15 | Participant speaking]", accepted)
        self.assertNotIn("SPEAKER_02", accepted)
        self.assertIn("couldn't verify", rejected)


if __name__ == "__main__":
    unittest.main()
