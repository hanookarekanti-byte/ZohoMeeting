import unittest

import app


class ContextReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.original_conversation = app.diarized_conversation
        self.original_speaker_ids = app.diarized_speaker_ids
        app.diarized_speaker_ids = ["SPEAKER_01", "SPEAKER_02"]
        app.diarized_conversation = [
            {
                "turn_id": f"TURN_{index:04d}",
                "start": float(index * 10),
                "end": float(index * 10 + 2),
                "speaker_id": "SPEAKER_01" if index % 2 else "SPEAKER_02",
                "text": f"Transcript text {index}",
            }
            for index in range(1, 11)
        ]

    def tearDown(self):
        app.diarized_conversation = self.original_conversation
        app.diarized_speaker_ids = self.original_speaker_ids

    @staticmethod
    def result(*turn_ids, score=0.8):
        return {
            "score": score,
            "passage": {
                "passage_id": "PASSAGE_TEST",
                "turns": [{"turn_id": turn_id} for turn_id in turn_ids],
            },
        }

    def test_retains_late_evidence_and_orders_chronologically(self):
        results = [
            self.result("TURN_0009"),
            self.result("TURN_0002"),
        ]

        turns = app.get_context_turns(results, neighbor_turns=0, max_turns=1)

        self.assertEqual(
            [turn["turn_id"] for turn in turns],
            ["TURN_0002", "TURN_0009"],
        )

    def test_includes_neighbors_without_duplicates(self):
        results = [
            self.result("TURN_0005"),
            self.result("TURN_0006"),
        ]

        turns = app.get_context_turns(results, neighbor_turns=1, max_turns=5)

        self.assertEqual(
            [turn["turn_id"] for turn in turns],
            ["TURN_0004", "TURN_0005", "TURN_0006", "TURN_0007"],
        )

    def test_context_limit_prefers_all_evidence_over_neighbors(self):
        results = [
            self.result("TURN_0002"),
            self.result("TURN_0009"),
        ]

        turns = app.get_context_turns(
            results,
            neighbor_turns=1,
            max_turns=3,
            max_chars=1000,
        )

        turn_ids = [turn["turn_id"] for turn in turns]
        self.assertIn("TURN_0002", turn_ids)
        self.assertIn("TURN_0009", turn_ids)
        self.assertEqual(len(turn_ids), 3)

    def test_character_limit_does_not_drop_evidence(self):
        app.diarized_conversation[1]["text"] = "important evidence " * 20
        results = [self.result("TURN_0002")]

        context, sources = app.build_context(
            results,
            neighbor_turns=2,
            max_turns=5,
            max_chars=10,
        )

        self.assertIn("important evidence", context)
        self.assertEqual(sources[0]["turn_id"], "TURN_0002")
        self.assertEqual(sources[0]["timestamp"], "00:00:20")
        self.assertEqual(sources[0]["speaker_id"], "SPEAKER_02")
        self.assertTrue(sources[0]["is_retrieved_evidence"])

    def test_provisional_turn_without_time_remains_chat_context(self):
        app.diarized_conversation = [{
            "turn_id": "TURN_0001",
            "start": None,
            "end": None,
            "speaker_id": "UNKNOWN",
            "text": "The team agreed to review the release plan.",
        }]

        context, sources = app.build_context(
            [self.result("TURN_0001")],
            neighbor_turns=0,
            max_turns=1,
        )

        self.assertIn("[time unknown]", context)
        self.assertIn("The team agreed", context)
        self.assertIsNone(sources[0]["timestamp"])
        self.assertIsNone(sources[0]["start"])
        self.assertIsNone(sources[0]["end"])


if __name__ == "__main__":
    unittest.main()
