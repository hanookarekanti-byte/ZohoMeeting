import unittest
from unittest.mock import patch

import app
import numpy as np


class HybridRetrievalCompatibilityTests(unittest.TestCase):
    def test_hybrid_retrieval_fuses_rankings_and_removes_duplicate_passages(self):
        semantic = [
            {"passage": {"passage_id": "P1"}, "score": 0.9, "source": "semantic"},
            {"passage": {"passage_id": "P2"}, "score": 0.8, "source": "semantic"},
        ]
        keyword = [
            {"passage": {"passage_id": "P2"}, "score": 3.2, "source": "keyword"},
            {"passage": {"passage_id": "P3"}, "score": 1.1, "source": "keyword"},
        ]
        classification = {"retrieval_strategy": "hybrid"}

        with (
            patch.object(app, "embedding_model", object()),
            patch.object(app, "embeddings", object()),
            patch.object(app, "semantic_search", return_value=semantic),
            patch.object(app, "keyword_search", return_value=keyword),
        ):
            results = app.retrieve_passages(
                "project status",
                top_k=3,
                classification=classification,
            )

        self.assertEqual(
            [result["passage"]["passage_id"] for result in results],
            ["P2", "P1", "P3"],
        )
        self.assertEqual(results[0]["source"], "hybrid")
        self.assertEqual(
            {item["source"] for item in results[0]["sources"]},
            {"semantic", "keyword"},
        )

    def test_global_search_keeps_passages_from_distinct_meetings_separate(self):
        indexes = []
        for meeting_id, title, speaker_name in (
            ("meeting-a", "Planning", "Asha"),
            ("meeting-b", "Delivery", "Speaker 2"),
        ):
            indexes.append({
                "meeting": {
                    "id": meeting_id,
                    "title": title,
                    "path": meeting_id,
                    "record_type": "hybrid",
                },
                "passages": [{
                    "passage_id": "PASSAGE_0001",
                    "start": 10,
                    "end": 12,
                    "speaker_names": [speaker_name],
                    "text": f"{speaker_name}: project milestone update",
                    "turns": [{
                        "turn_id": "TURN_0001",
                        "speaker_name": speaker_name,
                        "start": 10,
                        "end": 12,
                        "text": "Project milestone update.",
                    }],
                }],
                "vectors": np.array([[1.0, 0.0]], dtype=np.float32),
                "model_name": "test-model",
                "conversation_by_id": {
                    "TURN_0001": {
                        "turn_id": "TURN_0001",
                        "speaker_id": "SPEAKER_00" if meeting_id == "meeting-a" else "SPEAKER_01",
                        "speaker_name": speaker_name,
                        "start": 10,
                        "end": 12,
                        "text": "Project milestone update.",
                    },
                },
                "identity_map": {},
            })

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        with (
            patch.object(app, "_global_search_indexes", return_value=indexes),
            patch.object(app, "_get_global_embedding_model", return_value=EmbeddingStub()),
        ):
            results = app.retrieve_global_passages("project milestone", top_k=2)
            context, turns, sources = app.build_global_context(results)
            renamed_context, _, renamed_sources = app.build_global_context(
                results,
                meeting_title_overrides={"meeting-a": "My Planning Notes"},
            )

        self.assertEqual({item["meeting_id"] for item in results}, {"meeting-a", "meeting-b"})
        self.assertEqual(len({item["meeting_id"] for item in sources}), 2)
        self.assertIn("[Planning | 00:00:10]", context)
        self.assertIn("[Delivery | 00:00:10]", context)
        self.assertEqual(len({turn["turn_id"] for turn in turns}), 2)
        self.assertTrue(all(source["speaker_name"] for source in sources))
        self.assertIn("[My Planning Notes | 00:00:10]", renamed_context)
        self.assertEqual(renamed_sources[0]["meeting_title"], "My Planning Notes")
        self.assertEqual(results[0]["meeting_title"], "Planning")
        with patch.object(
            app,
            "call_ollama",
            return_value=(
                "SPEAKER_00 shared the update. TURN_000001. "
                "[[TURN_000001]]"
            ),
        ):
            answer = app.generate_answer(
                "What was discussed?",
                [],
                context,
                conversation=turns,
                global_scope=True,
            )
        self.assertEqual(answer, "Asha shared the update.")
        self.assertNotIn("SPEAKER_", answer)
        self.assertNotIn("TURN_000001", answer)


if __name__ == "__main__":
    unittest.main()
