import unittest
from unittest.mock import patch

import app
import numpy as np


class HybridRetrievalCompatibilityTests(unittest.TestCase):
    def test_database_chat_reload_after_transcript_publication_changes(self):
        previous_timestamp = object()
        published_timestamp = object()
        with (
            patch.object(app, "selected_recording_is_database", True),
            patch.object(app, "selected_recording_id", "meeting-a"),
            patch.object(
                app,
                "selected_recording_transcript_updated_at",
                previous_timestamp,
            ),
            patch.object(app, "bm25_index", object()),
            patch.object(app, "bm25_recording_id", "meeting-a"),
            patch(
                "app.get_meeting_transcript_state",
                return_value={"updated_at": published_timestamp},
            ),
            patch.object(app, "load_recording") as load_recording,
        ):
            refreshed = app._refresh_selected_database_transcript()
            self.assertIsNone(app.bm25_index)
            self.assertIsNone(app.bm25_recording_id)

        self.assertTrue(refreshed)
        load_recording.assert_called_once_with("meeting-a")

    def test_global_search_includes_postgresql_transcripts(self):
        recordings = [
            {
                "id": "meeting-{}".format(index),
                "title": "Meeting {}".format(index),
                "source": "postgresql",
                "chat_available": True,
            }
            for index in range(1, 4)
        ]

        def database_meeting_data(meeting_id):
            number = meeting_id.rsplit("-", 1)[1]
            turn = {
                "turn_id": "PROVISIONAL_{}".format(number),
                "speaker_id": "UNKNOWN",
                "speaker_name": None,
                "start": None,
                "end": None,
                "text": "Release planning for meeting {}.".format(number),
            }
            return {
                "passages": [{
                    "passage_id": "PROVISIONAL_PASSAGE_{}".format(number),
                    "start": None,
                    "end": None,
                    "text": turn["text"],
                    "turns": [turn],
                    "speaker_ids": [],
                    "speaker_names": [],
                }],
                "embeddings": np.array([[1.0, 0.0]], dtype=np.float32),
                "metadata": {
                    "model": "test-model",
                    "dimensions": 2,
                },
                "conversation": [turn],
            }

        with patch.object(
            app,
            "discover_recordings",
            return_value=recordings,
        ), patch.object(
            app,
            "get_database_meeting_data",
            side_effect=database_meeting_data,
        ):
            indexes = app._global_search_indexes()

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        with patch.object(
            app,
            "_get_global_embedding_model",
            return_value=EmbeddingStub(),
        ):
            results = app.retrieve_global_passages(
                "release planning",
                top_k=3,
                indexes=indexes,
            )
        context, _, sources = app.build_global_context(results)

        self.assertEqual(len(indexes), 3)
        self.assertEqual(
            {item["meeting_id"] for item in results},
            {"meeting-1", "meeting-2", "meeting-3"},
        )
        self.assertEqual(len(sources), 3)
        self.assertTrue(all(source["timestamp"] is None for source in sources))
        self.assertTrue(all(source["start"] is None for source in sources))
        self.assertIn("[Meeting 1 | time unknown]", context)

    def test_global_search_handles_meeting_without_keyword_tokens(self):
        indexes = [{
            "meeting": {
                "id": "meeting-empty-vocabulary",
                "title": "Meeting with no keyword tokens",
                "path": None,
                "record_type": "postgresql",
            },
            "passages": [{
                "passage_id": "passage-1",
                "text": "and the",
                "start": None,
                "end": None,
            }],
            "vectors": np.array([[1.0, 0.0]], dtype=np.float32),
            "model_name": "test-model",
            "conversation_by_id": {},
            "identity_map": {},
        }]

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        with patch.object(
            app,
            "_get_global_embedding_model",
            return_value=EmbeddingStub(),
        ):
            results = app.retrieve_global_passages(
                "release planning",
                indexes=indexes,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["meeting_id"], "meeting-empty-vocabulary")

    def test_global_search_can_limit_results_to_one_per_meeting(self):
        indexes = []
        for meeting_id in ("meeting-a", "meeting-b", "meeting-c"):
            passages = [
                {
                    "passage_id": f"{meeting_id}-1",
                    "text": "First project discussion",
                },
                {
                    "passage_id": f"{meeting_id}-2",
                    "text": "Second project discussion",
                },
            ]
            indexes.append({
                "meeting": {
                    "id": meeting_id,
                    "title": meeting_id,
                    "path": None,
                    "record_type": "postgresql",
                },
                "passages": passages,
                "vectors": np.array([
                    [1.0, 0.0],
                    [0.9, 0.1],
                ], dtype=np.float32),
                "model_name": "test-model",
                "conversation_by_id": {},
                "identity_map": {},
            })

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        with patch.object(
            app,
            "_get_global_embedding_model",
            return_value=EmbeddingStub(),
        ):
            results = app.retrieve_global_passages(
                "release planning",
                top_k=6,
                indexes=indexes,
                one_per_meeting=True,
            )

        self.assertEqual(
            {item["meeting_id"] for item in results},
            {"meeting-a", "meeting-b", "meeting-c"},
        )
        self.assertEqual(len(results), 3)

    def test_global_corpus_helpers_keep_missing_times_unknown(self):
        turn = {
            "turn_id": "PROVISIONAL_0001",
            "speaker_id": "UNKNOWN",
            "speaker_name": None,
            "start": None,
            "end": None,
            "text": "The release review is scheduled.",
        }
        indexes = [{
            "meeting": {
                "id": "meeting-provisional",
                "title": "Provisional meeting",
            },
            "conversation_by_id": {turn["turn_id"]: turn},
            "identity_map": {},
        }]

        conversation, summary_conversation = app._build_global_corpus_turns(
            indexes
        )
        chunk = app.chunk_transcript_turns(conversation)[0]
        summary_item = app._summary_item(
            {
                "text": "Release review scheduled.",
                "supporting_turn_ids": ["TURN_000001"],
            },
            app._turn_lookup(summary_conversation),
        )

        self.assertIsNone(conversation[0]["start"])
        self.assertIn("| time unknown]", chunk["text"])
        self.assertEqual(summary_item["timestamp"], "time unknown")

    def test_database_semantic_results_keep_persisted_turn_evidence(self):
        persisted_turn = {
            "turn_id": "FINAL_0001",
            "start": 42.0,
            "end": 45.0,
            "speaker_id": "SPEAKER_01",
            "text": "The release is scheduled for Friday.",
        }

        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        with (
            patch.object(app, "embedding_model", EmbeddingStub()),
            patch.object(app, "embeddings", np.array([[1.0, 0.0]])),
            patch.object(
                app,
                "passages",
                [{"passage_id": "P1", "text": "cached passage"}],
            ),
            patch.object(app, "selected_recording_is_database", True),
            patch.object(app, "selected_recording_id", "meeting-a"),
            patch(
                "postgresql_store.search_transcript_segments",
                return_value=[{
                    "passage_id": "P2",
                    "start": 42.0,
                    "end": 45.0,
                    "text": persisted_turn["text"],
                    "metadata": {
                        "turns": [persisted_turn],
                        "speaker_ids": ["SPEAKER_01"],
                        "speaker_names": [],
                        "turn_ids": ["FINAL_0001"],
                    },
                    "similarity": 0.9,
                }],
            ),
        ):
            results = app.semantic_search("release date")

        self.assertEqual(results[0]["passage"]["turns"], [persisted_turn])
        self.assertEqual(
            results[0]["passage"]["speaker_ids"],
            ["SPEAKER_01"],
        )

    def test_database_semantic_search_falls_back_to_loaded_embeddings_when_db_top_k_is_empty(self):
        class EmbeddingStub:
            @staticmethod
            def encode(*args, **kwargs):
                return np.array([1.0, 0.0], dtype=np.float32)

        passages = [
            {"passage_id": "P1", "text": "best match"},
            {"passage_id": "P2", "text": "second match"},
        ]
        vectors = np.array([
            [0.9, 0.1],
            [0.1, 0.9],
        ], dtype=np.float32)

        with (
            patch.object(app, "embedding_model", EmbeddingStub()),
            patch.object(app, "embeddings", vectors),
            patch.object(app, "passages", passages),
            patch.object(app, "selected_recording_is_database", True),
            patch.object(app, "selected_recording_id", "meeting-db"),
            patch(
                "postgresql_store.search_transcript_segments",
                return_value=[],
            ),
        ):
            results = app.semantic_search("question", limit=2)

        self.assertEqual(
            [result["passage"]["passage_id"] for result in results],
            ["P1", "P2"],
        )
        self.assertGreater(results[0]["score"], results[1]["score"])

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
