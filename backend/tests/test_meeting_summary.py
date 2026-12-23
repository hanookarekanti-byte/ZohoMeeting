import json
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import app


class MeetingSummaryTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {
                "turn_id": f"TURN_{index:04d}",
                "start": index * 10,
                "end": index * 10 + 3,
                "speaker_id": "SPEAKER_01",
                "text": f"Topic content for turn {index}.",
            }
            for index in range(1, 7)
        ]

    def test_chunks_are_bounded_and_cover_all_turns(self):
        chunks = app.chunk_transcript_turns(self.turns, max_chars=110)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk["text"]) <= 110 for chunk in chunks))
        chunked_ids = [
            turn["turn_id"]
            for chunk in chunks
            for turn in chunk["turns"]
        ]
        self.assertEqual(chunked_ids, [turn["turn_id"] for turn in self.turns])

    def test_global_chunks_keep_corpus_order_and_hide_generated_speaker_labels(self):
        turns = [
            {
                "turn_id": "TURN_0002",
                "corpus_position": 1,
                "meeting_title": "Delivery",
                "start": 10,
                "speaker_id": "SPEAKER_00",
                "speaker_name": "Maya",
                "text": "The release is ready.",
            },
            {
                "turn_id": "TURN_0001",
                "corpus_position": 0,
                "meeting_title": "Planning",
                "start": 10,
                "speaker_id": "SPEAKER_01",
                "speaker_name": "Speaker 4",
                "text": "The team reviewed the plan.",
            },
        ]

        chunks = app.chunk_transcript_turns(turns, max_chars=500)

        self.assertIn("Planning", chunks[0]["text"])
        self.assertIn("Participant speaking", chunks[0]["text"])
        self.assertNotIn("Speaker 4", chunks[0]["text"])
        self.assertIn("Delivery", chunks[0]["text"])
        self.assertLess(
            chunks[0]["text"].index("TURN_0001"),
            chunks[0]["text"].index("TURN_0002"),
        )

    def test_empty_transcript_returns_structured_empty_summary(self):
        with patch.object(app, "call_ollama") as ollama:
            result = app.summarize_full_meeting([])

        ollama.assert_not_called()
        self.assertEqual(result["main_topics"], [])
        self.assertEqual(result["supporting_evidence"], [])
        self.assertIn("No transcript turns", result["meeting_overview"])

    def test_intermediate_summaries_are_aggregated_and_ids_validated(self):
        segment_response = json.dumps({
            "summary": "The project was discussed.",
            "key_points": [
                {"text": "The project is underway.", "supporting_turn_ids": ["TURN_0001"]}
            ],
        })
        final_response = json.dumps({
            "meeting_overview": "The meeting focused on the project.",
            "main_topics": [
                {"text": "Project status", "supporting_turn_ids": ["TURN_0001", "TURN_INVALID"]}
            ],
            "important_points": [],
            "decisions": [],
            "problems_and_concerns": [],
            "action_items": [],
            "deadlines": [],
            "unresolved_questions": [],
            "supporting_turn_ids": ["TURN_0001", "TURN_INVALID"],
        })

        with patch.object(
            app,
            "call_ollama",
            side_effect=[segment_response, final_response],
        ) as ollama:
            result = app.summarize_full_meeting(self.turns[:1])

        self.assertEqual(ollama.call_count, 2)
        self.assertTrue(all(
            call.kwargs["json_mode"]
            for call in ollama.call_args_list
        ))
        self.assertEqual(result["meeting_overview"], "The meeting focused on the project.")
        self.assertEqual(result["main_topics"][0]["supporting_turn_ids"], ["TURN_0001"])
        self.assertEqual(
            [item["turn_id"] for item in result["supporting_evidence"]],
            ["TURN_0001"],
        )

    def test_summary_overview_gets_a_valid_supporting_turn_when_omitted(self):
        summary = app._normalize_meeting_summary(
            {
                "meeting_overview": "The project was discussed.",
                "supporting_turn_ids": ["TURN_0001"],
            },
            self.turns[:1],
        )

        self.assertEqual(
            summary["_overview_supporting_turn_ids"],
            ["TURN_0001"],
        )
        self.assertEqual(
            [item["turn_id"] for item in summary["supporting_evidence"]],
            ["TURN_0001"],
        )

    def test_summary_output_omits_citations_and_internal_ids(self):
        original_conversation = app.diarized_conversation
        original_speaker_ids = app.diarized_speaker_ids
        original_identity_map = app.speaker_identity_map
        app.diarized_conversation = self.turns[:1]
        app.diarized_speaker_ids = ["SPEAKER_01"]
        app.speaker_identity_map = {
            "SPEAKER_01": {
                "participant_name": "Verified Person",
                "identity_status": "VERIFIED",
            },
        }
        summary = {
            "meeting_overview": "They discussed the project [[TURN_0001]].",
            "main_topics": [{
                "text": "Project status",
                "supporting_turn_ids": ["TURN_0001"],
            }],
            "decisions": [],
            "important_points": [],
            "problems_and_concerns": [],
            "action_items": [],
            "deadlines": [],
            "unresolved_questions": [],
        }
        try:
            answer = app._format_summary_answer(summary)
        finally:
            app.diarized_conversation = original_conversation
            app.diarized_speaker_ids = original_speaker_ids
            app.speaker_identity_map = original_identity_map

        self.assertNotIn("[00:00:10 | Verified Person]", answer)
        self.assertNotIn("TURN_0001", answer)
        self.assertNotIn("SPEAKER_01", answer)

    def test_summary_answer_omits_speaker_and_timestamp_citations(self):
        answer = app._format_summary_answer({
            "meeting_overview": "The meeting covered release planning.",
            "_overview_supporting_turn_ids": ["TURN_0001"],
            "main_topics": [{
                "text": "The team reviewed milestones.",
                "supporting_turn_ids": ["TURN_0002"],
            }],
        })

        self.assertIn("The meeting covered release planning.", answer)
        self.assertIn("The team reviewed milestones.", answer)
        self.assertNotIn("TURN_0001", answer)
        self.assertNotIn("time unknown", answer)
        self.assertNotIn("Participant speaking", answer)

    def test_ollama_connection_error_is_reported(self):
        with patch.object(app.urllib.request, "urlopen", side_effect=URLError("offline")):
            with self.assertRaisesRegex(RuntimeError, "Cannot connect to Ollama"):
                app.call_ollama([{"role": "user", "content": "test"}])

    def test_ollama_gpu_out_of_memory_retries_once_on_cpu(self):
        gpu_error = HTTPError(
            app.OLLAMA_URL,
            500,
            "Internal Server Error",
            {},
            BytesIO(b'{"error":"cudaMalloc failed: out of memory"}'),
        )
        cpu_response = MagicMock()
        cpu_response.__enter__.return_value = cpu_response
        cpu_response.read.return_value = json.dumps({
            "message": {"content": "CPU response"},
        }).encode("utf-8")

        with patch.object(
            app.urllib.request,
            "urlopen",
            side_effect=[gpu_error, cpu_response],
        ) as urlopen:
            result = app.call_ollama([{"role": "user", "content": "test"}])

        retry_payload = json.loads(urlopen.call_args_list[1].args[0].data)
        self.assertEqual(result, "CPU response")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(retry_payload["options"]["num_gpu"], 0)

    def test_ollama_hyphenated_cuda_host_oom_retries_once_on_cpu(self):
        gpu_error = HTTPError(
            app.OLLAMA_URL,
            500,
            "Internal Server Error",
            {},
            BytesIO(
                b'{"error":"llama-server reported out-of-memory during startup: '
                b'failed to allocate CUDA_Host buffer of size 255252480"}'
            ),
        )
        cpu_response = MagicMock()
        cpu_response.__enter__.return_value = cpu_response
        cpu_response.read.return_value = json.dumps({
            "message": {"content": "CPU response"},
        }).encode("utf-8")

        with patch.object(
            app.urllib.request,
            "urlopen",
            side_effect=[gpu_error, cpu_response],
        ) as urlopen:
            result = app.call_ollama([{"role": "user", "content": "test"}])

        retry_payload = json.loads(urlopen.call_args_list[1].args[0].data)
        self.assertEqual(result, "CPU response")
        self.assertEqual(urlopen.call_count, 2)
        self.assertEqual(retry_payload["options"]["num_gpu"], 0)

    def test_ollama_non_gpu_http_error_does_not_retry(self):
        server_error = HTTPError(
            app.OLLAMA_URL,
            500,
            "Internal Server Error",
            {},
            BytesIO(b'{"error":"server unavailable"}'),
        )

        with patch.object(
            app.urllib.request,
            "urlopen",
            side_effect=server_error,
        ) as urlopen:
            with self.assertRaisesRegex(RuntimeError, "server unavailable"):
                app.call_ollama([{"role": "user", "content": "test"}])

        self.assertEqual(urlopen.call_count, 1)

    def test_parser_accepts_json_followed_by_extra_model_text(self):
        result = app.parse_structured_response(
            '{"decisions": []}\nAdditional non-JSON text.'
        )

        self.assertEqual(result, {"decisions": []})

    def test_structured_call_requests_json_and_retries_malformed_output(self):
        with patch.object(
            app,
            "call_ollama",
            side_effect=[
                '{"summary": "missing closing quote}',
                '{"summary": "valid", "key_points": []}',
            ],
        ) as ollama:
            result = app.call_ollama_json(
                [{"role": "user", "content": "Summarize this segment."}]
            )

        self.assertEqual(result["summary"], "valid")
        self.assertEqual(ollama.call_count, 2)
        self.assertTrue(ollama.call_args_list[0].kwargs["json_mode"])
        self.assertTrue(ollama.call_args_list[1].kwargs["json_mode"])

    def test_structured_call_retries_ollama_token_repeat_failure_concisely(self):
        error = RuntimeError(
            'Ollama HTTP error 500: {"error":'
            '"prediction aborted, token repeat limit reached"}'
        )
        with patch.object(
            app,
            "call_ollama",
            side_effect=[error, '{"summary":"Project update","key_points":[]}'],
        ) as ollama:
            result = app.call_ollama_json(
                [{"role": "user", "content": "Summarize this segment."}],
                num_predict=700,
            )

        self.assertEqual(result["summary"], "Project update")
        self.assertEqual(ollama.call_count, 2)
        self.assertEqual(ollama.call_args_list[1].kwargs["num_predict"], 350)
        self.assertEqual(ollama.call_args_list[1].kwargs["temperature"], 0.0)
        self.assertTrue(ollama.call_args_list[1].kwargs["json_mode"])
        self.assertIn(
            "Regenerate the requested answer concisely",
            ollama.call_args_list[1].args[0][-1]["content"],
        )

    def test_global_summary_continues_after_one_meeting_model_failure(self):
        turns = [
            {
                "meeting_id": "meeting-a",
                "meeting_title": "Planning",
                "turn_id": "TURN_0001",
                "start": 0,
                "text": "The project is underway.",
            },
            {
                "meeting_id": "meeting-b",
                "meeting_title": "Delivery",
                "turn_id": "TURN_0002",
                "start": 5,
                "text": "The launch date was discussed.",
            },
        ]
        successful_summary = app._empty_meeting_summary()
        with patch.object(
            app,
            "summarize_full_meeting",
            side_effect=[
                RuntimeError("Ollama token repeat limit reached."),
                successful_summary,
            ],
        ) as summarize:
            results = app._summarize_global_meetings(turns, "Summarize meetings")

        self.assertEqual(summarize.call_count, 2)
        self.assertIn("error", results[0])
        self.assertNotIn("error", results[1])
        answer = app._format_global_meeting_summaries(results)
        self.assertIn("### Planning", answer)
        self.assertIn("couldn't complete this meeting's summary", answer)
        self.assertIn("### Delivery", answer)

    def test_structured_call_reports_error_after_failed_repair(self):
        with patch.object(
            app,
            "call_ollama",
            side_effect=["not json", "still not json"],
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "after one repair attempt",
            ):
                app.call_ollama_json(
                    [{"role": "user", "content": "Summarize this segment."}]
                )


if __name__ == "__main__":
    unittest.main()
