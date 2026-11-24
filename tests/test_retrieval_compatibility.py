import unittest
from unittest.mock import patch

import app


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


if __name__ == "__main__":
    unittest.main()
