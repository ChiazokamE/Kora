import argparse
import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from evaluation.dashboard import render, summarize
from evaluation.metrics import document_ids, precision_at_k, recall_at_k
from evaluation.run import evaluate_case, load_chunk_index, run


CASE = {
    "id": "ABS-01",
    "category": "answer_absent",
    "query": "Is installation free?",
    "ground_truth": "This is not documented.",
    "expected_sources": "KG-002; KG-006 (not established)",
    "expected_behavior": "abstain",
}


class RetrievalMetricTests(unittest.TestCase):
    def test_document_recall_and_chunk_precision_at_ten(self):
        retrieved = ["KG-002", "KG-002", "KG-003"]
        expected = {"KG-002", "KG-006"}
        self.assertEqual(recall_at_k(retrieved, expected, 10), 0.5)
        self.assertEqual(precision_at_k(retrieved, expected, 10), 0.2)
        self.assertEqual(recall_at_k(retrieved + ["KG-006"], expected, 2), 0.5)
        self.assertEqual(precision_at_k(["wrong"] * 10 + ["KG-002"], expected, 10), 0)
        self.assertEqual(document_ids(CASE["expected_sources"]), expected)

    def test_no_labels_are_undefined_and_bad_k_is_rejected(self):
        for metric in (recall_at_k, precision_at_k):
            self.assertIsNone(metric(["KG-002"], set(), 10))
            self.assertEqual(metric([], {"KG-002"}, 10), 0)
            with self.assertRaises(ValueError):
                metric([], set(), 0)

    def test_attribution_uses_filename_not_document_cross_references(self):
        stored = {
            "documents": ["See KG-006.", "See KG-002."],
            "metadatas": [{"filename": "KG-002_Product.md"}, {"filename": "KG-006_Policy.md"}],
        }
        with patch("evaluation.run.get_chroma_client") as client:
            collection = client.return_value.get_collection.return_value
            collection.get.return_value = stored
            index, counts, _ = load_chunk_index()
            self.assertEqual(index, {"See KG-006.": "KG-002", "See KG-002.": "KG-006"})
            self.assertEqual(counts["KG-002"], 1)
            stored["metadatas"][0] = {"filename": "unnamed.md"}
            with self.assertRaisesRegex(ValueError, "KG-xxx"):
                load_chunk_index()

    def test_duplicate_text_with_different_sources_is_rejected(self):
        with patch("evaluation.run.get_chroma_client") as client:
            client.return_value.get_collection.return_value.get.return_value = {
                "documents": ["same", "same"],
                "metadatas": [{"filename": "KG-002.md"}, {"filename": "KG-006.md"}],
            }
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                load_chunk_index()


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.scorers = {
            name: SimpleNamespace(ascore=AsyncMock(return_value=SimpleNamespace(value=0.8)))
            for name in ("faithfulness", "correctness", "relevancy")
        }
        self.index = {"context": "KG-002"}
        self.counts = Counter({"KG-002": 1})

    async def evaluate(self, previous=None):
        return await evaluate_case(
            CASE, previous or {}, 10, self.index, self.counts, self.scorers
        )

    async def test_exact_context_is_used_for_generation_and_all_three_metrics(self):
        with (
            patch("evaluation.run.retrieve_context", return_value=["context"]),
            patch("evaluation.run.answer_with_context", new_callable=AsyncMock) as answer,
        ):
            answer.return_value = SimpleNamespace(answer="Not documented.")
            row = await self.evaluate()
        self.assertEqual(answer.await_args.args[1], ["context"])
        self.assertEqual(row["scores"]["recall"], 0.5)
        self.assertEqual(row["scores"]["precision"], 0.1)
        self.assertEqual(row["errors"], [])
        self.assertEqual(row["contexts"], ["context"])
        self.scorers["faithfulness"].ascore.assert_awaited_once_with(
            user_input=CASE["query"], response="Not documented.", retrieved_contexts=["context"]
        )
        self.scorers["correctness"].ascore.assert_awaited_once_with(
            user_input=CASE["query"], response="Not documented.", reference=CASE["ground_truth"]
        )
        # Correct abstentions are not silently excluded from standard Ragas scores.
        self.scorers["relevancy"].ascore.assert_awaited_once()

    async def test_resume_reuses_answer_and_only_retries_failed_metrics(self):
        previous = {
            "answer": "Not documented.",
            "contexts": ["context"],
            "scores": {"faithfulness": 0.9, "correctness": None},
        }
        with (
            patch("evaluation.run.retrieve_context", return_value=["context"]),
            patch("evaluation.run.answer_with_context", new_callable=AsyncMock) as answer,
        ):
            row = await self.evaluate(previous)
        answer.assert_not_awaited()
        self.scorers["faithfulness"].ascore.assert_not_awaited()
        self.scorers["correctness"].ascore.assert_awaited_once()
        self.assertEqual(row["scores"]["faithfulness"], 0.9)
        self.assertEqual(row["scores"]["precision"], 0.1)

    async def test_changed_context_invalidates_cached_answer_and_scores(self):
        with (
            patch("evaluation.run.retrieve_context", return_value=["context"]),
            patch("evaluation.run.answer_with_context", new_callable=AsyncMock) as answer,
        ):
            answer.return_value = SimpleNamespace(answer="New answer")
            row = await self.evaluate({
                "answer": "Old answer", "contexts": ["different"],
                "scores": {"faithfulness": 1},
            })
        answer.assert_awaited_once()
        self.assertEqual(row["answer"], "New answer")
        self.assertEqual(row["scores"]["faithfulness"], 0.8)

    async def test_undefined_and_failed_scores_are_visible_not_zero(self):
        self.scorers["faithfulness"].ascore.return_value.value = float("nan")
        self.scorers["correctness"].ascore.side_effect = ValueError("invalid judge output")
        with (
            patch("evaluation.run.retrieve_context", return_value=["context"]),
            patch("evaluation.run.answer_with_context", new_callable=AsyncMock) as answer,
        ):
            answer.return_value = SimpleNamespace(answer="<script>alert(1)</script>")
            row = await self.evaluate()
        self.assertEqual(len(row["errors"]), 2)
        summary = summarize([row], self.scorers)
        self.assertEqual(summary["faithfulness"], (None, 0))
        self.assertEqual(summary["relevancy"], (0.8, 1))
        html = render([row], 10, "test")
        self.assertIn("1 question(s) had errors", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)

    async def test_run_checkpoints_and_rejects_incompatible_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            args = argparse.Namespace(
                ids=None, limit=None, resume=False, k=10, retrieval_only=True, open=False
            )
            with (
                patch("evaluation.run.RESULTS_DIR", path),
                patch("evaluation.run.RESULTS_PATH", path / "results.json"),
                patch("evaluation.run.DASHBOARD_PATH", path / "dashboard.html"),
                patch("evaluation.run.load_evaluation_data", return_value=[CASE]),
                patch("evaluation.run.load_chunk_index",
                      return_value=(self.index, self.counts, "corpus-fingerprint")),
                patch("evaluation.run.retrieve_context", return_value=["context"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                await run(args)
                data = json.loads((path / "results.json").read_text())
                self.assertEqual(data["aggregates"]["recall"], {"mean": 0.5, "scored": 1})
                self.assertTrue((path / "dashboard.html").exists())
                args.resume = True
                await run(args)
                args.k = 5
                with self.assertRaisesRegex(SystemExit, "Cannot resume"):
                    await run(args)


if __name__ == "__main__":
    unittest.main()
